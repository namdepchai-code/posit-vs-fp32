"""Posit arithmetic with exact integer intermediates and signed code arrays."""

import numpy as np
from functools import lru_cache


FORMATS = {
    "P4z": (4, 0), "P4": (4, 1), "P4b": (4, 2),
    "P6z": (6, 0), "P6a": (6, 1), "P6b": (6, 2),
    "P8z": (8, 0), "P8a": (8, 1), "P8b": (8, 2),
    "P16z": (16, 0), "P16a": (16, 1), "P16b": (16, 2),
}
INT64_MAX = (1 << 63) - 1
FIXED_ONE = 1 << 384
_DOT_RUNNER = None


def integer_array(x):
    if isinstance(x, int) and abs(x) > INT64_MAX:
        return np.asarray(x, dtype=object)
    array = np.asarray(x)
    if array.dtype.kind not in "biuO":
        raise TypeError(f"Posit arithmetic requires an integer intermediate, got {array.dtype}.")
    if array.dtype == np.uint64:
        return array.astype(np.int64 if int(array.max(initial=0)) <= INT64_MAX else object)
    return array


def magnitude(x):
    return max(-int(x.min(initial=0)), int(x.max(initial=0)))


def narrow(x):
    if x.dtype == object and magnitude(x) <= INT64_MAX:
        return x.astype(np.int64)
    return x


def multiply_integer(a, b):
    a, b = integer_array(a), integer_array(b)
    if magnitude(a) * magnitude(b) > INT64_MAX:
        a = a.astype(object)
    return a * b


def compact(x):
    """Drop common binary zeros before a dot product without changing any value."""
    bits = int(np.bitwise_or.reduce(x, axis=None, initial=0))
    shift = (bits & -bits).bit_length() - 1 if bits else 0
    return narrow(x >> shift), shift


def integer_planes(x, width):
    absolute = np.abs(x)
    negative = x < 0
    mask = (1 << width) - 1
    for shift in range(0, magnitude(x).bit_length(), width):
        part = ((absolute >> shift) & mask).astype(np.int64)
        if part.any():
            part[negative] *= -1
            yield shift, part


def wide_matmul(x, y):
    """Compose bounded int64 dot products into an exact wide accumulator."""
    inner_bits = (x.shape[1] - 1).bit_length()
    width = (62 - inner_bits) // 2
    result = np.zeros((x.shape[0], y.shape[1]), dtype=object)
    right = list(integer_planes(y, width))
    for x_shift, x_part in integer_planes(x, width):
        for y_shift, y_part in right:
            product = (x_part @ y_part).astype(object)
            result += product << (x_shift + y_shift)
    return result


def reference_product(x, y, bound):
    return wide_matmul(x, y) if bound > INT64_MAX else x @ y


def signed_digits(x):
    absolute = np.abs(x)
    negative = x < 0
    for offset in range(0, magnitude(x).bit_length(), 7):
        digit = ((absolute >> offset) & 127).astype(np.int8)
        if digit.any():
            digit[negative] *= -1
            yield offset, digit


class IntegerDot:
    """Use bounded int8 GEMMs and reconstruct wide sums without a floating conversion."""

    def __init__(self, torch, device):
        self.torch, self.device = torch, device
        self.calls = 0
        self.fallbacks = 0
        self.first_fallback = None

    def _prepare(self, a, rows, cols, right=False):
        padded = np.zeros((rows, cols), dtype=np.int8, order="F" if right else "C")
        padded[:a.shape[0], :a.shape[1]] = a
        return self.torch.from_numpy(padded).to(self.device)

    def product(self, x, y, bound):
        m, k = x.shape
        n = y.shape[1]
        wide = bound > INT64_MAX
        out = np.zeros((m, n), dtype=object if wide else np.int64)
        if not bound:
            return out
        padded_n = (n + 15) // 16 * 16
        # Each signed digit is at most 127. At K=8192 the int32 dot cannot overflow.
        for start in range(0, k, 8_192):
            stop = min(start + 8_192, k)
            padded_k = (stop - start + 15) // 16 * 16
            right = [(shift, self._prepare(digit, padded_k, padded_n, right=True))
                     for shift, digit in signed_digits(y[start:stop])]
            if not right:
                continue
            tile = min(8192, max(32, 2**22 // padded_k))
            for row in range(0, m, tile):
                count = min(tile, m - row)
                padded_m = max(32, (count + 15) // 16 * 16)
                target = out[row:row + count]
                sums = {}
                for left_shift, digit in signed_digits(x[row:row + count, start:stop]):
                    left = self._prepare(digit, padded_m, padded_k)
                    for right_shift, rhs in right:
                        power = left_shift + right_shift
                        # Seven-bit digits give shifts 0, 7, 14, 21 within each window.
                        # For the supported Posit widths, each window sum fits in int64.
                        window = power // 28 * 28 if wide else 0
                        partial = self.torch._int_mm(left, rhs).to(self.torch.int64) << (power - window)
                        if window in sums:
                            sums[window] += partial
                        else:
                            sums[window] = partial
                for window, total in sums.items():
                    values = total[:count, :n].cpu().numpy()
                    target += values.astype(object) << window if wide else values
        return out

    def __call__(self, x, y, bound):
        if x.shape[0] * x.shape[1] * y.shape[1] < 250_000:
            return reference_product(x, y, bound)
        fallback = ("not supported", "not_supported", "out of memory")
        try:
            result = self.product(x, y, bound)
        except RuntimeError as error:
            if not any(word in str(error).lower() for word in fallback):
                raise
            self.fallbacks += 1
            if self.first_fallback is None:
                self.first_fallback = str(error).splitlines()[0]
                print(f"Integer GEMM | this operation uses the exact CPU path | {self.first_fallback}", flush=True)
        else:
            self.calls += 1
            return result
        return reference_product(x, y, bound)


def configure_integer_dot(mode):
    global _DOT_RUNNER
    if mode not in {"auto", "cuda_integer", "cpu_integer", "numpy"}:
        raise ValueError("POSIT_MATMUL must be auto, cuda_integer, cpu_integer, or numpy.")
    _DOT_RUNNER = None
    if mode == "numpy":
        return integer_dot_info()
    try:
        import torch
    except ImportError:
        if mode != "auto":
            raise
        return integer_dot_info()
    if mode == "cuda_integer" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for the integer Posit backend.")
    target = "cuda" if mode in {"auto", "cuda_integer"} and torch.cuda.is_available() else "cpu"
    device = torch.device(target)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    candidate = IntegerDot(torch, device)
    rng = np.random.default_rng(77)
    left = rng.integers(-65_535, 65_536, (17, 39), dtype=np.int64)
    right = rng.integers(-65_535, 65_536, (39, 10), dtype=np.int64)
    bound = left.shape[1] * magnitude(left) * magnitude(right)
    try:
        got = candidate.product(left, right, bound)
    except (RuntimeError, AttributeError) as error:
        if mode != "auto":
            raise
        print(f"Integer GEMM preflight | exact NumPy fallback | {error}", flush=True)
        return integer_dot_info()
    if not np.array_equal(got, left @ right):
        raise ArithmeticError("Integer GEMM failed its exactness self-test.")
    _DOT_RUNNER = candidate
    return integer_dot_info()


def integer_dot_info():
    if _DOT_RUNNER is None:
        return {"mode": "numpy_exact", "device": "CPU", "accelerated_calls": 0, "fallback_calls": 0}
    torch, device = _DOT_RUNNER.torch, _DOT_RUNNER.device
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    return {"mode": f"torch_int8_{device.type}", "device": name, "torch": str(torch.__version__),
            "accelerated_calls": _DOT_RUNNER.calls, "fallback_calls": _DOT_RUNNER.fallbacks,
            "first_fallback": _DOT_RUNNER.first_fallback}


def integer_cuda_peak(reset=False):
    if _DOT_RUNNER is None or _DOT_RUNNER.device.type != "cuda":
        return None
    torch, device = _DOT_RUNNER.torch, _DOT_RUNNER.device
    if reset:
        torch.cuda.reset_peak_memory_stats(device)
    return torch.cuda.max_memory_allocated(device)


def exp_nonpositive(units, one_unit):
    # Divide the exponent by 128 for the alternating series, then square seven times.
    if units > 0:
        raise ValueError("Expected a nonpositive shifted logit.")
    if units < -100 * one_unit:
        return 0
    argument = (-units * FIXED_ONE) // (128 * one_unit)
    term = total = FIXED_ONE
    k = 1
    while term:
        term = (term * argument) // (k * FIXED_ONE)
        total += -term if k & 1 else term
        k += 1
    for _ in range(7):
        total = (total * total) // FIXED_ONE
    return total


def log_series(z):
    # log((1 + z) / (1 - z)) = 2 * (z + z**3 / 3 + z**5 / 5 + ...).
    square = (z * z) // FIXED_ONE
    term, divisor, total = z, 1, 0
    while term:
        total += term // divisor
        term = (term * square) // FIXED_ONE
        divisor += 2
    return 2 * total


FIXED_LOG_TWO = log_series(FIXED_ONE // 3)


def log_positive(units, one_unit):
    if units <= 0:
        raise ValueError("Logarithm requires a positive argument.")
    # Normalize to [1, 2) so the series parameter is at most 1/3.
    power = units.bit_length() - one_unit.bit_length()
    base = one_unit << max(0, power)
    significand = units << max(0, -power)
    z = ((significand - base) * FIXED_ONE) // (significand + base)
    return power * FIXED_LOG_TWO + log_series(z)


class Posit:
    def __init__(self, name):
        self.name = name
        self.bits, self.es = FORMATS[name]
        self.dtype = np.dtype(np.int8 if self.bits <= 8 else np.int16)
        self.top = (1 << (self.bits - 1)) - 1
        self.shift = (self.bits - 2) << self.es
        self.one_unit = 1 << self.shift
        levels = [self._level(code) for code in range(self.top + 1)]
        dtype = np.int64 if levels[-1] <= INT64_MAX else object
        self.levels = np.array(levels, dtype=dtype)
        self.signed_levels = np.concatenate((self.levels, -self.levels[:0:-1]))
        trailing = np.array([(value & -value).bit_length() - 1 if value else 127 for value in levels], dtype=np.int8)
        self.trailing_bits = np.concatenate((trailing, trailing[:0:-1]))

    def _level(self, code):
        if code == 0:
            return 0
        bit = self.bits - 2
        first = (code >> bit) & 1
        run = 0
        while bit >= 0 and ((code >> bit) & 1) == first:
            bit -= 1
            run += 1
        regime = run - 1 if first else -run
        bit -= 1
        used = min(self.es, max(0, bit + 1))
        fraction_bits = max(0, bit + 1 - used)
        exponent = ((code >> fraction_bits) & ((1 << used) - 1)) << (self.es - used)
        significand = (1 << fraction_bits) | (code & ((1 << fraction_bits) - 1))
        power = self.shift + (regime << self.es) + exponent - fraction_bits
        return significand << power

    def values(self, codes):
        return self.signed_levels[integer_array(codes)]

    @lru_cache(maxsize=128)
    def compact_table(self, shift):
        shifted = [int(level) >> shift for level in self.signed_levels]
        return np.array([value if abs(value) <= INT64_MAX else 0 for value in shifted], dtype=np.int64)

    def compact_values(self, codes):
        shift = int(self.trailing_bits[codes].min(initial=127))
        if shift == 127:
            return np.zeros(codes.shape, dtype=np.int64), 0
        if int(self.levels[magnitude(codes)]) >> shift > INT64_MAX:
            return compact(self.values(codes))
        return self.compact_table(shift)[codes], shift

    def truncate_units(self, numerator, denominator=1):
        """Round toward zero, including underflow to zero and finite saturation."""
        n, d = integer_array(numerator), integer_array(denominator)
        if n.dtype == object or d.dtype == object:
            n, d = n.astype(object), d.astype(object)
        if np.any(d <= 0):
            raise ValueError("A Posit conversion needs a positive denominator.")
        absolute = np.asarray(np.abs(n), dtype=n.dtype)
        units = integer_array(absolute // d)
        levels = self.levels if units.dtype != object else self.levels.astype(object, copy=False)
        code = np.searchsorted(levels, units, side="right") - 1
        return np.asarray(np.where(n < 0, -code, code), dtype=self.dtype)


def sum_units(x, axes):
    count = 1
    for axis in axes:
        count *= x.shape[axis]
    if x.dtype != object and count * magnitude(x) > INT64_MAX:
        x = x.astype(object)
    return x.sum(axis=axes), count


def exact_dot(a, b):
    x, x_shift = compact(a)
    y, y_shift = compact(b)
    return compact_product(x, y), x_shift + y_shift


def compact_product(x, y):
    bound = x.shape[1] * magnitude(x) * magnitude(y)
    return _DOT_RUNNER(x, y, bound) if _DOT_RUNNER is not None else reference_product(x, y, bound)
