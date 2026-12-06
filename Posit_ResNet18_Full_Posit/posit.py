"""Posit arithmetic with exact integer intermediates and signed code arrays."""

from fractions import Fraction
from math import isqrt

import numpy as np


FORMATS = {
    "P4z": (4, 0), "P4": (4, 1), "P4b": (4, 2),
    "P6z": (6, 0), "P6a": (6, 1), "P6b": (6, 2),
    "P8z": (8, 0), "P8a": (8, 1), "P8b": (8, 2),
    "P16a": (16, 1), "P16b": (16, 2),
}
INT64_MAX = (1 << 63) - 1
FIXED_ONE = 1 << 384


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
        self.signed_levels = np.concatenate((-self.levels[:0:-1], self.levels))
        self.one = self.literal(1)
        self._special = {}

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
        return self.signed_levels[integer_array(codes).astype(np.int64) + self.top]

    def round_units(self, numerator, denominator=1):
        """Round a signed rational number of minpos units, ties to even."""
        n, d = integer_array(numerator), integer_array(denominator)
        if n.dtype == object or d.dtype == object:
            n, d = n.astype(object), d.astype(object)
        absolute = np.asarray(np.abs(n), dtype=n.dtype)
        integer, remainder = integer_array(absolute // d), integer_array(absolute % d)
        levels = self.levels
        if integer.dtype == object and levels.dtype != object:
            levels = levels.astype(object)
        if levels.dtype == object:
            integer = np.asarray(integer, dtype=object)
        integer = integer_array(np.minimum(integer, integer_array(levels[-1])))
        lo = np.searchsorted(levels, integer, side="right") - 1
        hi = np.minimum(lo + 1, self.top)
        below, above = integer - levels[lo], levels[hi] - integer
        half = d - remainder
        upper = (below > above) | ((below == above) & ((remainder != 0) | (lo & 1 != 0)))
        upper |= (above - below == 1) & ((remainder > half) | ((remainder == half) & (lo & 1 != 0)))
        code = np.where(upper, hi, lo)
        return np.asarray(np.where(n < 0, -code, code), dtype=self.dtype)

    def _shift_units(self, numerator, shift):
        if shift >= 0:
            return self.round_units(multiply_integer(numerator, 1 << shift))
        return self.round_units(numerator, 1 << -shift)

    def literal(self, value):
        ratio = Fraction(value)
        return self.quantize(ratio.numerator, ratio.denominator)[()]

    def quantize(self, numerator, denominator):
        return self.round_units(multiply_integer(numerator, self.one_unit), denominator)

    def as_fraction(self, code):
        return Fraction(int(self.values(code)), self.one_unit)

    def from_float32_bits(self, raw):
        """Convert an IEEE checkpoint at import time using its integer bit pattern."""
        sign = (raw >> 31) != 0
        exponent = (raw >> 23) & 255
        if np.any(exponent == 255):
            raise ValueError("The checkpoint contains a nonfinite float32 value.")
        significand = (raw & ((1 << 23) - 1)).astype(np.int64)
        significand |= np.where(exponent != 0, 1 << 23, 0)
        significand[sign] *= -1
        output = np.zeros(raw.shape, dtype=self.dtype)
        for power in np.unique(exponent):
            mask = exponent == power
            shift = max(1, int(power)) - 150 + self.shift
            if shift >= -24:
                output[mask] = self._shift_units(significand[mask], shift)
        return output

    def add(self, a, b):
        return self.round_units(self.values(a) + self.values(b))

    def sub(self, a, b):
        return self.add(a, -b)

    def mul(self, a, b):
        return self._shift_units(multiply_integer(self.values(a), self.values(b)), -self.shift)

    def div(self, a, b):
        divisor = integer_array(self.values(b))
        if np.any(divisor == 0):
            raise ZeroDivisionError("Posit division by zero.")
        dividend = integer_array(multiply_integer(self.values(a), self.one_unit))
        signed = np.where(divisor < 0, -dividend, dividend)
        return self.round_units(signed, np.abs(divisor))

    def divide_by_count(self, a, count):
        return self.round_units(self.values(a), count)

    @staticmethod
    def sum_units(x, axes):
        count = 1
        for axis in axes:
            count *= x.shape[axis]
        if x.dtype != object and count * magnitude(x) > INT64_MAX:
            x = x.astype(object)
        return x.sum(axis=axes), count

    def reduce(self, a, axes, mean=False):
        total, count = self.sum_units(self.values(a), axes)
        return self.round_units(total, count if mean else 1)

    def reduce_product(self, a, b, axes, mean=False):
        total, count = self.sum_units(multiply_integer(self.values(a), self.values(b)), axes)
        divisor = self.one_unit * count if mean else self.one_unit
        return self.round_units(total, divisor)

    def matmul(self, a, b):
        x, x_shift = compact(self.values(a))
        y, y_shift = compact(self.values(b))
        bound = x.shape[1] * magnitude(x) * magnitude(y)
        total = wide_matmul(x, y) if bound > INT64_MAX else x @ y
        return self._shift_units(total, x_shift + y_shift - self.shift)

    def sqrt(self, codes):
        result = np.empty(codes.shape, dtype=self.dtype)
        for code in np.unique(codes):
            units = int(self.values(code))
            if units < 0:
                raise ValueError("Square root requires a nonnegative Posit.")
            square = units * self.one_unit
            root = isqrt(square)
            lo = int(np.searchsorted(self.levels, root, side="right")) - 1
            hi = min(lo + 1, self.top)
            midpoint = (int(self.levels[lo]) + int(self.levels[hi])) ** 2
            output = hi if 4 * square > midpoint or (4 * square == midpoint and lo & 1) else lo
            result[codes == code] = output
        return result

    def special(self, codes, op):
        return self.special_units(self.values(codes), op)

    def special_units(self, values, op):
        """Approximate exp/log with integer series, then round to a Posit code."""
        values = np.asarray(values)
        result = np.empty(values.shape, dtype=self.dtype)
        operation = {"exp": exp_nonpositive, "log": log_positive}[op]
        for units in np.unique(values):
            key = (op, int(units))
            if key not in self._special:
                value = operation(int(units), self.one_unit)
                self._special[key] = self.quantize(value, FIXED_ONE)[()]
            result[values == units] = self._special[key]
        return result
