"""Scaled Posit tensors and integer-only operations for Lu et al.'s training method."""

from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isqrt

import numpy as np

from posit_codec import (
    FIXED_ONE, INT64_MAX, Posit, compact_product, exp_nonpositive, integer_array,
    log_positive, magnitude, multiply_integer, sum_units,
)


ACTIVE_QUANT_TRACE = ContextVar("posit_quant_trace", default=None)


@lru_cache(maxsize=16)
def codec(name):
    return Posit(name)


@dataclass(frozen=True)
class Domain:
    name: str
    scale: int = 0

    @property
    def power(self):
        return self.scale - codec(self.name).shift


@dataclass(frozen=True)
class Tensor:
    codes: np.ndarray
    domain: Domain

    def with_codes(self, codes):
        return Tensor(codes, self.domain)

    @property
    def power(self):
        return self.domain.power

    @property
    def units(self):
        return codec(self.domain.name).values(self.codes)


@lru_cache(maxsize=128)
def rtz_thresholds(name, shift, denominator):
    # RTZ selects the last level <= abs(n) * 2**shift / denominator.
    # Search at the original integer scale to avoid widening the whole tensor.
    divisor = 1 << max(shift, 0)
    factor = denominator << max(-shift, 0)
    thresholds = []
    for level in codec(name).levels:
        threshold = (int(level) * factor + divisor - 1) // divisor
        if threshold > INT64_MAX:
            break
        thresholds.append(threshold)
    return np.array(thresholds, dtype=np.int64)


def scaled_encode(domain, numerator, power=0, denominator=1):
    event = ACTIVE_QUANT_TRACE.get()
    shift = power - domain.power
    fmt = codec(domain.name)
    if (event is None and isinstance(numerator, np.ndarray) and numerator.dtype.kind == "i"
            and numerator.size >= 1024 and isinstance(denominator, (int, np.integer)) and denominator > 0):
        integers = numerator.astype(np.int64, copy=False)
        if int(integers.min()) >= -INT64_MAX:
            thresholds = rtz_thresholds(domain.name, shift, int(denominator))
            codes = np.searchsorted(thresholds, np.abs(integers), side="right") - 1
            return Tensor(np.where(integers < 0, -codes, codes).astype(fmt.dtype), domain)
    if shift >= 0:
        numerator = multiply_integer(numerator, 1 << shift)
    else:
        denominator = multiply_integer(denominator, 1 << -shift)
    codes = fmt.truncate_units(numerator, denominator)
    if event is not None:
        trace, role, key = event
        trace.quantization(role, key, domain, numerator, denominator, codes)
    return Tensor(codes, domain)


def literal(value, domain=Domain("P16a")):
    ratio = Fraction(value)
    return scaled_encode(domain, ratio.numerator, denominator=ratio.denominator)


@lru_cache(maxsize=96)
def cast_table(source, domain):
    return scaled_encode(domain, codec(source.name).signed_levels, source.power).codes


def cast(domain, tensor):
    if domain == tensor.domain:
        return tensor
    if ACTIVE_QUANT_TRACE.get() is None and tensor.codes.size >= len(codec(tensor.domain.name).signed_levels):
        return Tensor(cast_table(tensor.domain, domain)[tensor.codes], domain)
    return scaled_encode(domain, tensor.units, tensor.power)


def as_fraction(tensor):
    return Fraction(int(tensor.units)) * Fraction(2) ** tensor.power


def summed_fraction(tensor):
    units, _ = sum_units(integer_array(tensor.units), tuple(range(tensor.codes.ndim)))
    return Fraction(int(units)) * Fraction(2) ** tensor.power


def combine(a, a_power, b, b_power):
    power = min(a_power, b_power)
    a = integer_array(multiply_integer(a, 1 << (a_power - power)))
    b = integer_array(multiply_integer(b, 1 << (b_power - power)))
    if magnitude(a) + magnitude(b) > INT64_MAX:
        a = a.astype(object)
    return a + b, power


def add(domain, a, b):
    return scaled_encode(domain, *combine(a.units, a.power, b.units, b.power))


def sub(domain, a, b):
    return scaled_encode(domain, *combine(a.units, a.power, -b.units, b.power))


def mul(domain, a, b):
    return scaled_encode(domain, multiply_integer(a.units, b.units), a.power + b.power)


def div(domain, a, b):
    denominator = integer_array(b.units)
    if np.any(denominator == 0):
        raise ZeroDivisionError("Posit division by zero.")
    numerator = integer_array(a.units)
    numerator = np.where(denominator < 0, -numerator, numerator)
    return scaled_encode(domain, numerator, a.power - b.power, np.abs(denominator))


def ratio(domain, x, count):
    return scaled_encode(domain, x.units, x.power, count)


def dot(domain, a, b):
    left, left_shift = codec(a.domain.name).compact_values(a.codes)
    right, right_shift = codec(b.domain.name).compact_values(b.codes)
    return scaled_encode(domain, compact_product(left, right), a.power + b.power + left_shift + right_shift)


def reduce_sum(domain, x, axes, mean=False):
    result, count = sum_units(x.units, axes)
    return scaled_encode(domain, result, x.power, count if mean else 1)


def reduce_times(domain, a, b, axes, mean=False):
    result, count = sum_units(multiply_integer(a.units, b.units), axes)
    return scaled_encode(domain, result, a.power + b.power, count if mean else 1)


def axpy(domain, a, alpha, b, subtract=False):
    product = multiply_integer(alpha.units, b.units)
    if subtract:
        product = -product
    return scaled_encode(domain, *combine(a.units, a.power, product, alpha.power + b.power))


def linear_combination(domain, a, alpha, b, beta):
    a_units = multiply_integer(a.units, alpha.units)
    b_units = multiply_integer(b.units, beta.units)
    return scaled_encode(domain, *combine(a_units, a.power + alpha.power, b_units, b.power + beta.power))


def sqrt(domain, x):
    power = x.power - 2 * domain.power
    units = integer_array(x.units)
    if np.any(units < 0):
        raise ValueError("Posit square root requires nonnegative inputs.")
    roots = []
    for value in units.flat:
        shifted = int(value) << power if power >= 0 else int(value) >> -power
        roots.append(isqrt(shifted))
    return Tensor(codec(domain.name).truncate_units(np.asarray(roots).reshape(units.shape)), domain)


LOG_BITS = 20
LOG_ONE = 1 << LOG_BITS


@lru_cache(maxsize=65_536)
def log2_units(value):
    """Binary log in fixed point, with a 20-bit fractional field."""
    exponent = value.bit_length() - 1
    mantissa = (value << 48) >> exponent
    fraction = 0
    for _ in range(LOG_BITS):
        mantissa = (mantissa * mantissa) >> 48
        fraction <<= 1
        if mantissa >= (2 << 48):
            mantissa >>= 1
            fraction += 1
    return exponent * LOG_ONE + fraction


class Precision:
    def __init__(self, fmt, scales=None, warm=False, sigma=2):
        self.fmt, self.scales, self.warm, self.sigma = fmt, scales or {}, warm, sigma
        self.grad_fmt = {4: "P4b", 6: "P6b", 8: "P8b", 16: "P16b"}[codec(fmt).bits]
        self.collect = False
        self.trace = None
        self.promote_activation = None
        self.log_sum, self.counts = Counter(), Counter()

    def domain(self, role, key, bn=False):
        backward = role in {"E", "G", "M"}
        if self.warm or bn:
            name = "P16b" if backward else "P16a"
        else:
            name = self.grad_fmt if backward else self.fmt
        if role == "A" and self.promote_activation is not None and self.promote_activation(key):
            name = "P16a"
        power = 0 if self.warm else self.scales.get(f"{role}/{key}", 0)
        return Domain(name, power)

    def apply(self, role, key, operation, *args, bn=False, **kwargs):
        domain = self.domain(role, key, bn)
        if self.trace is None:
            value = operation(domain, *args, **kwargs)
        else:
            token = ACTIVE_QUANT_TRACE.set((self.trace, role, key))
            try:
                value = operation(domain, *args, **kwargs)
            finally:
                ACTIVE_QUANT_TRACE.reset(token)
        if self.collect:
            self.observe(role, key, value)
        return value

    def observe(self, role, key, tensor):
        key = f"{role}/{key}"
        data = tensor.codes.reshape(-1)
        data = np.abs(data[::max(1, (len(data) + 8191) // 8192)].astype(np.int32))
        freq = np.bincount(data)
        count = int(freq[1:].sum())
        self.counts[key] += count
        if count:
            levels = codec(tensor.domain.name).levels
            total = sum(int(freq[i]) * log2_units(int(levels[i])) for i in np.flatnonzero(freq[1:]) + 1)
            self.log_sum[key] += total + count * tensor.power * LOG_ONE

    def calibration(self):
        scales = {}
        for key, count in self.counts.items():
            if count:
                center = round(Fraction(self.log_sum[key], count * LOG_ONE))
            else:
                # An all-zero tensor has no log center. Zero represents exactly at scale 1.
                center = -self.sigma
            scales[key] = center + self.sigma
        return scales


@lru_cache(maxsize=65_536)
def integer_special(units, power, op):
    if power >= 0:
        units, denominator = units << power, 1
    else:
        denominator = 1 << -power
    operation = exp_nonpositive if op == "exp" else log_positive
    return operation(units, denominator)


def special(domain, units, power, op):
    result = np.empty(units.shape, dtype=codec(domain.name).dtype)
    for value in np.unique(units):
        fixed = integer_special(int(value), power, op)
        result[units == value] = scaled_encode(domain, fixed, denominator=FIXED_ONE).codes[()]
    return Tensor(result, domain)


def cross_entropy(policy, logits, labels, gradient=False):
    loss_domain = Domain("P16a")
    shifted = sub(loss_domain, logits, logits.with_codes(logits.codes.max(axis=1, keepdims=True)))
    exp = special(loss_domain, shifted.units, shifted.power, "exp")
    total, _ = sum_units(exp.units, (1,))
    rows = np.arange(len(labels))
    logarithm = special(loss_domain, total, exp.power, "log")
    losses = sub(loss_domain, logarithm, shifted.with_codes(shifted.codes[rows, labels]))
    if not gradient:
        return losses
    numerators = exp.units.copy()
    numerators[rows, labels] -= total
    delta = policy.apply("E", "loss.logits", scaled_encode, numerators,
                         denominator=multiply_integer(total[:, None], len(labels)))
    return losses, delta
