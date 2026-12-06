import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np

from posit import FORMATS, Posit, wide_matmul
from resnet import Conv, Parameter, cross_entropy


def nearest(p, value):
    """Independent scalar reference for small formats."""
    return min(range(-p.top, p.top + 1), key=lambda q: (abs(p.as_fraction(q) - value), q & 1))


class PositTests(unittest.TestCase):
    def test_scalar_rounding_against_rationals(self):
        p = Posit("P4")
        for a in range(-p.top, p.top + 1):
            x = p.as_fraction(a)
            for b in range(-p.top, p.top + 1):
                y = p.as_fraction(b)
                self.assertEqual(p.add(a, b), nearest(p, x + y))
                self.assertEqual(p.mul(a, b), nearest(p, x * y))
                if b:
                    self.assertEqual(p.div(a, b), nearest(p, x / y))
        for ratio in (Fraction(1, 32), Fraction(1, 32) + Fraction(1, 1 << 64), Fraction(5, 8)):
            self.assertEqual(p.literal(ratio), nearest(p, ratio))

    def test_all_formats_have_exact_one_and_finite_limits(self):
        for name, (bits, es) in FORMATS.items():
            with self.subTest(name=name):
                p = Posit(name)
                exponent = (bits - 2) << es
                self.assertEqual(p.as_fraction(p.one), 1)
                self.assertEqual(p.as_fraction(1), Fraction(1, 1 << exponent))
                self.assertEqual(p.as_fraction(p.top), 1 << exponent)
                self.assertEqual(p.as_fraction(p.sqrt(np.array(p.one))), 1)
                self.assertEqual(p.literal(p.as_fraction(p.top) * 100), p.top)

    def test_wide_accumulation_keeps_small_terms_and_saturates(self):
        p = Posit("P16b")
        x = np.array([[p.top, p.top, p.one]], dtype=p.dtype)
        y = np.array([[p.top, -p.top, p.one], [p.top, p.top, p.one]], dtype=p.dtype).T
        np.testing.assert_array_equal(p.matmul(x, y), [[p.one, p.top]])

    def test_wide_division_scales_scalar_numerator_against_vector(self):
        p = Posit("P16b")
        divisors = np.array([p.one, -p.literal(2), p.top, -1], dtype=p.dtype)
        np.testing.assert_array_equal(p.div(p.one, divisors), [p.one, p.literal("-0.5"), 1, -p.top])

    def test_wide_matrix_products_match_python_integers(self):
        a = np.array([[1 << 93, -(1 << 48), 7], [0, 1, -9]], dtype=object)
        b = np.array([[1 << 73, 2], [-5, -(1 << 51)], [3, 0]], dtype=object)
        np.testing.assert_array_equal(wide_matmul(a, b), a @ b)

    def test_checkpoint_conversion_uses_integer_ieee_bits(self):
        for name in ("P4", "P8a", "P16a", "P16b"):
            p = Posit(name)
            bits = np.array([0, 0x80000000, 1, 0x3F800000, 0xBF000000, 0x41200000, 0x7F7FFFFF], dtype=np.uint32)
            expected = [0, 0, 0, p.one, p.literal("-0.5"), p.literal(10), p.top]
            np.testing.assert_array_equal(p.from_float32_bits(bits), expected)

    def test_convolution_backward_with_stride(self):
        p = Posit("P8a")

        class SmallModel:
            def __init__(self):
                self.p = p

            def weight(self, name, shape, fan, normal):
                return Parameter(np.full(shape, p.one, dtype=p.dtype))

        layer = Conv(SmallModel(), "conv", 1, 1, 3, 2)
        x = np.full((1, 4, 4, 1), p.one, dtype=p.dtype)
        y = layer.forward(x, training=True)
        dy = np.full_like(y, p.one)
        dx = layer.backward(dy)
        np.testing.assert_array_equal(p.values(y[0, :, :, 0]) // p.one_unit, [[4, 6], [6, 9]])
        np.testing.assert_array_equal(p.values(dx[0, :, :, 0]) // p.one_unit,
                                      [[1, 2, 1, 1], [2, 4, 2, 2], [1, 2, 1, 1], [1, 2, 1, 1]])
        np.testing.assert_array_equal(p.values(layer.weight.grad[0, :, :, 0]) // p.one_unit,
                                      [[1, 2, 2], [2, 4, 4], [2, 4, 4]])

    def test_loss_handles_sum_larger_than_format_max(self):
        p = Posit("P4z")
        logits = np.zeros((1, 10), dtype=p.dtype)
        loss, grad = cross_entropy(p, logits, np.array([0]), gradient=True)
        self.assertEqual(loss, p.literal("2.302585092994045684"))
        self.assertEqual(grad.dtype, p.dtype)
        self.assertLess(grad[0, 0], 0)

    def test_exp_and_log_match_decimal_reference(self):
        for name in FORMATS:
            p = Posit(name)
            codes = np.arange(0, p.top + 1, max(1, p.top // 128), dtype=p.dtype)
            with self.subTest(name=name), localcontext() as ctx:
                ctx.prec = 100
                values = [Decimal(int(units)) / p.one_unit for units in p.values(codes)]
                exp = [p.literal((-value).exp()) if value <= 100 else 0 for value in values]
                log = [p.literal(value.ln()) for value in values[1:]]
                np.testing.assert_array_equal(p.special(-codes, "exp"), exp)
                np.testing.assert_array_equal(p.special(codes[1:], "log"), log)


if __name__ == "__main__":
    unittest.main()
