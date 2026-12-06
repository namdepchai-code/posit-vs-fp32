from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from posit_codec import FORMATS
from cifar_data import CLASSES, Sample, balanced_prefix, locate_cifar
from diagnostics import DiagnosticTrace, paired_delta
from scaled_posit import Domain, Precision, Tensor, as_fraction, codec, dot, literal, scaled_encode


class FullPositTests(unittest.TestCase):
    def test_trace_distinguishes_zero_underflow_and_clipping(self):
        trace = DiagnosticTrace("test")
        p = Precision("P4")
        p.trace = trace
        # P4 unscaled minpos is 1/16 and maxpos is 16.
        out = p.apply("A", "input", scaled_encode, np.asarray([0, 1, -2, 512, -513]), denominator=32)
        row, = trace.quantization_rows()
        self.assertEqual(out.codes.tolist(), [0, 0, -1, 7, -7])
        self.assertEqual((row["sampled"], row["input_nonzero"], row["underflow"], row["clipped"]), (5, 4, 1, 1))
        trace.update("weight", out, out, out)
        self.assertEqual(trace.update_rows()[0]["unchanged_with_step"], 3)

    def test_paired_accuracy_and_balanced_probe(self):
        a = {"correct_by_image": [True, True, False, False]}
        b = {"correct_by_image": [False, False, True, False]}
        self.assertEqual(paired_delta(a, b), {"lost": 2, "gained": 1, "delta_pp": -25, "paired_p_value": 1})
        samples = [Sample(Path(f"{i}.png"), i // 3, str(i)) for i in range(30)]
        self.assertEqual([row.label for row in balanced_prefix(samples, 10)], list(range(10)))

    def test_cifar_discovery_with_two_roots_and_explicit_override(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "datasets" / "swaroopkml" / "cifar10-pngs-in-folders" / "cifar10"
            duplicate = root / "aaa-other" / "cifar10"
            for candidate in (original, duplicate):
                for split, size in (("train", 2), ("test", 1)):
                    for label in CLASSES:
                        folder = candidate / split / label
                        folder.mkdir(parents=True)
                        for item in range(size):
                            (folder / f"{item}.png").touch()
            with patch("cifar_data.KAGGLE_INPUT", root):
                self.assertEqual(locate_cifar("", root / "cache", False), original)
                self.assertEqual(locate_cifar(duplicate, root / "cache", False), duplicate)
            with self.assertRaisesRegex(FileNotFoundError, "complete CIFAR-10"):
                locate_cifar(root, root / "cache", False, require_full=True)

    def test_rtz_tiny_values_truncate_to_zero_and_extremes_saturate(self):
        for name in FORMATS:
            p = codec(name)
            domain = Domain(name, -2)
            minpos = Fraction(2) ** domain.power
            maximum = Fraction(int(p.levels[-1])) * minpos
            with self.subTest(name=name):
                self.assertEqual(literal(minpos * Fraction(7, 8), domain).codes[()], 0)
                self.assertEqual(literal(-minpos * Fraction(7, 8), domain).codes[()], 0)
                self.assertEqual(literal(minpos, domain).codes[()], 1)
                self.assertEqual(literal(maximum * 100, domain).codes[()], p.top)
                self.assertEqual(literal(-maximum * 100, domain).codes[()], -p.top)
        p4 = Domain("P4")
        self.assertEqual(as_fraction(literal(Fraction(3, 16), p4)), Fraction(1, 16))
        self.assertEqual(as_fraction(literal(Fraction(-3, 16), p4)), Fraction(-1, 16))

    def test_integer_dot_respects_two_separate_tensor_scales(self):
        a = scaled_encode(Domain("P8a", -2), np.array([[1, 2]]), -2)
        b = scaled_encode(Domain("P6b", 1), np.array([[2], [3]]))
        result = dot(Domain("P16a"), a, b)
        self.assertEqual(as_fraction(result.with_codes(result.codes[0, 0])), 2)

    def test_large_dot_cancellation_keeps_small_term(self):
        p = codec("P16b")
        domain = Domain("P16b")
        one = literal(1, domain).codes[()]
        a = Tensor(np.array([[p.top, p.top, one]], dtype=p.dtype), domain)
        b = Tensor(np.array([[p.top], [-p.top], [one]], dtype=p.dtype), domain)
        result = dot(domain, a, b)
        self.assertEqual(as_fraction(result.with_codes(result.codes[0, 0])), 1)

    def test_log_scaling_and_posit_roles(self):
        policy = Precision("P8a", sigma=2)
        template = scaled_encode(Domain("P16a", -2), np.array([0, -1, 4, 16]), -2)
        policy.observe("A", "test", template)
        policy.observe("G", "empty", scaled_encode(Domain("P16a"), np.zeros(4, dtype=np.int64)))
        self.assertEqual(policy.calibration(), {"A/test": 2, "G/empty": 0})
        policy = Precision("P8a", policy.calibration())
        self.assertEqual(policy.domain("A", "test"), Domain("P8a", 2))
        self.assertEqual(policy.domain("G", "weight").name, "P8b")
        self.assertEqual(policy.domain("G", "bn.weight", bn=True).name, "P16b")
        self.assertEqual(policy.domain("B", "bn.running_var", bn=True).name, "P16a")


if __name__ == "__main__":
    unittest.main()
