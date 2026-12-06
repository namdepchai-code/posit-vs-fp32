import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from experiment import RECIPE, Options, emit_slide_bundle, encode_fp32_state, locate_fp32_warmup, lr_for, should_validate
from measurements70 import classifier_summary, pack_posit, prediction_rows, unpack_posit
from posit_codec import FORMATS, compact
from scaled_posit import Domain, Tensor, as_fraction, cast, codec, literal, scaled_encode
from slide_report import collect_cases, match_predictions


class SlideProtocolTests(unittest.TestCase):
    def test_fp32_checkpoint_can_be_mounted_directly_or_in_baseline_bundle(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "baseline"
            checkpoint = output / "FP32/fp32_warmup.npz"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"exact checkpoint bytes")
            self.assertEqual(locate_fp32_warmup("", (output,)), checkpoint)
            emit_slide_bundle(output)
            bundle = output / "slide_bundle.zip"
            with ZipFile(bundle) as archive:
                self.assertIn("FP32/fp32_warmup.npz", archive.namelist())
            mounted = root / "mounted"
            mounted.mkdir()
            zip_only = mounted / bundle.name
            zip_only.write_bytes(bundle.read_bytes())
            destination = root / "cache"
            for requested in ("", str(zip_only), str(mounted)):
                found = locate_fp32_warmup(requested, (mounted,), destination)
                self.assertEqual(found.read_bytes(), checkpoint.read_bytes())
            with self.assertRaisesRegex(FileNotFoundError, "Run and save notebook 00"):
                locate_fp32_warmup("", (root / "other",), destination)

    def test_compact_codes_match_exact_decode(self):
        rng = np.random.default_rng(17)
        for name in FORMATS:
            fmt = codec(name)
            codes = rng.integers(-fmt.top, fmt.top + 1, (13, 17), dtype=fmt.dtype)
            for sample in (codes, codes // 2, np.zeros_like(codes)):
                values = np.array([fmt.levels[abs(int(c))] * (-1 if c < 0 else 1) for c in sample.flat],
                                  dtype=fmt.levels.dtype).reshape(sample.shape)
                expected, old_shift = compact(values)
                actual, shift = fmt.compact_values(sample)
                self.assertEqual(shift, old_shift)
                np.testing.assert_array_equal(actual, expected)

    def test_integer_rtz_thresholds_match_wide_reference(self):
        rng = np.random.default_rng(122)
        values = rng.integers(-(1 << 60), 1 << 60, 2048, dtype=np.int64)
        values[:5] = [0, -1, 1, 8, -8]
        for name in ("P4z", "P8a", "P16a", "P16b"):
            fmt = codec(name)
            domain = Domain(name, -3)
            for shift in (-101, -32, 0, 13, 127):
                divisor = 31 << max(-shift, 0)
                expected = fmt.truncate_units(values.astype(object) << max(shift, 0), divisor)
                actual = scaled_encode(domain, values, domain.power + shift, 31).codes
                np.testing.assert_array_equal(actual, expected)

    def test_cast_lookup_preserves_signed_codes_and_scale(self):
        source, target = Domain("P16b", -3), Domain("P8a", 1)
        fmt = codec(source.name)
        codes = np.arange(-fmt.top, fmt.top + 1, dtype=fmt.dtype)
        tensor = Tensor(codes, source)
        expected = scaled_encode(target, tensor.units, tensor.power).codes
        np.testing.assert_array_equal(cast(target, tensor).codes, expected)

    def test_fp32_warmup_conversion_matches_exact_rtz(self):
        from fractions import Fraction

        values = np.array([0.0, -0.0, 1.0, -1.5, 0.1, -0.1, 2.0**-149, -2.0**-126, 2.0**126], dtype=np.float32)
        for name in ("P4z", "P8a", "P16b"):
            for scale in (-10, 0, 4):
                domain = Domain(name, scale)
                expected = [literal(Fraction(float(value)), domain).codes.item() for value in values]
                np.testing.assert_array_equal(encode_fp32_state(domain, values).codes, expected)

    def test_pack_posit_signed_codes_and_padding(self):
        for bits in (4, 6, 8, 16):
            signed = np.arange(-(1 << (bits - 1)) + 1, (1 << (bits - 1)), dtype=np.int16)[::3]
            self.assertTrue(np.array_equal(unpack_posit(pack_posit(signed, bits), len(signed), bits), signed))

    def test_70_epoch_schedule(self):
        config = Options(70, 1, 8, 4, 8, val_every=5)
        for start, end in ((14, 15), (35, 36), (58, 59)):
            self.assertGreater(as_fraction(lr_for(config, start)), 9 * as_fraction(lr_for(config, end)))
        self.assertEqual([epoch for epoch in range(1, 71) if should_validate(epoch, config)],
                         [1, 2, *range(5, 71, 5)])

    def test_prediction_rows_preserve_tie_break_and_margin(self):
        rows = prediction_rows(["a", "b"], np.array([1, 0]), np.array([[2, 2, 1], [7, 1, 3]]))
        self.assertEqual([r["predicted"] for r in rows], [0, 0])
        self.assertEqual([r["margin"] for r in rows], [0, 4])
        self.assertEqual(classifier_summary(np.eye(10, dtype=np.int64), [1.0, 3.0])["macro_f1_pct"], 100)

    def test_paired_predictions_align_by_image_and_validate_labels(self):
        a = [{"image": "a", "label": "0"}, {"image": "b", "label": "1"}]
        self.assertEqual(match_predictions(a, a[::-1], 2), [(a[0], a[0]), (a[1], a[1])])
        with self.assertRaisesRegex(ValueError, "Label mismatch"):
            match_predictions(a, [{"image": "a", "label": "1"}, a[1]], 2)

    def test_collector_filters_epochs_and_keeps_splits_separate(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            for index, (format_name, split, epochs) in enumerate((("FP32", "s1", 70), ("P8a", "s1", 70),
                                                                 ("P4", "s2", 70), ("P4z", "s1", 2))):
                case = root / str(index) / format_name
                case.mkdir(parents=True)
                info = {"format_wa": format_name, "epochs_completed": epochs,
                        "signature": {"recipe": RECIPE, "split": split, "options": {"epochs": epochs}}}
                (case / "metrics.json").write_text(json.dumps(info), encoding="utf-8")
            groups = list(collect_cases([root], 70).values())
            self.assertEqual({frozenset(group) for group in groups}, {frozenset(("FP32", "P8a")), frozenset(("P4",))})


if __name__ == "__main__":
    unittest.main()
