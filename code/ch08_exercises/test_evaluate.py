"""evaluate.py 的标准库 unittest 回归检查。

从仓库根目录运行::

    python -m unittest discover -s code/ch08_exercises -p "test_*.py" -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402


class SyntheticDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = ev.make_synthetic_dataset()

    def test_fixed_seed_and_shapes(self) -> None:
        other = ev.make_synthetic_dataset()
        self.assertEqual(self.dataset.clean.shape, (108, 1101))
        np.testing.assert_array_equal(self.dataset.wavenumber, other.wavenumber)
        np.testing.assert_array_equal(self.dataset.clean, other.clean)
        self.assertEqual(self.dataset.peaks, other.peaks)
        for condition in ("mild", "strong"):
            np.testing.assert_array_equal(
                self.dataset.observations[condition], other.observations[condition]
            )

    def test_batches_are_disjoint_and_both_noise_conditions_share_truth(self) -> None:
        train = self.dataset.indices("train")
        validation = self.dataset.indices("validation")
        test = self.dataset.indices("test")
        self.assertEqual((train.size, validation.size, test.size), (36, 24, 48))
        seen: set[str] = set()
        for indices, prefix in ((train, "T"), (validation, "V"), (test, "U")):
            batches = {self.dataset.batch_ids[index] for index in indices}
            self.assertTrue(all(batch.startswith(prefix) for batch in batches))
            self.assertFalse(seen.intersection(batches))
            seen.update(batches)
        mild = self.dataset.observations["mild"]
        strong = self.dataset.observations["strong"]
        self.assertGreater(float(np.std((strong - mild)[test])), 0.0)
        self.assertEqual(self.dataset.peaks, ev.make_synthetic_dataset().peaks)

    def test_clean_spectrum_matches_analytic_peak_metadata(self) -> None:
        index = 0
        rebuilt = np.zeros_like(self.dataset.wavenumber)
        for peak in self.dataset.peaks[index]:
            self.assertAlmostEqual(peak.area, ev.gaussian_area(peak.height, peak.fwhm_cm1))
            rebuilt += ev.gaussian_peak(
                self.dataset.wavenumber, peak.center_cm1, peak.fwhm_cm1, peak.height
            )
        np.testing.assert_allclose(rebuilt, self.dataset.clean[index], atol=1e-15)
        self.assertTrue(any(p.is_weak for p in self.dataset.peaks[index]))
        self.assertTrue(any(not p.is_weak for p in self.dataset.peaks[index]))


class BaselineTests(unittest.TestCase):
    def test_constant_is_preserved(self) -> None:
        constant = np.full((2, 101), 3.7)
        for output in (
            ev.identity_baseline(constant),
            ev.moving_average(constant, 9),
            ev.savitzky_golay(constant, 21, 3),
        ):
            np.testing.assert_allclose(output, constant, atol=1e-12)

    def test_linear_trend_is_preserved_in_interior(self) -> None:
        x = np.arange(301, dtype=float)
        moving = ev.moving_average(x[None, :], 9)[0]
        golay = ev.savitzky_golay(x[None, :], 21, 3)[0]
        np.testing.assert_allclose(moving[20:-20], x[20:-20], atol=1e-11)
        np.testing.assert_allclose(golay[20:-20], x[20:-20], atol=1e-11)

    def test_noise_is_reduced_around_a_constant_baseline(self) -> None:
        rng = np.random.default_rng(5)
        constant = np.full((1, 501), 2.0)
        noisy = constant + rng.normal(0.0, 0.03, size=constant.shape)
        self.assertLess(float(np.std(ev.moving_average(noisy, 15) - constant)), 0.01)
        self.assertLess(float(np.std(ev.savitzky_golay(noisy, 21, 3) - constant)), 0.015)

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ev.moving_average(np.ones((1, 20)), 4)
        with self.assertRaises(ValueError):
            ev.savitzky_golay(np.ones((1, 20)), 21, 3)
        with self.assertRaises(ValueError):
            ev.savitzky_golay(np.ones((1, 30)), 7, 7)
        bad = np.ones((1, 20))
        bad[0, 3] = np.nan
        with self.assertRaises(ValueError):
            ev.identity_baseline(bad)


class PeakMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = ev.make_synthetic_dataset()
        cls.criteria = ev.AcceptanceCriteria()
        cls.index = 0
        cls.axis = cls.dataset.wavenumber
        cls.reference = cls.dataset.clean[cls.index]
        cls.peaks = cls.dataset.peaks[cls.index]

    def evaluate(self, candidate: np.ndarray) -> ev.SpectrumResult:
        return ev.evaluate_spectrum(
            self.axis,
            self.reference,
            candidate,
            self.peaks,
            sample_id=self.dataset.sample_ids[self.index],
            criteria=self.criteria,
        )

    def test_clean_reference_recovers_truth(self) -> None:
        result = self.evaluate(self.reference)
        self.assertTrue(result.accepted)
        self.assertEqual(result.false_peaks, ())
        self.assertLess(result.profile_rmse, 1e-12)
        for peak in result.peaks:
            self.assertEqual(peak.status, "detected")
            self.assertLess(abs(peak.position_error_cm1), 0.01)
            self.assertLess(abs(peak.fwhm_rel_error_pct), 1.0)
            self.assertLess(abs(peak.area_rel_error_pct), 1.0)

    def test_cubic_background_is_removed_by_baseline_estimate(self) -> None:
        t = 2.0 * (self.axis - self.axis[0]) / (self.axis[-1] - self.axis[0]) - 1.0
        background = 0.04 - 0.06 * t + 0.08 * t**2 - 0.03 * t**3
        result = self.evaluate(self.reference + background)
        self.assertTrue(result.accepted)
        self.assertEqual(result.false_peaks, ())
        for peak in result.peaks:
            self.assertLess(abs(peak.position_error_cm1), 0.01)
            self.assertLess(abs(peak.area_rel_error_pct), 1e-5)

    def test_deleted_weak_peak_is_missed_not_reported_as_zero(self) -> None:
        satellite = next(p for p in self.peaks if p.name == "weak_4_satellite")
        candidate = self.reference - ev.gaussian_peak(
            self.axis, satellite.center_cm1, satellite.fwhm_cm1, satellite.height
        )
        result = self.evaluate(candidate)
        missed = next(p for p in result.peaks if p.peak_name == satellite.name)
        self.assertEqual(missed.status, "missed")
        self.assertEqual(missed.flags, ("missed",))
        self.assertIsNone(missed.measured_center_cm1)
        self.assertIsNone(missed.measured_fwhm_cm1)
        self.assertIsNone(missed.measured_area)
        self.assertIsNone(missed.position_error_cm1)
        self.assertIn("missed", result.flags)
        self.assertTrue(all(p.status == "detected" for p in result.peaks if p is not missed))

    def test_all_zero_candidate_has_only_unavailable_peak_metrics(self) -> None:
        result = self.evaluate(np.zeros_like(self.reference))
        self.assertFalse(result.accepted)
        self.assertTrue(all(p.status == "missed" for p in result.peaks))
        summary = ev.summarize_results([result])
        self.assertEqual(summary["n_detected"], 0)
        self.assertIsNone(summary["position_abs_error_mean_cm1"])
        self.assertIsNone(summary["area_abs_rel_error_mean_pct"])
        self.assertEqual(summary["weak_peak_flag_counts"].get("missed"), summary["n_weak_reference_peaks"])

    def test_extra_band_is_flagged_at_its_true_location(self) -> None:
        candidate = self.reference + ev.gaussian_peak(self.axis, 1360.0, 10.0, 0.12)
        result = self.evaluate(candidate)
        self.assertIn("false_peak", result.flags)
        self.assertEqual(len(result.false_peaks), 1)
        self.assertAlmostEqual(result.false_peaks[0].position_cm1, 1360.0, delta=0.5)
        self.assertGreater(result.false_peaks[0].height, 0.10)

    def test_prediction_contract_rejects_wrong_shape_and_nonfinite(self) -> None:
        test = self.dataset.test_observations("strong")
        self.assertEqual(test.shape, (48, 1101))
        with self.assertRaises(ValueError):
            ev.evaluate_predictions(
                self.dataset, test[:-1], method="bad_shape", condition="strong"
            )
        bad = test.copy()
        bad[0, 10] = np.nan
        with self.assertRaises(ValueError):
            ev.evaluate_predictions(self.dataset, bad, method="nan", condition="strong")


class EndToEndTests(unittest.TestCase):
    def test_full_report_is_reproducible_and_contains_failures(self) -> None:
        benchmark = ev.run_benchmark()
        self.assertEqual(benchmark["selected"]["moving_average"], {"window": 9})
        self.assertEqual(
            benchmark["selected"]["savgol"], {"window_length": 21, "polyorder": 3}
        )
        tests = [result for group in benchmark["results"].values() for result in group]
        self.assertTrue(any(result.false_peaks for result in tests))
        with tempfile.TemporaryDirectory() as temporary:
            paths = ev.write_benchmark_outputs(benchmark, temporary)
            self.assertEqual(
                {path.name for path in paths},
                {
                    "summary.json",
                    "spectrum_metrics.csv",
                    "peak_metrics.csv",
                    "validation_grid.csv",
                    "interface_manifest.json",
                    "reproducibility.json",
                    "ch08_failure_examples.png",
                },
            )
            summary = json.loads((Path(temporary) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary["test_summaries"]), 6)
            roles = {item["role"] for item in summary["failure_examples"]}
            self.assertIn("false_peak", roles)
            self.assertTrue(roles.intersection({"missed_weak_peak", "weak_peak_distortion"}))
            self.assertGreater((Path(temporary) / "ch08_failure_examples.png").stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
