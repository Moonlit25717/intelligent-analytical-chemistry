"""共享基准的训练/测试边界回归检查。"""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from evaluate import make_synthetic_dataset
from run_diffusion_benchmark import run_shared_benchmark


class SharedBenchmarkTests(unittest.TestCase):
    def test_test_reference_does_not_change_predictions(self) -> None:
        dataset = make_synthetic_dataset()
        report, predictions = run_shared_benchmark(dataset=dataset)

        altered_clean = dataset.clean.copy()
        altered_clean[dataset.indices("test")] += 0.5
        altered_dataset = replace(dataset, clean=altered_clean)
        altered_report, altered_predictions = run_shared_benchmark(
            dataset=altered_dataset
        )

        self.assertEqual(
            report["rank_selected_on_validation"],
            altered_report["rank_selected_on_validation"],
        )
        for condition in predictions:
            self.assertEqual(predictions[condition].shape, (48, 1101))
            self.assertTrue(np.all(np.isfinite(predictions[condition])))
            np.testing.assert_array_equal(
                predictions[condition], altered_predictions[condition]
            )


if __name__ == "__main__":
    unittest.main()
