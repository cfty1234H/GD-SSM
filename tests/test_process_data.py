from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESS_SCRIPT = ROOT / "data" / "process_data.py"
MODULE_SPEC = importlib.util.spec_from_file_location("gdssm_process_data", PROCESS_SCRIPT)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"Cannot load {PROCESS_SCRIPT}")
process_data = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = process_data
MODULE_SPEC.loader.exec_module(process_data)


class ProcessDataNormalizationTests(unittest.TestCase):
    def test_normalization_fraction_matches_training_split(self) -> None:
        expected = {
            "pems04": 0.60,
            "pems08": 0.60,
            "metr-la": 0.70,
            "pems-bay": 0.70,
        }
        actual = {
            name: dataset_spec.train_fraction
            for name, dataset_spec in process_data.DATASETS.items()
        }
        self.assertEqual(actual, expected)

    def test_build_processed_array_uses_requested_fraction(self) -> None:
        values = np.arange(20, dtype=np.float32).reshape(10, 2)
        timestamps = pd.date_range("2024-01-01", periods=10, freq="5min")

        processed, mean, std = process_data.build_processed_array(
            values,
            timestamps,
            normalization_fraction=0.70,
        )

        expected_reference = values[:7]
        self.assertEqual(float(mean), float(np.mean(expected_reference)))
        self.assertEqual(float(std), float(np.std(expected_reference)))
        np.testing.assert_allclose(
            processed[..., 0],
            (values - mean) / std,
            rtol=0.0,
            atol=0.0,
        )

    def test_invalid_normalization_fraction_is_rejected(self) -> None:
        values = np.ones((10, 2), dtype=np.float32)
        timestamps = pd.date_range("2024-01-01", periods=10, freq="5min")

        for invalid_fraction in (0.0, 1.0, -0.1, 1.1):
            with self.subTest(invalid_fraction=invalid_fraction):
                with self.assertRaises(ValueError):
                    process_data.build_processed_array(
                        values,
                        timestamps,
                        normalization_fraction=invalid_fraction,
                    )


if __name__ == "__main__":
    unittest.main()
