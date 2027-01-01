"""Regression tests on released case-series forecasts and event-count edge cases."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from common import bloom_metrics


class BloomMetricsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = (
            Path(__file__).resolve().parents[1]
            / "results/input_design_20261114/explain/case_series.csv"
        )
        cls.case = pd.read_csv(path, parse_dates=["target_date"])

    def test_peak_date_alignment_on_released_station(self):
        data = self.case[self.case.station == "S04007"]
        self.assertEqual(len(data), 731)
        paired = data.dropna(subset=["y_true_raw", "forecast"])
        self.assertEqual(len(paired), 708)
        obs_date = paired.loc[paired.y_true_raw.idxmax(), "target_date"]
        pred_date = paired.loc[paired.forecast.idxmax(), "target_date"]
        expected = (pred_date - obs_date).days
        self.assertEqual(expected, 7)
        actual = bloom_metrics(
            data.y_true_raw, data.forecast, data.target_date.to_numpy()
        )["peak"]
        self.assertEqual(actual["obs_peak"], paired.y_true_raw.max())
        self.assertEqual(actual["pred_peak"], paired.forecast.max())
        self.assertEqual(actual["peak_timing_error_days"], expected)

    def test_complete_pairs_keep_peak_date_alignment(self):
        data = self.case[self.case.station == "S04007"].dropna(
            subset=["y_true_raw", "forecast"]
        )
        actual = bloom_metrics(
            data.y_true_raw, data.forecast, data.target_date.to_numpy()
        )["peak"]
        self.assertEqual(actual["peak_timing_error_days"], 7)
        self.assertTrue(np.isnan(bloom_metrics(data.y_true_raw, data.forecast)["peak"]["peak_timing_error_days"]))

    def test_released_station_missing_all_positive_forecasts_has_zero_f1(self):
        data = self.case[self.case.station == "S03009"]
        paired = data.dropna(subset=["y_true_raw", "forecast"])
        t = paired.y_true_raw >= 15
        p = paired.forecast >= 15
        tp = int((t & p).sum())
        denom = int(t.sum() + p.sum())
        self.assertEqual((tp, denom), (0, 1))
        got = bloom_metrics(data.y_true_raw, data.forecast)["thr15"]
        self.assertEqual((got["tp"], got["fp"], got["fn"]), (0, 0, 1))
        self.assertEqual(got["f1"], 2 * tp / denom)

    def test_false_alarms_only_and_disjoint_events_have_zero_f1(self):
        for y, p in [([1, 2], [18, 2]), ([18, 2], [2, 18])]:
            with self.subTest(y=y, p=p):
                got = bloom_metrics(y, p)["thr15"]
                self.assertEqual(got["f1"], 0.0)

    def test_no_positive_events_retains_undefined_f1(self):
        got = bloom_metrics([1, 2], [3, 4])["thr15"]
        self.assertTrue(np.isnan(got["f1"]))

    def test_ordinary_nonzero_f1_matches_direct_counts(self):
        data = self.case[self.case.station == "S04007"].dropna(
            subset=["y_true_raw", "forecast"]
        )
        for threshold in (15, 25):
            t, p = data.y_true_raw >= threshold, data.forecast >= threshold
            expected = 2 * int((t & p).sum()) / int(t.sum() + p.sum())
            got = bloom_metrics(data.y_true_raw, data.forecast)[f"thr{threshold}"]
            self.assertAlmostEqual(got["f1"], expected)


if __name__ == "__main__":
    unittest.main()
