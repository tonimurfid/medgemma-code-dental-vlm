import importlib.util
import unittest
from pathlib import Path

import numpy as np

from panoramic import metrics

spec = importlib.util.spec_from_file_location("analyze", Path(__file__).parents[1] / "scripts" / "analyze_panoramic.py")
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


class AnalyzeTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.y, self.p = rng.random((60, 3)) < 0.4, rng.random((60, 3)) < 0.5

    def test_observed_and_resampled_f1_match_the_evaluator(self):
        w = analyze.resample_counts(60, 20, 1)
        m = analyze.measure(self.y, self.p, w)
        for row in (0, 7):
            index = np.repeat(np.arange(60), w[row].astype(int))
            s = metrics.scores(self.y[index], self.p[index], np.ones(60, bool))
            self.assertAlmostEqual(m["macro_f1"][row], s["macro_f1"])
            self.assertAlmostEqual(m["micro_f1"][row], s["micro_f1"])

    def test_always_present_baseline(self):
        m = analyze.measure(self.y, np.ones_like(self.y), np.ones((1, 60)))
        b = analyze.trivial(self.y, [0.1, 0.2, 0.3])["always_present"]
        for key in analyze.METRICS:
            self.assertAlmostEqual(m[key][0], b[key])

    def test_identical_arms_have_zero_paired_difference(self):
        m = analyze.measure(self.y, self.p, analyze.resample_counts(60, 50, 1))
        self.assertEqual(analyze.difference(m, m, ["a", "b", "c"])["macro_f1"]["ci95"], [0.0, 0.0])

    def test_transfer_subtracts_the_in_domain_estimate(self):
        rng = np.random.default_rng(2)
        rows = {s: rng.normal(mean, 0.01, 400) for s, mean in zip(analyze.SETS, (0.7, 0.6, 0.7))}
        change = analyze.transfer(rows, 1)["external_minus_in_domain"]
        home, first, second = analyze.SETS
        self.assertAlmostEqual(change[first]["estimate"], rows[first][0] - rows[home][0])
        self.assertLess(change[first]["ci95"][1], 0)
        self.assertLess(change[second]["ci95"][0], 0)
        self.assertGreater(change[second]["ci95"][1], 0)


if __name__ == "__main__":
    unittest.main()
