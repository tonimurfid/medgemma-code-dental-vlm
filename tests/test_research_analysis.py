import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multi"))
from bootstrap_comparison import CLASSES, paired_comparison, row_stats, scores
from sampling import visit_weights


class AnalysisTest(unittest.TestCase):
    def test_paired_identity_and_alignment(self):
        rows = [{"checkup_id": str(i), "patient_id": str(i // 2),
                 "true": [CLASSES[i % 6]], "prediction": [] if i % 2 else [CLASSES[i % 6]]}
                for i in range(12)]
        report = paired_comparison(rows, rows[::-1], draws=100, seed=3)
        for metric in report["metrics"].values():
            self.assertEqual(metric["paired_delta_percentile95"], [0.0, 0.0])
        self.assertEqual(report["patients"], 6)
        bad = [dict(r) for r in rows]
        bad[0]["true"] = []
        with self.assertRaises(ValueError):
            paired_comparison(rows, bad, draws=100)

    def test_stats_match_sklearn_and_keep_invalid_exact_wrong(self):
        rng = np.random.default_rng(4)
        y, p = rng.integers(0, 2, (2, 17, 6))
        rows = [{"true": [c for c, t in zip(CLASSES, a) if t],
                 "prediction": [c for c, t in zip(CLASSES, b) if t]}
                for a, b in zip(y, p)]
        result = scores(sum(row_stats(r) for r in rows))
        self.assertAlmostEqual(result[0], f1_score(y, p, average="macro", zero_division=0))
        self.assertAlmostEqual(result[1], f1_score(y, p, average="micro", zero_division=0))
        self.assertEqual(scores(row_stats({"true": [], "prediction": None}))[2], 0)

    def test_visit_weighting_is_not_patient_averaging(self):
        rows = [{"checkup_id": str(i), "patient_id": "a" if i < 2 else "b",
                 "true": [CLASSES[0]], "prediction": [CLASSES[0]] if i < 2 else []} for i in range(3)]
        result = paired_comparison(rows, rows, draws=100)
        self.assertAlmostEqual(result["metrics"]["exact_set_accuracy"]["reference"], 2 / 3)

    def test_train_only_sampling_formula(self):
        rows = [{"labels": ["common"]} for _ in range(8)] + [
            {"labels": ["rare"]}, {"labels": ["common", "rare"]}, {"labels": []}, {"labels": []}]
        natural, _ = visit_weights(rows)
        self.assertEqual(natural, [1.0] * len(rows))
        weights, report = visit_weights(rows, "sqrt_inverse")
        self.assertGreater(weights[8], weights[0])
        self.assertAlmostEqual(weights[9], (9 ** -0.5 + 2 ** -0.5) / 2)
        self.assertAlmostEqual(report["expected_empty_fraction"], sum(weights[-2:]) / sum(weights))
        self.assertEqual(report["visits_per_epoch"], len(rows))


if __name__ == "__main__":
    unittest.main()
