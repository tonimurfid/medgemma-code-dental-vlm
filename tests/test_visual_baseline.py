import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multi"))
from train_visual_baseline import fit_head, records_for_scores
from evaluate_multilabel import summarize
from visit_multilabel import CLASSES


class VisualHeadTest(unittest.TestCase):
    def test_independent_labels_generalize_on_synthetic_features(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(400, 6))
        y = (x > np.array([1, 0.7, 0, 0.8, 1.1, 0.2])).astype(int)
        model = fit_head(x[:300], y[:300])
        rows = [{"patient_id": str(i), "checkup_id": str(i),
                 "labels": [c for c, yes in zip(CLASSES, target) if yes]} for i, target in enumerate(y[300:])]
        metrics = summarize(records_for_scores(rows, model.predict_proba(x[300:])))
        self.assertGreater(metrics["macro_f1"], 0.8)
        self.assertEqual(metrics["invalid_count"], 0)
        self.assertTrue(any(k > 1 for k in metrics["predicted_cardinality_valid_only"]))

    def test_missing_training_class_fails(self):
        with self.assertRaises(ValueError):
            fit_head(np.ones((4, 6)), np.zeros((4, 6)))


if __name__ == "__main__":
    unittest.main()
