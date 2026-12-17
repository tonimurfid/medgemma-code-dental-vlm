import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import panoramic_fixtures  # noqa: E402

from panoramic import cnn_baseline as cnn  # noqa: E402
from panoramic import metrics, prepare  # noqa: E402

HAS_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "torchvision"))


class CnnBaselineTest(unittest.TestCase):
    def test_auroc_matches_pair_counting_with_ties(self):
        rng = np.random.default_rng(0)
        y, s = rng.random(80) < 0.3, rng.integers(0, 8, 80) / 8
        a, b = s[y][:, None], s[~y][None]
        self.assertAlmostEqual(cnn.auroc(y, s), float(((a > b) + 0.5 * (a == b)).mean()))
        self.assertIsNone(cnn.auroc(np.ones(3, bool), [1, 2, 3]))

    def test_threshold_maximises_balanced_accuracy(self):
        y, s = [0, 0, 0, 1, 1], [0.01, 0.02, 0.1, 0.2, 0.3]
        self.assertAlmostEqual(cnn.best_threshold(y, s), 0.15)
        self.assertEqual(cnn.best_threshold([0, 0], [0.1, 0.9]), 0.5)

    def test_records_work_with_the_shared_metrics(self):
        rows = [{"image_id": str(i), "source_split": "test", "site": None, "labels": l}
                for i, l in enumerate([["caries"], ["missing_tooth"]])]
        p = np.array([[0.4, 0.1, 0, 0, 0, 0, 0], [0.1, 0.9, 0, 0, 0, 0, 0]])
        found = cnn.records(rows, p, [0.3] + [0.5] * 6)
        self.assertEqual([r["prediction"] for r in found], [["caries"], ["missing_tooth"]])
        self.assertEqual(found[0]["prediction_at_0.5"], [])
        self.assertEqual(metrics.report(found, "mopg7", draws=0)["exact_classes"]["per_class"]["caries"]["f1"], 1.0)

    @unittest.skipUnless(HAS_TORCH, "torch/torchvision not installed")
    def test_end_to_end_on_synthetic_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            prepare.main(["--from-extracted", str(panoramic_fixtures.build(tmp / "x")), "--out", str(tmp / "drive"),
                          "--work", str(tmp / "work"), "--max-side", "64"])
            cnn.main(["--random-weights", "--size", "64", "--epochs", "1", "--batch", "4", "--bootstrap", "0",
                      "--data-dir", str(tmp / "drive"), "--local-data", str(tmp / "local"),
                      "--out-dir", str(tmp / "out")])
            self.assertEqual(set(json.loads((tmp / "out" / "cnn_resnet50_s42.json").read_text())["results"]), set(cnn.SETS))


if __name__ == "__main__":
    unittest.main()
