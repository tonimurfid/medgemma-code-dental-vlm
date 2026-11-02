import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multi"))
from image_controls import shuffle_visit_images


class ImageControlTest(unittest.TestCase):
    def test_patient_separation_counts_and_reproducibility(self):
        rows = [{"checkup_id": str(i), "patient_id": str(i // 2),
                 "images": [f"{i}_{v}.jpg" for v in range(1 + i % 2)], "labels": [str(i)]}
                for i in range(12)]
        changed = shuffle_visit_images(rows, 42)
        self.assertEqual(changed, shuffle_visit_images(rows, 42))
        self.assertEqual(Counter(tuple(r["images"]) for r in rows), Counter(tuple(r["images"]) for r in changed))
        by_images = {tuple(r["images"]): r for r in rows}
        for a, b in zip(rows, changed):
            self.assertEqual(a["labels"], b["labels"])
            self.assertEqual(a["checkup_id"], b["checkup_id"])
            self.assertEqual(len(a["images"]), len(b["images"]))
            self.assertNotEqual(a["patient_id"], by_images[tuple(b["images"])]["patient_id"])

    def test_impossible_group_fails(self):
        with self.assertRaises(ValueError):
            shuffle_visit_images([{"patient_id": "one", "images": ["x"]}])


if __name__ == "__main__":
    unittest.main()
