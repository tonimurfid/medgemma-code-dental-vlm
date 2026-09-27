import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from codevlm.data import assign_splits, read_records


class DataChecks(unittest.TestCase):
    def test_patient_disjoint_and_deterministic(self):
        rows = [{"patient_id": f"p{i//2}", "split": ""} for i in range(40)]
        first = assign_splits([r.copy() for r in rows], 3)
        second = assign_splits([r.copy() for r in rows], 3)
        self.assertEqual(first, second)
        for patient in {r["patient_id"] for r in first}:
            self.assertEqual(len({r["split"] for r in first if r["patient_id"] == patient}), 1)

    def test_explicit_patient_leak_rejected(self):
        with self.assertRaisesRegex(ValueError, "leakage"):
            assign_splits([{"patient_id": "p1", "split": "train"},
                           {"patient_id": "p1", "split": "test"}])

    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image_dir = root / "images"
            image_dir.mkdir()
            (root / "outside.png").write_bytes(b"image")
            with (root / "records.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["patient_id", "image", "label"])
                writer.writerow(["p1", "../outside.png", "Caries"])
            with self.assertRaisesRegex(ValueError, "outside image root"):
                read_records(root / "records.csv", image_dir)


if __name__ == "__main__":
    unittest.main()
