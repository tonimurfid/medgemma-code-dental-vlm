import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from codevlm.data import assign_splits, audit_manifests, read_records, require_image_verified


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
                writer.writerow(["patient_id", "record_id", "image", "label", "label_provenance", "annotation_reference", "class_rule", "candidate_images"])
                writer.writerow(["p1", "visit1", "../outside.png", "Caries", "image_expert_verified", "r1", "single_confirmed_anomaly", ""])
            with self.assertRaisesRegex(ValueError, "outside image root"):
                read_records(root / "records.csv", image_dir)

    def test_visit_label_cannot_train(self):
        with self.assertRaisesRegex(ValueError, "per-image label provenance"):
            require_image_verified([{"label_provenance": "visit_label_weak", "annotation_reference": "report-1"}])

    def test_weak_labels_require_one_first_image_per_visit(self):
        row = {"label_provenance": "visit_label_weak", "record_id": "v1", "image": "a.png",
               "candidate_images": ["b.png", "a.png"], "annotation_reference": "visit-note-1"}
        require_image_verified([row], allow_weak=True)
        with self.assertRaisesRegex(ValueError, "one image per checkup"):
            require_image_verified([row, row], allow_weak=True)
        with self.assertRaisesRegex(ValueError, "deterministic"):
            require_image_verified([{**row, "image": "b.png"}], allow_weak=True)

    def test_identical_bytes_and_record_leak_rejected(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (8, 8), "red").save(root / "a.png")
            (root / "b.png").write_bytes((root / "a.png").read_bytes())
            base = {"label": "Caries", "label_provenance": "image_expert_verified",
                    "annotation_reference": "r1", "class_rule": "single_confirmed_anomaly"}
            train = {**base, "patient_id": "p1", "record_id": "r1", "image": "a.png"}
            test = {**base, "patient_id": "p2", "record_id": "r2", "image": "b.png"}
            with self.assertRaisesRegex(ValueError, "Identical image bytes"):
                audit_manifests({"train": [train], "test": [test]}, root)
            test["record_id"] = "r1"
            with self.assertRaisesRegex(ValueError, "Record leakage"):
                audit_manifests({"train": [train], "test": [test]}, root)


if __name__ == "__main__":
    unittest.main()
