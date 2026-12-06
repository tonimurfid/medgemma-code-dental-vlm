"""Dataset preparation, label mapping, prompt parsing and metrics for the panoramic pipeline."""

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import panoramic_fixtures
from panoramic import data, labels, metrics, prepare, prompting


class LabelMappingTest(unittest.TestCase):
    def test_every_documented_vocabulary_is_reviewed(self):
        for name, vocab in [("panoradent", panoramic_fixtures.PANORADENT), ("mopg7", panoramic_fixtures.MOPG),
                            ("dentalopg", panoramic_fixtures.DENTALOPG), ("dentex", panoramic_fixtures.DENTEX)]:
            report = labels.check_vocabulary(name, vocab)
            self.assertEqual(report["unknown"], [])
            self.assertEqual(report["expected_but_absent"], [], name)

    def test_unknown_class_fails_closed(self):
        with self.assertRaises(labels.UnmappedClassError):
            labels.unify("mopg7", ["Caries", "Implant"])
        with self.assertRaises(labels.UnmappedClassError):
            labels.check_vocabulary("dentex", ["Caries", "Filling"])

    def test_name_normalisation_and_order(self):
        self.assertEqual(labels.unify("panoradent", ["missing_tooth", "DENTAL CARIES", "Cyst"]),
                         ["caries", "missing_tooth"])

    def test_misspelled_dentalopg_names_map_like_their_correct_spelling(self):
        self.assertEqual(labels.unify("dentalopg", ["Rootcanel", "apical abscss", "Periodontities"]),
                         ["root_canal_treated", "periapical_lesion"])
        correct = panoramic_fixtures.DENTALOPG[:]
        correct[correct.index("Rootcanel")] = "Root Canal Treatment"
        correct[correct.index("apical abscss")] = "Apical Abscess"
        correct[correct.index("Periodontities")] = "Periodontitis"
        self.assertEqual(labels.check_vocabulary("dentalopg", correct)["expected_but_absent"], [])

    def test_negative_with_findings_is_rejected(self):
        with self.assertRaises(ValueError):
            labels.unify("mopg7", ["No Target Findings", "Caries"])

    def test_scored_classes(self):
        self.assertEqual(labels.scored_classes("dentex"), ["caries", "periapical_lesion"])
        self.assertEqual(labels.scored_classes("dentex", include_approximate=True),
                         ["caries", "impacted_tooth", "periapical_lesion"])
        self.assertEqual(labels.scored_classes("panoradent"), list(labels.CLASSES))
        self.assertNotIn("impacted_tooth", labels.scored_classes("mopg7", include_approximate=True))


class PromptTest(unittest.TestCase):
    def test_round_trip(self):
        for target in ([], ["caries"], ["missing_tooth", "tooth_fracture"], list(labels.CLASSES)):
            self.assertEqual(prompting.parse(prompting.answer(target)), target)

    def test_strict_rejects_prose_and_duplicates(self):
        self.assertIsNone(prompting.parse("I see caries in tooth 36."))
        self.assertIsNone(prompting.parse("Dental caries; Dental caries"))
        self.assertEqual(prompting.parse(" dental caries; MISSING TOOTH. "), ["caries", "missing_tooth"])

    def test_lenient_respects_negation(self):
        text = "There is caries on the lower molar. No periapical lesion is seen. Root canal treated tooth 46."
        self.assertEqual(prompting.parse_lenient(text), ["caries", "root_canal_treated"])
        self.assertEqual(prompting.parse_lenient("Normal radiograph."), [])


class MetricsTest(unittest.TestCase):
    def test_only_scored_classes_count_and_invalid_is_error(self):
        records = [
            {"true": ["caries"], "prediction": ["caries", "missing_tooth"]},  # missing_tooth unscored on DENTEX
            {"true": ["periapical_lesion"], "prediction": None},
            {"true": [], "prediction": []},
        ]
        result = metrics.report(records, "dentex", draws=0)["exact_classes"]
        self.assertEqual(result["classes"], ["caries", "periapical_lesion"])
        self.assertAlmostEqual(result["per_class"]["caries"]["f1"], 1.0)
        self.assertAlmostEqual(result["per_class"]["periapical_lesion"]["recall"], 0.0)
        self.assertAlmostEqual(result["invalid_rate"], 1 / 3)
        self.assertAlmostEqual(result["exact_match_over_scored_classes"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], 0.5)


class PrepareTest(unittest.TestCase):
    def test_prepare_all_layouts_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            extracted = panoramic_fixtures.build(tmp / "extracted")
            out = tmp / "drive"
            prepare.main(["--from-extracted", str(extracted), "--out", str(out), "--work", str(tmp / "work"),
                          "--max-side", "64"])
            for name in ("panoradent", "mopg7", "dentalopg", "dentex"):
                self.assertTrue((out / f"{name}.zip").exists())
                summary = json.loads((out / f"{name}.summary.json").read_text())
                self.assertEqual(summary["vocabulary_check"]["unknown"], [])
            pano = json.loads((out / "panoradent.summary.json").read_text())
            self.assertEqual(pano["images_by_split"], {"test": 4, "train": 12, "val": 4})
            self.assertEqual(pano["empty_label_images"], 3)
            self.assertEqual(set(pano["sites"]), {"A", "B"})
            mopg = json.loads((out / "mopg7.summary.json").read_text())
            self.assertEqual(mopg["negative_label_images"], 3)
            self.assertIn("ibn_sina_dhaka", mopg["sites"])
            self.assertTrue((out / "overlap_report.json").exists())

            folder = data.materialize(out, "dentalopg", tmp / "local")
            rows = data.load_rows(folder)
            self.assertEqual(len(rows), 12)
            # classes 1 (Bridge, ignored), 3 (Caries), 13 (misspelled Apical Abscess)
            first = next(r for r in rows if r["labels"] == ["caries", "periapical_lesion"])
            self.assertTrue(all(r["source_id"].startswith("opg_") and "img" not in r["source_id"] for r in rows))
            self.assertNotIn("img", json.dumps(rows[0]).replace("image", ""))
            self.assertLessEqual(max(first["stored_size"]), 64)
            with zipfile.ZipFile(out / "dentalopg.zip") as handle:
                self.assertIn("dentalopg/ATTRIBUTION.txt", handle.namelist())
            images = data.load_images(first["image_path"], "split_lr")
            self.assertEqual(len(images), 2)
            square = data.load_images(first["image_path"], "pad_square")[0]
            self.assertEqual(square.width, square.height)
            controls = data.shuffled_controls(rows)
            self.assertTrue(all(c["image_path"] != r["image_path"] for c, r in zip(controls, rows)))
            # Rebuilding without --overwrite must not touch existing outputs.
            again = prepare.main(["--from-extracted", str(extracted), "--out", str(out), "--work", str(tmp / "w2"),
                                  "--datasets", "dentex"])
            self.assertEqual(again["dentex"], "skipped_existing")

    def test_unmapped_class_skips_only_that_dataset_and_uploads_each_finished_one(self):
        import os
        import stat
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            extracted = panoramic_fixtures.build(tmp / "extracted")
            # Rename one MOPG class in the COCO files so it is an unreviewed name.
            for path in (extracted / "mopg7").rglob("instances_*.json"):
                path.write_text(path.read_text().replace("Dental Crown", "Dental Implant"))
            fake = tmp / "bin"
            fake.mkdir()
            remote = tmp / "remote"
            (fake / "rclone").write_text(
                f"#!/bin/bash\nif [ \"$1\" = copyto ]; then mkdir -p \"$(dirname {remote}/${{3#gdrive:}})\"; "
                f"cp \"$2\" \"{remote}/${{3#gdrive:}}\"; fi\n")
            (fake / "rclone").chmod(stat.S_IRWXU)
            old = os.environ["PATH"]
            os.environ["PATH"] = f"{fake}:{old}"
            try:
                with self.assertRaises(SystemExit):
                    prepare.main(["--from-extracted", str(extracted), "--out", str(tmp / "out"),
                                  "--work", str(tmp / "work"), "--rclone-dest", "gdrive:dest/pano"])
            finally:
                os.environ["PATH"] = old
            uploaded = sorted(p.name for p in (remote / "dest" / "pano").iterdir())
            self.assertIn("dentalopg.zip", uploaded)
            self.assertIn("panoradent.summary.json", uploaded)
            self.assertNotIn("mopg7.zip", uploaded)

    def test_overlap_confirmation_separates_copies_from_lookalikes(self):
        import io
        import random

        from PIL import Image, ImageDraw

        def radiograph(seed, shift=0):
            rng = random.Random(seed)
            image = Image.new("L", (256, 128), 20)
            draw = ImageDraw.Draw(image)
            for _ in range(12):
                x, y = rng.randrange(0, 220), rng.randrange(0, 100)
                draw.ellipse([x + shift, y, x + 30 + shift, y + 24], fill=rng.randrange(80, 250))
            return image

        def save(image, size=None):
            buffer = io.BytesIO()
            (image.resize(size) if size else image).save(buffer, "JPEG", quality=90)
            return buffer.getvalue()

        original = save(radiograph(1))
        stretched_copy = save(radiograph(1), (64, 64))  # same picture, different aspect/resolution
        other = save(radiograph(2))
        vectors = [prepare.thumbnail_vector(x) for x in (original, stretched_copy, other)]
        self.assertGreater(prepare.pearson(vectors[0], vectors[1]), prepare.CONFIRM_R)
        self.assertLess(prepare.pearson(vectors[0], vectors[2]), prepare.CONFIRM_R)

    def test_sampling_weights_favour_rare_classes(self):
        rows = [{"labels": ["missing_tooth"]}] * 9 + [{"labels": ["tooth_fracture"]}] + [{"labels": []}]
        weights, report = data.sampling_weights(rows, "sqrt_inverse")
        self.assertGreater(weights[9], weights[0])
        self.assertGreater(report["expected_positive_fraction"]["tooth_fracture"], 1 / 11)


if __name__ == "__main__":
    unittest.main()
