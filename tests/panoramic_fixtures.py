"""Synthetic folders that mimic each dataset's documented layout (no real images)."""

import json
import random
from pathlib import Path

from PIL import Image

PANORADENT = ["Attrition", "Cyst", "Dental Caries", "Endodontically Treated Tooth", "Impacted Third Molar",
              "Missing Tooth", "Periapical Abnormality", "Periapical Lesion", "Periodontal Pocket",
              "Retained Root", "Tooth Fracture"]
MOPG = ["Missing Teeth", "Dental Crown", "Root Canal", "Caries", "Broken Down Teeth", "Wisdom Teeth",
        "No Target Findings"]
DENTALOPG = ["BDR", "Bridge", "Cap", "Caries", "Distoangular Impaction", "Filling", "Horizontal Impaction",
             "Missing Teeth", "Mixed Dentition", "Normal Teeth", "Periodontitis", "Root Canal Treatment",
             "Unerupted Wisdom Teeth", "Apical Abscess"]
DENTEX = ["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]


def image(path, seed, size=(96, 48)):
    rng = random.Random(seed)
    img = Image.new("L", size)
    img.putdata([rng.randrange(256) for _ in range(size[0] * size[1])])
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def coco(path, files, names, labels, cat_key="category_id", cats_key="categories", extra=None):
    data = {"images": [{"id": i + 1, "file_name": f, "width": 96, "height": 48} for i, f in enumerate(files)],
            cats_key: [{"id": i, "name": n} for i, n in enumerate(names)], "annotations": []}
    for i, picks in enumerate(labels):
        for c in picks:
            data["annotations"].append({"id": len(data["annotations"]) + 1, "image_id": i + 1, cat_key: c,
                                        "bbox": [1, 1, 5, 5]})
    data.update(extra or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def build(root: Path, per_split=4):
    seed = 0
    # PanoraDent
    base = root / "panoradent" / "PanoraDent"
    (base / "data.yaml").parent.mkdir(parents=True, exist_ok=True)
    (base / "data.yaml").write_text("names: " + json.dumps(PANORADENT) + "\n")
    meta = ["image_id,hospital,split"]
    for split in ("train", "valid", "test"):
        files, labels = [], []
        for k in range(per_split * (3 if split == "train" else 1)):
            name = f"pd_{split}_{k}.jpg"
            seed += 1
            image(base / "images" / name, seed)
            files.append(name)
            labels.append([] if k == 0 else [(2, 3, 4, 7, 9, 10)[k % 6]] + ([5, 0] if k % 2 else []))
            meta.append(f"{Path(name).stem},{'A' if k % 2 else 'B'},{split}")
        coco(base / "coco" / f"{split}.json", files, PANORADENT, labels)
    (base / "metadata").mkdir()
    (base / "metadata" / "image_metadata.csv").write_text("\n".join(meta) + "\n")
    (base / "splits").mkdir()
    (base / "splits" / "near_duplicate_pairs.csv").write_text("a,b\n")
    # MOPG-7
    base = root / "mopg7" / "MOPG-7"
    for split in ("train", "val", "test"):
        files, labels = [], []
        for k, stem in enumerate(["00012", "ibn3", "nir4", "h5"][:per_split]):
            name = f"{stem}{split}.jpg"
            seed += 1
            image(base / "images" / split / name, seed)
            files.append(name)
            labels.append([6] if k == 0 else [k % 6, 3])
        coco(base / "annotations" / f"instances_{split}.json", files, MOPG, labels)
    # DentalOPG (Roboflow YOLOv8)
    base = root / "dentalopg" / "export"
    base.mkdir(parents=True)
    (base / "data.yaml").write_text("train: ../train/images\nnc: 14\nnames: " + repr(DENTALOPG) + "\n")
    for split in ("train", "valid", "test"):
        for k in range(per_split):
            stem = f"img{k}_jpg.rf.{k:032x}"
            seed += 1
            image(base / split / "images" / f"{stem}.jpg", seed, (64, 64))
            (base / split / "labels").mkdir(parents=True, exist_ok=True)
            lines = [f"{c} 0.5 0.5 0.1 0.1" for c in ([9] if k == 0 else [k, 3, 13])]
            (base / split / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    # DENTEX
    base = root / "dentex" / "training_data" / "quadrant_enumeration_disease"
    files, labels = [], []
    for k in range(per_split):
        name = f"train_{k}.png"
        seed += 1
        image(base / "xrays" / name, seed)
        files.append(name)
        labels.append([k % 4])
    coco(base / "train_quadrant_enumeration_disease.json", files, DENTEX, labels, "category_id_3",
         "categories_3", extra={"categories_1": [{"id": 0, "name": "1"}], "categories_2": [{"id": 0, "name": "1"}]})
    return root
