"""Readers that turn an extracted dataset folder into per-image source-label records.

Every reader returns dicts with: source_id, source_split, path, counts (source class
name -> number of boxes), site. Layouts follow each dataset's README; anything that does
not match raises instead of guessing.
"""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val",
                 "validation": "val", "test": "test", "testing": "test"}


def split_from_name(name):
    tokens = re.split(r"[^a-z]+", name.casefold())
    found = {SPLIT_ALIASES[t] for t in tokens if t in SPLIT_ALIASES}
    if len(found) != 1:
        raise ValueError(f"Cannot infer split from {name!r}")
    return found.pop()


def load_yaml_names(path):
    """Class names from a YOLO data.yaml (list or {id: name} form)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml
        names = yaml.safe_load(text)["names"]
    except ImportError:
        match = re.search(r"^names:\s*\[(.*?)\]", text, re.M | re.S)
        if not match:
            raise
        names = [x.strip().strip("'\"") for x in match.group(1).split(",") if x.strip()]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    return [str(n) for n in names]


def index_images(root):
    by_name = defaultdict(list)
    for path in Path(root).rglob("*"):
        if path.suffix.casefold() in IMAGE_SUFFIXES and path.is_file() and "__MACOSX" not in path.parts:
            by_name[path.name].append(path)
    return by_name


def resolve(by_name, file_name, prefer=None):
    candidates = by_name.get(Path(file_name).name, [])
    if prefer:
        preferred = [p for p in candidates if prefer in [x.casefold() for x in p.parts]]
        candidates = preferred or candidates
    if len(candidates) != 1:
        raise ValueError(f"{file_name}: expected one image file, found {len(candidates)}")
    return candidates[0]


def read_coco(json_path, by_name, split, category_key="category_id", categories_key="categories",
              prefer=None):
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in data[categories_key]}
    counts = defaultdict(Counter)
    for ann in data["annotations"]:
        counts[ann["image_id"]][names[ann[category_key]]] += 1
    records = []
    for image in data["images"]:
        path = resolve(by_name, image["file_name"], prefer)
        records.append({"source_id": Path(image["file_name"]).stem, "source_split": split,
                        "path": path, "counts": dict(counts.get(image["id"], {}))})
    return records, sorted(set(names.values()))


def read_yolo_dir(images_dir, labels_dir, names, split):
    records = []
    for image in sorted(p for p in Path(images_dir).iterdir() if p.suffix.casefold() in IMAGE_SUFFIXES):
        label_file = Path(labels_dir) / (image.stem + ".txt")
        counts = Counter()
        if label_file.exists():
            for line in label_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    index = int(line.split()[0])
                    if not 0 <= index < len(names):
                        raise ValueError(f"{label_file}: class index {index} outside data.yaml names")
                    counts[names[index]] += 1
        records.append({"source_id": image.stem, "source_split": split, "path": image,
                        "counts": dict(counts)})
    return records


def pseudonym(text):
    return "opg_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def single_root(extracted, marker):
    hits = sorted({p.parent for p in Path(extracted).rglob(marker) if "__MACOSX" not in p.parts})
    if len(hits) != 1:
        raise ValueError(f"Expected one folder containing {marker}, found {[str(h) for h in hits]}")
    return hits[0]


def site_table(root, stems):
    """Optional per-image site from any metadata CSV with an id column and a site-like column."""
    stems = set(stems)
    for csv_path in sorted(Path(root).rglob("*.csv")):
        with open(csv_path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            site_col = next((f for f in fields if f.casefold() in {"hospital", "site", "center", "centre"}), None)
            if not site_col:
                continue
            rows = list(reader)
        for id_col in fields:
            values = {Path(str(r[id_col])).stem: r[site_col] for r in rows}
            if len(stems & values.keys()) >= 0.9 * len(stems):
                return values, f"{csv_path.name}:{site_col}"
    return {}, None


def read_panoradent(extracted):
    root = single_root(extracted, "data.yaml")
    by_name = index_images(root / "images" if (root / "images").is_dir() else root)
    coco_files = sorted((root / "coco").glob("*.json")) if (root / "coco").is_dir() else []
    records, vocabulary = [], set()
    if coco_files:
        for path in coco_files:
            part, names = read_coco(path, by_name, split_from_name(path.stem))
            records += part
            vocabulary |= set(names)
        source = "coco"
    else:
        raise ValueError("PanoraDent: coco/ folder not found; inspect the archive layout")
    sites, site_source = site_table(root, [r["source_id"] for r in records])
    for r in records:
        r["site"] = sites.get(r["source_id"])
    near_duplicates = [str(p.relative_to(root)) for p in root.rglob("*.csv") if "dup" in p.name.casefold()]
    return records, sorted(vocabulary), {"annotation_source": source, "site_source": site_source,
                                         "near_duplicate_lists": near_duplicates,
                                         "patient_ids": "not retained; image-level splits (README)"}


def mopg_site(stem):
    lowered = stem.casefold()
    if lowered.startswith("ibn"):
        return "ibn_sina_dhaka"
    if lowered.startswith("nir"):
        return "niramoy_tangail"
    if lowered.startswith("h"):
        return "health_city_gaibandha"
    if lowered.isdigit():
        return "sonia_tangail"
    return None


def read_mopg7(extracted):
    root = single_root(extracted, "instances_train.json").parent
    by_name = index_images(root / "images")
    records, vocabulary = [], set()
    for path in sorted((root / "annotations").glob("instances_*.json")):
        split = split_from_name(path.stem)
        part, names = read_coco(path, by_name, split, prefer=path.stem.split("_")[-1].casefold())
        records += part
        vocabulary |= set(names)
    for r in records:
        r["site"] = mopg_site(r["source_id"])
    return records, sorted(vocabulary), {"annotation_source": "coco",
                                         "site_source": "file name prefix (README)",
                                         "patient_ids": "one radiograph per patient (README)"}


def read_dentalopg(extracted):
    root = single_root(extracted, "data.yaml")
    names = load_yaml_names(root / "data.yaml")
    records = []
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.casefold() in SPLIT_ALIASES):
        records += read_yolo_dir(split_dir / "images", split_dir / "labels", names,
                                 SPLIT_ALIASES[split_dir.name.casefold()])
    for r in records:
        r["site"] = None
        # The export's file names embed patient names and ages. Keep only a salted-free digest so
        # manifests, overlap reports and any shared artifact stay free of direct identifiers.
        original = re.sub(r"\.rf\.[0-9a-f]+$", "", r["source_id"])
        r["original_stem"] = pseudonym(original)
        r["source_id"] = pseudonym(r["source_id"])
    return records, names, {"annotation_source": "yolo (Roboflow export, 640x640 stretch-resized)",
                            "site_source": None, "patient_ids": "not provided",
                            "identifiers": "file names hashed (they contain patient names and ages)"}


def read_dentex(extracted):
    candidates = [p for p in Path(extracted).rglob("*.json")
                  if "disease" in p.name.casefold() and "__MACOSX" not in p.parts]
    if len(candidates) != 1:
        raise ValueError(f"DENTEX: expected one *disease*.json, found {[str(c) for c in candidates]}")
    json_path = candidates[0]
    data = json.loads(json_path.read_text(encoding="utf-8"))
    disease_key = None
    for key in ("categories_3", "categories"):
        names = {norm_simple(c["name"]) for c in data.get(key, [])}
        if {"caries", "impacted"} <= names:
            disease_key = key
            break
    if disease_key is None:
        raise ValueError(f"DENTEX: no category list with diagnosis names; keys={sorted(data)}")
    category_key = "category_id_3" if disease_key == "categories_3" else "category_id"
    by_name = index_images(json_path.parent)
    records, vocabulary = read_coco(json_path, by_name, "train", category_key, disease_key)
    for r in records:
        r["site"] = None
    return records, vocabulary, {"annotation_source": f"{json_path.name}:{disease_key}",
                                 "site_source": None, "patient_ids": "not provided"}


def norm_simple(name):
    return " ".join(str(name).casefold().replace("_", " ").split())


READERS = {"panoradent": read_panoradent, "mopg7": read_mopg7, "dentalopg": read_dentalopg,
           "dentex": read_dentex}
