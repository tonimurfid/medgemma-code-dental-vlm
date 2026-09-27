"""Dataset contract and leakage-safe patient splitting (standard library only)."""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("Caries", "Gingivitis", "Malocclusion", "Pulpitis", "Tooth Loss", "Tooth Structure Loss")
SPLITS = ("train", "val", "test")
QUESTION = "Which single dental anomaly is present? Reply with exactly one of: " + ", ".join(LABELS) + "."


def read_records(csv_path: Path, image_root: Path):
    root = image_root.resolve(strict=True)
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"patient_id", "image", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV requires {sorted(required)}")
        rows = []
        seen_paths = {}
        record_labels = {}
        for line, row in enumerate(reader, start=2):
            patient = row["patient_id"].strip()
            image = row["image"].strip()
            label = row["label"].strip()
            if not patient or not image or label not in LABELS:
                raise ValueError(f"Invalid patient/image/label at line {line}")
            path = (root / image).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Image missing or outside image root at line {line}: {image}")
            key = str(path)
            if key in seen_paths:
                raise ValueError(f"Duplicate image at line {line}; previous line {seen_paths[key]}")
            seen_paths[key] = line
            record = (row.get("record_id") or f"row-{line}").strip()
            if record in record_labels and record_labels[record] != (patient, label):
                raise ValueError(f"Conflicting patient or label for record {record}")
            record_labels[record] = (patient, label)
            split = (row.get("split") or "").strip().lower()
            if split and split not in SPLITS:
                raise ValueError(f"Invalid split at line {line}: {split}")
            rows.append({"patient_id": patient, "record_id": record, "image": image,
                         "label": label, "source": (row.get("source") or "").strip(), "split": split})
    if not rows:
        raise ValueError("CSV contains no examples")
    return rows


def assign_splits(rows, seed=42):
    assigned = [bool(r["split"]) for r in rows]
    if any(assigned) and not all(assigned):
        raise ValueError("Specify split for every row or for none")
    if all(assigned):
        groups = defaultdict(set)
        for row in rows:
            groups[row["patient_id"]].add(row["split"])
        leaks = [patient for patient, splits in groups.items() if len(splits) != 1]
        if leaks:
            raise ValueError(f"Patient leakage across splits: {leaks[:5]}")
        return rows
    patients = sorted({r["patient_id"] for r in rows})
    if len(patients) < 3:
        raise ValueError("Need at least three patients for automatic train/val/test split")
    random.Random(seed).shuffle(patients)
    n = len(patients)
    n_test = max(1, round(n * .15))
    n_val = max(1, round(n * .15))
    if n_test + n_val >= n:
        raise ValueError("Not enough patients")
    group = {p: ("test" if i < n_test else "val" if i < n_test + n_val else "train")
             for i, p in enumerate(patients)}
    for row in rows:
        row["split"] = group[row["patient_id"]]
    return rows


def write_manifests(rows, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split]
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in subset:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[split] = {"examples": len(subset), "patients": len({r["patient_id"] for r in subset}),
                          "labels": dict(Counter(r["label"] for r in subset))}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_manifest(path: Path, image_root: Path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    root = image_root.resolve(strict=True)
    for row in rows:
        if row["label"] not in LABELS:
            raise ValueError("Unknown label in manifest")
        target = (root / row["image"]).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise ValueError(f"Image missing/outside root: {row['image']}")
    return rows
