#!/usr/bin/env python3
"""Create patient-disjoint COde classification manifests from the official files.

The JSONL files contain patient IDs and clinical prompts. Keep them under data/.
This script prepares splits only; the existing single-image trainer cannot use them.
"""

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_PATTERN = re.compile(r"[^\s,;|\[\]{}()'\"]+\.jpe?g", re.IGNORECASE)


def basename(value):
    return str(value).replace("\\", "/").rsplit("/", 1)[-1].casefold()


def load_index(root):
    by_image = defaultdict(set)
    with (root / "complete_dataset.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        key = (row["checkup_id"], row["patient_id"], row["split"])
        if not key[0] or not key[1] or key[2] not in {"train", "test"}:
            raise ValueError("Missing checkup/patient ID or unexpected official split")
        for field in ("photographs", "radiographs"):
            for path in IMAGE_PATTERN.findall(row[field] or ""):
                by_image[basename(path)].add(key)
    return rows, by_image


def link_records(root, filename, by_image, expected_split, allow_empty=False):
    source = json.loads((root / filename).read_text(encoding="utf-8"))
    linked = []
    skipped = 0
    for example in source:
        paths = example.get("images") or []
        if not paths:
            if not allow_empty:
                raise ValueError(f"{filename} contains an example without images")
            skipped += 1
            continue
        matches = [by_image.get(basename(path), set()) for path in paths]
        common = set.intersection(*matches) if all(matches) else set()
        if len(common) != 1:
            raise ValueError(f"{filename}: cannot uniquely link example {len(linked) + skipped} to a checkup")
        checkup, patient, split = next(iter(common))
        if split != expected_split:
            raise ValueError(f"{filename}: image maps to the wrong CSV split")
        linked.append({**example, "checkup_id": checkup, "patient_id": patient})
    return linked, skipped


def check_disjoint(splits):
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        a = {x["patient_id"] for x in splits[first]}
        b = {x["patient_id"] for x in splits[second]}
        if a & b:
            raise ValueError(f"Patient overlap: {first}/{second}")
        paths_a = {str(p) for x in splits[first] for p in x["images"]}
        paths_b = {str(p) for x in splits[second] for p in x["images"]}
        if paths_a & paths_b:
            raise ValueError(f"Image-path overlap: {first}/{second}")


def target_counts(items):
    labels = Counter()
    multi = 0
    targets = set()
    for example in items:
        answers = [message.get("content") for message in example["messages"]
                   if message.get("role") == "assistant"]
        if len(answers) != 1 or not isinstance(answers[0], str):
            raise ValueError("Expected exactly one textual assistant target per example")
        targets.add(answers[0])
        parts = [part.strip() for part in answers[0].split(",") if part.strip()]
        if not parts:
            raise ValueError("Empty classification target")
        multi += len(parts) > 1
        labels.update(set(parts))
    return {"distinct_target_strings": len(targets), "multi_label_examples": multi,
            "labels": dict(sorted(labels.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/extracted"))
    parser.add_argument("--out", type=Path, default=Path("data/official_splits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")

    rows, by_image = load_index(args.root)
    training, skipped = link_records(args.root, "train-cls.json", by_image, "train", allow_empty=True)
    testing, _ = link_records(args.root, "test_cls.json", by_image, "test")
    test_patients = {row["patient_id"] for row in rows if row["split"] == "test"}
    quarantined = [x for x in training if x["patient_id"] in test_patients]
    eligible = [x for x in training if x["patient_id"] not in test_patients]
    patients = sorted({x["patient_id"] for x in eligible})
    if len(patients) < 2 or not testing:
        raise ValueError("Insufficient mapped patients to create train/val/test splits")
    random.Random(args.seed).shuffle(patients)
    n_val = min(len(patients) - 1, max(1, round(len(patients) * args.val_fraction)))
    val_patients = set(patients[:n_val])
    splits = {
        "train": [x for x in eligible if x["patient_id"] not in val_patients],
        "val": [x for x in eligible if x["patient_id"] in val_patients],
        "test": testing,
    }
    check_disjoint(splits)
    summary = {
        "seed": args.seed,
        "val_fraction_of_eligible_patients": args.val_fraction,
        "zero_image_train_skipped": skipped,
        "train_examples_quarantined_for_test_patient_overlap": len(quarantined),
        "splits": {name: {"examples": len(items),
                           "patients": len({x["patient_id"] for x in items}),
                           "checkups": len({x["checkup_id"] for x in items}),
                           "targets": target_counts(items)}
                   for name, items in splits.items()},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
