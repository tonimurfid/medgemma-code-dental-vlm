#!/usr/bin/env python3
"""Privacy-conscious structural audit of the released COde classification files."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_PATTERN = re.compile(r"[^\s,;|\[\]{}()'\"]+\.jpe?g", re.IGNORECASE)


def basename(value):
    return str(value).replace("\\", "/").rsplit("/", 1)[-1].casefold()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/extracted"))
    args = parser.parse_args()
    root = args.root

    with (root / "complete_dataset.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    by_image = defaultdict(set)
    for row in rows:
        key = (row["checkup_id"], row["patient_id"], row["split"])
        for field in ("photographs", "radiographs"):
            for path in IMAGE_PATTERN.findall(row[field] or ""):
                by_image[basename(path)].add(key)

    test_patients = {row["patient_id"] for row in rows if row["split"] == "test" and row["patient_id"]}
    affected = {row["patient_id"] for row in rows if row["split"] == "train" and row["patient_id"] in test_patients}
    print("CSV visits:", len(rows), "split:", dict(Counter(row["split"] for row in rows)))
    print("Patients shared by official train/test:", len(affected))
    print("Official train visits to quarantine:", sum(row["split"] == "train" and row["patient_id"] in test_patients for row in rows))
    print("Distinct image basenames in CSV:", len(by_image))

    for filename in ("train-cls.json", "test_cls.json"):
        data = json.loads((root / filename).read_text(encoding="utf-8"))
        status = Counter()
        images_per_example = Counter()
        mapped_patients = set()
        for example in data:
            paths = example.get("images") or []
            images_per_example[len(paths)] += 1
            if not paths:
                status["zero_images"] += 1
                continue
            matches = [by_image.get(basename(path), set()) for path in paths]
            if not all(matches):
                status["unmatched_image"] += 1
                continue
            common = set.intersection(*matches)
            if len(common) != 1:
                status["ambiguous_or_disjoint"] += 1
                continue
            _, patient, split = next(iter(common))
            status[f"mapped_csv_{split}"] += 1
            if patient:
                mapped_patients.add(patient)
                if filename == "train-cls.json" and patient in test_patients:
                    status["quarantine_train_example"] += 1
        print(filename, "examples:", len(data))
        print("  match status:", dict(status))
        print("  distinct mapped patients:", len(mapped_patients))
        print("  images per example:", dict(sorted(images_per_example.items())))


if __name__ == "__main__":
    main()
