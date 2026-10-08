#!/usr/bin/env python3
"""Prepare all mapped COde classification visits for six-target multi-label learning.

Unknown diagnosis names remain in the audit count. Their absence/presence is not
asserted by the six-target outputs. All output files contain patient IDs: keep local.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visit_multilabel import CLASSES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_six_class import ALIASES, image_index, pick_evenly, resolve_paths, target


def load(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def canonical(example):
    parts = [part.strip() for part in target(example).split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("Empty or malformed diagnosis component")
    return tuple(name for name in CLASSES if any(ALIASES.get(part) == name for part in parts)), tuple(sorted(set(parts) - set(ALIASES)))


def prepare(manifest_dir, root, max_images):
    index = image_index(root)
    output, audit = {}, {}
    for split in ("train", "val", "test"):
        grouped = defaultdict(list)
        for example in load(manifest_dir / f"{split}.jsonl"):
            grouped[example["checkup_id"]].append(example)
        rows = []
        skipped = Counter()
        other = Counter()
        for checkup, examples in sorted(grouped.items()):
            patients = {item["patient_id"] for item in examples}
            if len(patients) != 1:
                raise ValueError("Conflicting patient within visit")
            targets = [canonical(item) for item in examples]
            # Augmented image subsets for the same visit must agree on all six targets.
            if len({labels for labels, _ in targets}) != 1:
                skipped["conflicting_target_sets"] += 1
                continue
            representative = max(examples, key=lambda item: len(item["images"]))
            paths = resolve_paths(representative["images"], root, index)
            if not paths:
                skipped["no_images"] += 1
                continue
            labels = list(targets[0][0])
            other.update(set.union(*(set(unknown) for _, unknown in targets)))
            rows.append({"checkup_id": checkup, "patient_id": representative["patient_id"],
                         "images": pick_evenly(paths, max_images), "available_images": len(paths),
                         "labels": labels, "label_provenance": "visit_notes_six_target_weak",
                         "has_other_diagnosis": any(unknown for _, unknown in targets)})
        if not rows:
            raise ValueError(f"No usable {split} visits")
        output[split] = rows
        audit[split] = {"input_examples": sum(map(len, grouped.values())), "input_visits": len(grouped),
                        "usable_visits": len(rows), "patients": len({r["patient_id"] for r in rows}),
                        "skipped": dict(skipped), "positives": {label: sum(label in r["labels"] for r in rows) for label in CLASSES},
                        "no_six_target": sum(not r["labels"] for r in rows),
                        "multi_target": sum(len(r["labels"]) > 1 for r in rows),
                        "visits_with_other_diagnoses": sum(r["has_other_diagnosis"] for r in rows),
                        "distinct_other_names": len(other),
                        "views_reduced": sum(r["available_images"] > max_images for r in rows)}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if {r["patient_id"] for r in output[a]} & {r["patient_id"] for r in output[b]}:
            raise ValueError("Patient overlap after preparation")
        if {p for r in output[a] for p in r["images"]} & {p for r in output[b] for p in r["images"]}:
            raise ValueError("Image overlap after preparation")
    return output, {"protocol": {"target": "six independent visit-derived positive conditions",
                                  "negative_assumption": "unmentioned canonical target treated as absent in visit annotations",
                                  "view_selection": "longest augmented subset, evenly spaced original order",
                                  "max_images": max_images,
                                  "test_reused_after_six_class_pilot": True}, "splits": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/official_splits"))
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/extracted"))
    parser.add_argument("--out", type=Path, default=Path("data/multilabel"))
    parser.add_argument("--max-images", type=int, default=2)
    args = parser.parse_args()
    if args.max_images < 1:
        parser.error("--max-images must be positive")
    rows, summary = prepare(args.manifest_dir, args.image_root.resolve(strict=True), args.max_images)
    args.out.mkdir(parents=True, exist_ok=True)
    for split, items in rows.items():
        with (args.out / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
