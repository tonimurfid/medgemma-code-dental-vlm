#!/usr/bin/env python3
"""Build an image-only, six-class visit-level subset from patient-disjoint COde splits.

Keep all outputs under data/: labels come from visit notes, not per-image verification.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


ALIASES = {
    "Class III Malocclusion": "Class III Malocclusion", "Ⅲ类错颌": "Class III Malocclusion",
    "Dental Caries": "Dental Caries", "龋齿": "Dental Caries",
    "Gingivitis": "Gingivitis", "牙龈炎": "Gingivitis",
    "Pulpitis": "Pulpitis", "牙髓炎": "Pulpitis",
    "Tooth Loss": "Tooth Loss", "牙齿缺失": "Tooth Loss",
    "Tooth Structure Loss": "Tooth Structure Loss", "牙体缺损": "Tooth Structure Loss",
}


def load(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def target(example):
    answers = [message.get("content") for message in example["messages"]
               if message.get("role") == "assistant"]
    if len(answers) != 1 or not isinstance(answers[0], str):
        raise ValueError("Expected one textual assistant target")
    return answers[0].strip()


def image_index(root):
    index = defaultdict(list)
    for path in (root / "Images").rglob("*"):
        if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg"}:
            index[path.name.casefold()].append(path.relative_to(root).as_posix())
    if not index:
        raise ValueError(f"No JPEG files under {root / 'Images'}")
    return index


def resolve_paths(paths, root, index):
    resolved = []
    for original in paths:
        path = Path(str(original).replace("\\", "/"))
        candidate = (root / path).resolve()
        if candidate.is_relative_to(root.resolve()) and candidate.is_file():
            resolved.append(candidate.relative_to(root.resolve()).as_posix())
            continue
        matches = index.get(path.name.casefold(), [])
        if len(matches) != 1:
            raise ValueError(f"Image basename cannot be resolved uniquely (matches={len(matches)})")
        resolved.append(matches[0])
    return resolved


def pick_evenly(paths, limit):
    if len(paths) <= limit:
        return paths
    if limit == 1:
        return [paths[0]]
    return [paths[(i * (len(paths) - 1)) // (limit - 1)] for i in range(limit)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/official_splits"))
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/extracted"))
    parser.add_argument("--out", type=Path, default=Path("data/six_class"))
    parser.add_argument("--max-images", type=int, default=4)
    args = parser.parse_args()
    if args.max_images < 1:
        parser.error("--max-images must be positive")
    index = image_index(args.image_root)
    output = {}
    all_patients = {}
    mixed = {}
    for split in ("train", "val", "test"):
        groups = defaultdict(list)
        excluded_checkups = set()
        for example in load(args.manifest_dir / f"{split}.jsonl"):
            label = ALIASES.get(target(example))
            if label:
                groups[example["checkup_id"]].append((label, example))
            else:
                excluded_checkups.add(example["checkup_id"])
        mixed_target_visits = len(excluded_checkups & groups.keys())
        for checkup in excluded_checkups:
            groups.pop(checkup, None)
        records = []
        for checkup in sorted(groups):
            candidates = groups[checkup]
            labels = {label for label, _ in candidates}
            patients = {ex["patient_id"] for _, ex in candidates}
            if len(labels) != 1 or len(patients) != 1:
                raise ValueError("Conflicting patient or class within a checkup")
            # Multiple JSON examples may contain augmented image subsets of one visit.
            _, representative = max(candidates, key=lambda item: len(item[1]["images"]))
            paths = resolve_paths(representative["images"], args.image_root, index)
            if not paths:
                raise ValueError("Selected visit has no image")
            records.append({"checkup_id": checkup, "patient_id": representative["patient_id"],
                            "label": next(iter(labels)), "images": pick_evenly(paths, args.max_images),
                            "available_images": len(paths),
                            "label_provenance": "visit_notes_single_target_not_image_verified"})
        if not records:
            raise ValueError(f"No six-class visits in {split}")
        output[split] = records
        all_patients[split] = {r["patient_id"] for r in records}
        mixed[split] = mixed_target_visits
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        if all_patients[first] & all_patients[second]:
            raise ValueError(f"Patient leakage across {first}/{second}")
        if {p for r in output[first] for p in r["images"]} & {p for r in output[second] for p in r["images"]}:
            raise ValueError(f"Image overlap across {first}/{second}")

    summary = {split: {"visits": len(rows), "patients": len(all_patients[split]),
                       "labels": dict(sorted(Counter(r["label"] for r in rows).items())),
                       "views_reduced": sum(r["available_images"] > args.max_images for r in rows),
                       "mixed_target_visits_excluded": mixed[split]}
               for split, rows in output.items()}
    summary["protocol"] = {"max_images": args.max_images,
                            "view_selection": "evenly spaced, original order, longest available image subset",
                            "target": "six canonical English single labels from visit-derived annotations",
                            "evaluation_unit": "one example per checkup; patient-disjoint splits"}
    args.out.mkdir(parents=True, exist_ok=True)
    for split, rows in output.items():
        with (args.out / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
