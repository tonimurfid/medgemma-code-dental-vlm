#!/usr/bin/env python3
"""Print aggregate differences between two locally prepared manifest versions."""

import argparse
import json
from pathlib import Path

from prepare_multilabel import load
from visit_multilabel import CLASSES


def compare(old, new):
    a = {row["checkup_id"]: row for row in old}
    b = {row["checkup_id"]: row for row in new}
    if len(a) != len(old) or len(b) != len(new):
        raise ValueError("Duplicate visits in manifest")
    shared = a.keys() & b.keys()
    if any(a[k]["patient_id"] != b[k]["patient_id"] for k in shared):
        raise ValueError("Patient assignment changed")
    return {"old_visits": len(a), "new_visits": len(b),
            "visits_added": len(b.keys() - a.keys()), "visits_removed": len(a.keys() - b.keys()),
            "shared_visits_with_changed_labels": sum(set(a[k]["labels"]) != set(b[k]["labels"]) for k in shared),
            "empty_to_positive_shared_visits": sum(not a[k]["labels"] and bool(b[k]["labels"]) for k in shared),
            "positive_to_empty_shared_visits": sum(bool(a[k]["labels"]) and not b[k]["labels"] for k in shared),
            "per_class_shared_visits_gained": {c: sum(c not in a[k]["labels"] and c in b[k]["labels"] for k in shared) for c in CLASSES},
            "per_class_shared_visits_lost": {c: sum(c in a[k]["labels"] and c not in b[k]["labels"] for k in shared) for c in CLASSES}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=Path("data/multilabel"))
    parser.add_argument("--new", type=Path, default=Path("data/multilabel_v2"))
    args = parser.parse_args()
    print(json.dumps({split: compare(load(args.old / f"{split}.jsonl"), load(args.new / f"{split}.jsonl"))
                      for split in ("train", "val", "test")}, indent=2))


if __name__ == "__main__":
    main()
