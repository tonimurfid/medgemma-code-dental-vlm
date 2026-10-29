#!/usr/bin/env python3
"""Audit unmapped COde training labels without changing labels or training data."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from prepare_multilabel import ALIASES, canonical, load, target


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def audit(examples):
    grouped = defaultdict(list)
    for row in examples:
        grouped[row["checkup_id"]].append(row)
    unknown, empty_unknown, conflicts = Counter(), Counter(), 0
    empty, multi, consistent = 0, 0, 0
    for rows in grouped.values():
        sets = {canonical(row)[0] for row in rows}
        if len(sets) != 1:
            conflicts += 1
            continue
        labels = next(iter(sets))
        consistent += 1
        empty += not labels
        multi += len(labels) > 1
        # Count a component at most once per visit, regardless of augmented examples.
        parts = {part.strip() for row in rows for part in target(row).split(",")}
        missing = parts - set(ALIASES)
        unknown.update(missing)
        if not labels:
            empty_unknown.update(missing)
    normalized = defaultdict(set)
    for name, label in ALIASES.items():
        normalized[normalize(name)].add(label)
    medical = re.compile(r"caries|carious|gingiv|pulpit|maloccl|tooth.*(loss|missing|defect)|龋|龈|髓|错.*颌|缺牙|缺失|缺损", re.I)
    entries = []
    for name, count in unknown.most_common():
        matches = sorted(normalized.get(normalize(name), set()))
        entries.append({"source_label": name, "visits": count,
                        "zero_target_visits": empty_unknown[name],
                        "normalized_exact_candidates": matches,
                        "medical_keyword_candidate": bool(medical.search(name)),
                        "requires_review": True})
    return {"input_visits": len(grouped), "consistent_visits": consistent,
            "conflicting_visits_excluded_from_counts": conflicts,
            "zero_target_visits": empty, "multi_target_visits": multi,
            "distinct_unmapped_components": len(entries), "unmapped": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/official_splits"))
    parser.add_argument("--out", type=Path, default=Path("data/multilabel_label_audit.json"))
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    # Derive vocabulary decisions from training only; no test or validation labels.
    report = audit(load(args.manifest_dir / "train.jsonl"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "unmapped"}, indent=2))
    short = [r for r in report["unmapped"] if len(r["source_label"]) <= 80]
    print("Most frequent short unmapped training components (visit counts):")
    print(json.dumps(short[:args.top], ensure_ascii=False, indent=2))
    candidates = [r for r in short if r["normalized_exact_candidates"] or r["medical_keyword_candidate"]]
    print("Candidate variants for review; keywords are NOT proof of equivalence:")
    print(json.dumps(candidates[:args.top], ensure_ascii=False, indent=2))
    print(f"Full local audit: {args.out}. No automatic remapping performed.")
    print("The full audit contains raw label strings: review before sharing; do not commit.")


if __name__ == "__main__":
    main()
