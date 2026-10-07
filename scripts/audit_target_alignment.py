#!/usr/bin/env python3
"""Compare exact singleton training targets against official test targets.

Prints only official test label strings and aggregate counts, never clinical prompts.
"""

import argparse
import json
from pathlib import Path


def load(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def answer(record):
    values = [message.get("content") for message in record["messages"]
              if message.get("role") == "assistant"]
    if len(values) != 1 or not isinstance(values[0], str):
        raise ValueError("Expected one textual assistant answer")
    return values[0].strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/official_splits"))
    args = parser.parse_args()
    splits = {name: list(load(args.manifest_dir / f"{name}.jsonl"))
              for name in ("train", "val", "test")}
    test_labels = sorted({answer(row) for row in splits["test"]})
    if len(test_labels) != 12 or any("," in label for label in test_labels):
        raise ValueError("Expected 12 distinct singleton test strings; inspect dataset revision")
    print("Official test singleton labels:", len(test_labels))
    print("label | train examples/patients/checkups | val examples/patients/checkups | test examples/patients/checkups")
    for label in test_labels:
        values = []
        for name in ("train", "val", "test"):
            subset = [row for row in splits[name] if answer(row) == label]
            values.append(f"{len(subset)}/{len({r['patient_id'] for r in subset})}/{len({r['checkup_id'] for r in subset})}")
        print(label, "|", " | ".join(values))
    for name in ("train", "val"):
        exact = sum(answer(row) in test_labels for row in splits[name])
        print(name, "exact singleton test-label examples:", exact,
              "other examples:", len(splits[name]) - exact)


if __name__ == "__main__":
    main()
