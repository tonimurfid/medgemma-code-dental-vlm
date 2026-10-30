#!/usr/bin/env python3
"""Validate six-target multi-label manifests and optionally encode representative rows."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visit_multilabel import CLASSES, answer, encode


def load(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def check(root, manifest_dir):
    data = {}
    for split in ("train", "val", "test"):
        rows = load(manifest_dir / f"{split}.jsonl")
        if not rows or len({row["checkup_id"] for row in rows}) != len(rows):
            raise ValueError(f"Empty or duplicate checkup in {split}")
        for row in rows:
            answer(row["labels"])
            if not row["images"] or len(set(row["images"])) != len(row["images"]):
                raise ValueError(f"Empty/duplicate images in {split}")
            for relative in row["images"]:
                path = (root / relative).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    raise ValueError(f"Image missing or outside root in {split}")
        data[split] = rows
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if {r["patient_id"] for r in data[a]} & {r["patient_id"] for r in data[b]}:
            raise ValueError(f"Patient leakage: {a}/{b}")
        if {p for r in data[a] for p in r["images"]} & {p for r in data[b] for p in r["images"]}:
            raise ValueError(f"Image leakage: {a}/{b}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/multilabel"))
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/extracted"))
    parser.add_argument("--model", default="google/medgemma-1.5-4b-it")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--processor", action="store_true")
    parser.add_argument("--answer-format", choices=("set", "binary"), default="set")
    args = parser.parse_args()
    data = check(args.image_root.resolve(strict=True), args.manifest_dir)
    for split, rows in data.items():
        print(split, "visits", len(rows), "patients", len({r["patient_id"] for r in rows}),
              "positives", {name: sum(name in r["labels"] for r in rows) for name in CLASSES},
              "empty sets", sum(not r["labels"] for r in rows))
    if args.processor:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.model)
        for split, rows in data.items():
            examples = [min(rows, key=lambda r: len(r["images"])), max(rows, key=lambda r: len(r["images"]))]
            examples += [next((r for r in rows if len(r["labels"]) > 1), rows[0])]
            for row in examples:
                encoded = encode(processor, row, args.image_root, args.max_tokens, args.answer_format)
                print(split, "images", len(row["images"]), "targets", len(row["labels"]),
                      "tokens", encoded["input_ids"].shape[-1])
    print("Preflight passed; visit-derived labels are not image-verified.")


if __name__ == "__main__":
    main()
