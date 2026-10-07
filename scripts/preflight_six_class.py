"""Check six-class manifests and encode representative visits with MedGemma."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from codevlm.visit_model import CLASSES, encode_visit


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_splits(root, manifest_dir):
    sets = {}
    image_sets = {}
    result = {}
    for name in ("train", "val", "test"):
        rows = load(manifest_dir / f"{name}.jsonl")
        if not rows or any(x["label"] not in CLASSES or not x["images"] for x in rows):
            raise ValueError(f"Invalid or empty {name} manifest")
        sets[name] = {x["patient_id"] for x in rows}
        image_sets[name] = {str(path) for x in rows for path in x["images"]}
        if len({x["checkup_id"] for x in rows}) != len(rows):
            raise ValueError(f"Duplicate checkup in {name}")
        for relative in image_sets[name]:
            path = (root / relative).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise ValueError(f"Missing/outside image root in {name}")
        result[name] = {"visits": len(rows), "patients": len(sets[name]),
                        "labels": dict(Counter(x["label"] for x in rows))}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if sets[a] & sets[b] or image_sets[a] & image_sets[b]:
            raise ValueError(f"Patient/image overlap between {a} and {b}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/six_class"))
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/extracted"))
    parser.add_argument("--model", default="google/medgemma-1.5-4b-it")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--processor", action="store_true", help="Use the gated model processor on min/max view counts per split")
    args = parser.parse_args()
    summary = check_splits(args.image_root.resolve(strict=True), args.manifest_dir)
    print(json.dumps(summary, indent=2))
    if args.processor:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.model)
        for split in ("train", "val", "test"):
            rows = load(args.manifest_dir / f"{split}.jsonl")
            for row in (min(rows, key=lambda x: len(x["images"])),
                        max(rows, key=lambda x: len(x["images"]))):
                encoded = encode_visit(processor, row, args.image_root, args.max_tokens)
                print(split, "images:", len(row["images"]), "tokens:", encoded["input_ids"].shape[-1],
                      "input shapes:", {key: list(value.shape) for key, value in encoded.items()})
    print("Preflight passed. Labels are visit-derived; image-level diagnosis has not been verified.")


if __name__ == "__main__":
    main()
