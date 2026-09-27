"""Data leakage, image decoding and optional actual MedGemma processor check."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from codevlm.data import audit_manifests, load_manifest, require_image_verified
from codevlm.model import MODEL_ID, encode_example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--processor", action="store_true",
                        help="Load gated HF processor and encode one example per split (no model/GPU)")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--allow-weak-visit-labels", action="store_true",
                        help="Exploratory engineering only; deterministic one-image-per-checkup")
    args = parser.parse_args()
    manifests = {split: load_manifest(args.manifest_dir / f"{split}.jsonl", args.image_root)
                 for split in ("train", "val", "test")}
    if any(not rows for rows in manifests.values()):
        raise ValueError("All three split manifests must contain examples")
    summary = audit_manifests(manifests, args.image_root)
    for rows in manifests.values():
        require_image_verified(rows, allow_weak=args.allow_weak_visit_labels)
    if args.processor:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.model)
        for split, rows in manifests.items():
            encoded = encode_example(processor, rows[0], args.image_root, args.max_tokens)
            if "pixel_values" not in encoded:
                raise ValueError(f"Processor did not encode image in {split}")
            print(f"{split} processor tokens: {encoded['input_ids'].shape[-1]}")
    print(json.dumps(summary, indent=2))
    if any(r["label_provenance"] == "visit_label_weak" for rows in manifests.values() for r in rows):
        print("EXPLORATORY ONLY: weak checkup-level labels do not prove per-image diagnosis.")
    print("Preflight passed. Annotation provenance is self-reported; review it manually.")


if __name__ == "__main__":
    main()
