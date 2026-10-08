"""Generate one English diagnosis per COde visit and report six-class metrics.

Evaluate validation during development; reserve test for the final locked run.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from codevlm.visit_model import CLASSES, chat_for_visit
from preflight_six_class import check_splits, load


def parse_label(response):
    normalized = response.strip().strip(" .\n\t").casefold()
    return next((label for label in CLASSES if label.casefold() == normalized), None)


def summarize(rows):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

    truth = [x["true"] for x in rows]
    predicted = [x["prediction"] or "<INVALID>" for x in rows]
    return {
        "visits": len(rows), "patients": len({x["patient_id"] for x in rows}),
        "accuracy": accuracy_score(truth, predicted),
        "balanced_accuracy": recall_score(truth, predicted, labels=CLASSES,
                                           average="macro", zero_division=0),
        "macro_f1": f1_score(truth, predicted, labels=CLASSES, average="macro", zero_division=0),
        "per_class_f1": dict(zip(CLASSES, f1_score(truth, predicted, labels=CLASSES,
                                                 average=None, zero_division=0))),
        "invalid_count": sum(x["prediction"] is None for x in rows),
        "invalid_rate": sum(x["prediction"] is None for x in rows) / len(rows),
        "confusion_labels": [*CLASSES, "<INVALID>"],
        "confusion_matrix": confusion_matrix(truth, predicted,
                                             labels=[*CLASSES, "<INVALID>"]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/six_class"))
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/extracted"))
    parser.add_argument("--model", default="google/medgemma-1.5-4b-it")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/val_predictions.json"))
    parser.add_argument("--limit", type=int, default=0, help="First N visits for debugging only")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()
    check_splits(args.image_root.resolve(strict=True), args.manifest_dir)
    records = load(args.manifest_dir / f"{args.split}.jsonl")
    if args.limit < 0 or args.max_new_tokens < 1:
        parser.error("--limit cannot be negative; --max-new-tokens must be positive")
    if args.limit:
        records = records[:args.limit]

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation needs a CUDA GPU")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype,
                                                        device_map="auto")
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    print(f"Evaluation split: {args.split}; adapter: {args.adapter if args.adapter else 'ZERO-SHOT'}; output: {args.out}", flush=True)
    results = []
    for number, row in enumerate(records, start=1):
        prompt = chat_for_visit(row, args.image_root)
        inputs = processor.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        text = processor.decode(generated[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        results.append({"patient_id": row["patient_id"], "checkup_id": row["checkup_id"],
                        "true": row["label"], "prediction": parse_label(text), "raw": text})
        if number % 25 == 0:
            print(f"Evaluated {number}/{len(records)} visits", flush=True)
    metrics = summarize(results)
    if args.limit:
        print("DEBUG SUBSET: these are the first N visits, may omit classes, and metrics must not be interpreted as model quality.")
    payload = {"scope": "visit_derived_weak_labels", "split": args.split,
               "partial_debug_run": bool(args.limit), "model": args.model,
               "adapter": str(args.adapter) if args.adapter else None,
               "metrics": metrics, "predictions": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Local prediction file: {args.out} (contains patient/checkup IDs; do not commit)")


if __name__ == "__main__":
    main()
