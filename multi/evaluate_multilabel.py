#!/usr/bin/env python3
"""Evaluate six-target visit-level predictions; test is exploratory after pilot reuse."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preflight_multilabel import check
from visit_multilabel import CLASSES, messages, parse
from image_controls import shuffle_visit_images


def summarize(records):
    from sklearn.metrics import f1_score, precision_score, recall_score

    true = [[int(name in r["true"]) for name in CLASSES] for r in records]
    pred = [[int(name in (r["prediction"] or [])) for name in CLASSES] for r in records]
    valid = [r["prediction"] is not None for r in records]
    from collections import Counter
    groups = {}
    for name, subset in [
        ("empty_target", [r for r in records if not r["true"]]),
        ("positive_target", [r for r in records if r["true"]]),
        ("multi_target", [r for r in records if len(r["true"]) > 1]),
    ]:
        correct = sum(r["prediction"] is not None and set(r["prediction"]) == set(r["true"]) for r in subset)
        groups[name] = {"visits": len(subset), "exact_correct": correct,
                        "exact_accuracy": correct / len(subset) if subset else None}
    return {"true_cardinality": dict(Counter(len(r["true"]) for r in records)),
            "predicted_cardinality_valid_only": dict(Counter(len(r["prediction"]) for r in records if r["prediction"] is not None)),
            "subgroups": groups,
            "visits": len(records), "patients": len({r["patient_id"] for r in records}),
            "exact_set_accuracy": sum(ok and a == b for ok, a, b in zip(valid, true, pred)) / len(records),
            "macro_f1": f1_score(true, pred, average="macro", zero_division=0),
            "micro_f1": f1_score(true, pred, average="micro", zero_division=0),
            "per_class_f1": dict(zip(CLASSES, f1_score(true, pred, average=None, zero_division=0))),
            "per_class_precision": dict(zip(CLASSES, precision_score(true, pred, average=None, zero_division=0))),
            "per_class_recall": dict(zip(CLASSES, recall_score(true, pred, average=None, zero_division=0))),
            "invalid_count": valid.count(False), "invalid_rate": valid.count(False) / len(records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/multilabel"))
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/extracted"))
    parser.add_argument("--model", default="google/medgemma-1.5-4b-it")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/multilabel_val.json"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=72)
    parser.add_argument("--image-control", choices=("matched", "shuffled"), default="matched")
    parser.add_argument("--control-seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit < 0 or args.max_new_tokens < 1:
        parser.error("Invalid limit or generation length")
    scope = json.loads((args.adapter / "research_scope.json").read_text(encoding="utf-8"))
    if scope.get("task") != "six_target_multilabel_set_generation":
        raise ValueError("Adapter is not from this multi-label task")
    answer_format = scope.get("answer_format", "set")
    if answer_format not in {"set", "binary"}:
        raise ValueError("Unrecognized adapter answer format")
    if answer_format == "binary" and scope.get("supervision_version", 0) < 2:
        raise ValueError("Legacy binary adapter used mismatched set-format training targets. "
                         "Do not evaluate as a binary experiment; reparse saved raw outputs as a diagnostic.")
    print("Adapter answer format:", answer_format, flush=True)
    rows = check(args.image_root.resolve(strict=True), args.manifest_dir)[args.split]
    controlled = shuffle_visit_images(rows, args.control_seed) if args.image_control == "shuffled" else rows
    if args.limit:
        rows, controlled = rows[:args.limit], controlled[:args.limit]

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    predictions = []
    for number, (row, image_row) in enumerate(zip(rows, controlled), 1):
        prompt = messages(image_row, args.image_root, answer_format=answer_format)
        inputs = processor.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                       pad_token_id=processor.tokenizer.eos_token_id)
        raw = processor.decode(generated[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        predictions.append({"patient_id": row["patient_id"], "checkup_id": row["checkup_id"],
                            "true": row["labels"], "prediction": parse(raw, answer_format), "raw": raw})
        if number % 25 == 0:
            print(f"Evaluated {number}/{len(rows)} visits", flush=True)
    metrics = summarize(predictions)
    payload = {"scope": "visit_derived_weak_labels", "task": "six_target_multilabel_set_generation",
               "split": args.split, "partial_debug_run": bool(args.limit),
               "test_reused_after_prior_six_class_pilot": args.split == "test",
               "answer_format": answer_format,
               "image_control": args.image_control, "control_seed": args.control_seed,
               "adapter": str(args.adapter), "metrics": metrics, "predictions": predictions}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("Local predictions contain patient/checkup IDs; do not commit.")


if __name__ == "__main__":
    main()
