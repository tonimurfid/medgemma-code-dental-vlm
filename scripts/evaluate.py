import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from codevlm.data import LABELS, load_manifest, require_image_verified
from codevlm.model import MODEL_ID, messages


def normalized_label(answer):
    candidate = answer.strip().strip(". \n\t").lower()
    return next((label for label in LABELS if candidate == label.lower()), None)


def main():
    parser = argparse.ArgumentParser(description="Generate labels and score a frozen test manifest")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--allow-weak-visit-labels", action="store_true",
                        help="Exploratory engineering only; metrics are not image-grounded performance")
    args = parser.parse_args()
    adapter_scope = None
    if args.adapter and (args.adapter / "research_scope.json").is_file():
        adapter_scope = json.loads((args.adapter / "research_scope.json").read_text(encoding="utf-8"))
    rows = load_manifest(args.manifest, args.image_root)
    if not rows:
        raise ValueError("Empty manifest")
    require_image_verified(rows, allow_weak=args.allow_weak_visit_labels)
    weak_used = any(r["label_provenance"] == "visit_label_weak" for r in rows)
    if weak_used:
        print("EXPLORATORY ONLY: scores against visit labels are not image-grounded performance")

    import torch
    from peft import PeftModel
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation of the 4B model requires a CUDA GPU in this starter")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    predictions = []
    for row in rows:
        inputs = processor.apply_chat_template(messages(row, args.image_root), add_generation_prompt=True,
                                               tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        raw = processor.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        predictions.append({"record_id": row["record_id"], "patient_id": row["patient_id"],
                            "true": row["label"], "raw": raw, "pred": normalized_label(raw)})
    true = [p["true"] for p in predictions]
    pred = [p["pred"] or "INVALID" for p in predictions]
    names = list(LABELS) + ["INVALID"]
    result = {"scope": "exploratory_weak_visit_labels" if weak_used else "expert_verified_per_image",
              "adapter_training_scope": adapter_scope,
              "single_image_not_original_code_benchmark": True,
              "n": len(rows), "invalid": Counter(pred)["INVALID"],
              "accuracy": accuracy_score(true, pred),
              "balanced_accuracy": balanced_accuracy_score(true, pred),
              "macro_f1": f1_score(true, pred, labels=list(LABELS), average="macro", zero_division=0),
              "per_class": classification_report(true, pred, labels=list(LABELS),
                                                 output_dict=True, zero_division=0),
              "confusion_labels": names,
              "confusion_matrix": confusion_matrix(true, pred, labels=names).tolist(),
              "predictions": predictions}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("n", "invalid", "accuracy", "balanced_accuracy", "macro_f1")}, indent=2))


if __name__ == "__main__":
    main()
