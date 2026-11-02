#!/usr/bin/env python3
"""Frozen CLIP vision encoder + six balanced logistic/sigmoid heads on COde visits.

Uses the same selected images, labels and patient splits as the V2 VLM task.
This is a general-domain visual linear probe, not a medical/SOTA baseline.
Only training and validation features are extracted. Keep all outputs local.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from preflight_multilabel import check
from visit_multilabel import CLASSES
from evaluate_multilabel import summarize


def fit_head(features, targets, seed=42):
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if any(targets[:, i].sum() in (0, len(targets)) for i in range(len(CLASSES))):
        raise ValueError("Each training class needs both positive and negative visits")
    # Scaling and class weights are fitted from training data only.
    model = make_pipeline(StandardScaler(), OneVsRestClassifier(
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed)))
    return model.fit(features, targets)


def records_for_scores(rows, scores):
    if scores.shape != (len(rows), len(CLASSES)) or not np.isfinite(scores).all():
        raise ValueError("Invalid probability matrix")
    return [{"patient_id": r["patient_id"], "checkup_id": r["checkup_id"],
             "true": r["labels"], "prediction": [c for c, p in zip(CLASSES, prob) if p >= 0.5],
             "probabilities": dict(zip(CLASSES, map(float, prob)))} for r, prob in zip(rows, scores)]


def fingerprint(data, root, model_id, commit):
    digest = hashlib.sha256()
    digest.update(json.dumps({"encoder": model_id, "commit": commit, "data": data}, sort_keys=True).encode())
    for relative in sorted({p for rows in data.values() for r in rows for p in r["images"]}):
        digest.update(relative.encode())
        with (root / relative).open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def extract(rows, root, model, processor, device):
    import torch
    from PIL import Image

    vectors = []
    for index, row in enumerate(rows, 1):
        images = []
        for relative in row["images"]:
            with Image.open(root / relative) as source:
                images.append(source.convert("RGB").copy())
        batch = processor(images=images, return_tensors="pt").to(device)
        with torch.inference_mode():
            pooled = model(**batch).pooler_output.float()
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            vector = torch.nn.functional.normalize(pooled.mean(dim=0), dim=0)
        vectors.append(vector.cpu().numpy())
        if index % 100 == 0 or index == len(rows):
            print(f"Encoded {index}/{len(rows)} visits", flush=True)
    return np.stack(vectors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/multilabel_v2"))
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/extracted"))
    parser.add_argument("--out", type=Path, default=Path("outputs/visual_clip_v2"))
    parser.add_argument("--encoder", default="openai/clip-vit-base-patch32")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Encode two visits per split; do not fit/report a classifier")
    args = parser.parse_args()
    root = args.image_root.resolve(strict=True)
    checked = check(root, args.manifest_dir)
    data = {s: checked[s] for s in ("train", "val")}
    if args.smoke:
        data = {s: rows[:2] for s, rows in data.items()}
    elif (args.out / "classifier.joblib").exists() or (args.out / "val.json").exists():
        raise ValueError("Output already contains a completed run; choose another --out")

    import torch
    from transformers import AutoImageProcessor, CLIPVisionModel

    if not torch.cuda.is_available():
        raise RuntimeError("Use the CUDA server for feature extraction")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    processor = AutoImageProcessor.from_pretrained(args.encoder, revision=args.revision)
    model = CLIPVisionModel.from_pretrained(args.encoder, revision=args.revision).to(device).eval()
    model.requires_grad_(False)
    commit = getattr(model.config, "_commit_hash", None)
    if args.smoke:
        for split, rows in data.items():
            print(split, "feature shape:", extract(rows, root, model, processor, device).shape)
        print("Vision encoder smoke passed. No classifier metrics reported.")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    key = fingerprint(data, root, args.encoder, commit or args.revision)
    cache = args.out / "features.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if str(saved["fingerprint"].item()) != key:
                raise ValueError("Feature cache does not match images/manifests/encoder revision")
            features = {s: saved[s].copy() for s in data}
        print("Loaded matching feature cache", flush=True)
    else:
        features = {s: extract(rows, root, model, processor, device) for s, rows in data.items()}
        np.savez_compressed(cache, fingerprint=np.array(key), **features)
    del model
    torch.cuda.empty_cache()
    targets = np.array([[int(c in row["labels"]) for c in CLASSES] for row in data["train"]])
    head = fit_head(features["train"], targets, args.seed)
    probabilities = head.predict_proba(features["val"])
    records = records_for_scores(data["val"], probabilities)
    metrics = summarize(records)
    all_negative = records_for_scores(data["val"], np.zeros_like(probabilities))
    report = {"task": "six_target_visual_linear_probe", "scope": "visit_derived_weak_labels",
              "split": "val", "encoder": args.encoder, "encoder_commit": commit,
              "image_control": "matched", "threshold": 0.5, "seed": args.seed,
              "feature_fingerprint": key, "classes": CLASSES,
              "class_weight": "balanced, computed independently per class on training visits",
              "pooling": "L2-normalized image features, mean across selected views, L2-normalized visit feature",
              "metrics": metrics, "all_negative_metrics": summarize(all_negative), "predictions": records}
    import joblib

    joblib.dump(head, args.out / "classifier.joblib")
    (args.out / "val.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"visual_baseline": metrics, "all_negative": report["all_negative_metrics"]}, indent=2))
    print("Saved classifier, cached features and local validation predictions; do not commit patient data.")


if __name__ == "__main__":
    main()
