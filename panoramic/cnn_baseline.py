"""Conventional image classifier baseline on the same data and metrics as the MedGemma runs.

ResNet-50 (ImageNet weights), seven sigmoid outputs, binary cross-entropy. Same PanoraDent train/val
images, same class-aware sampler and the same 896x896 input size as MedGemma 1.5. The epoch is chosen by mean
validation AUROC and one threshold per class by validation balanced accuracy; test sets are only scored.

    python -m panoramic.cnn_baseline --seed 42
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from panoramic import data, metrics
from panoramic import labels as L
from panoramic.evaluate import DRIVE, overlap_exclusions

SETS = ["panoradent:test", "mopg7:all", "dentalopg:all"]
CLASSES = list(L.CLASSES)


def auroc(y, score):
    """Mann-Whitney AUROC with average ranks for ties; None when one class is absent."""
    y, score = np.asarray(y, bool), np.asarray(score, float)
    positives, negatives = int(y.sum()), int((~y).sum())
    if not positives or not negatives:
        return None
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float((ranks[y].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def best_threshold(y, score):
    """Threshold with the highest balanced accuracy; 0.5 when the class is absent on either side."""
    y, score = np.asarray(y, bool), np.asarray(score, float)
    if y.all() or not y.any():
        return 0.5
    values = np.unique(score)
    cuts = np.concatenate([(values[:-1] + values[1:]) / 2, [0.5]])
    balanced = [((score[y] >= c).mean() + (score[~y] < c).mean()) / 2 for c in cuts]
    top = np.flatnonzero(np.isclose(balanced, max(balanced)))
    return float(cuts[top[np.argmin(np.abs(cuts[top] - 0.5))]])


def targets(rows):
    return np.array([[c in r["labels"] for c in CLASSES] for r in rows], dtype=np.float32)


def load_pixels(rows, size):
    """All images as one uint8 grayscale array, stretched to a square like MedGemma 1.5's processor does."""
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    def read(row):
        with Image.open(row["image_path"]) as image:
            return np.asarray(image.convert("L").resize((size, size), Image.BILINEAR))
    with ThreadPoolExecutor(8) as pool:
        return np.stack(list(pool.map(read, rows)))


def records(rows, probabilities, thresholds):
    out = []
    for row, p in zip(rows, probabilities):
        out.append({"image_id": row["image_id"], "source_split": row["source_split"], "site": row["site"],
                    "true": row["labels"], "probabilities": {c: round(float(v), 6) for c, v in zip(CLASSES, p)},
                    "prediction": [c for c, v, t in zip(CLASSES, p, thresholds) if v >= t],
                    "prediction_at_0.5": [c for c, v in zip(CLASSES, p) if v >= 0.5]})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", help="Default: cnn_resnet50_s<seed>")
    parser.add_argument("--sets", nargs="+", default=SETS)
    parser.add_argument("--size", type=int, default=896)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--sampling", choices=("natural", "sqrt_inverse"), default="sqrt_inverse")
    parser.add_argument("--random-weights", action="store_true", help="No ImageNet weights (CPU tests only)")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--local-data", type=Path, default=Path("/content/pano_data"))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    drive = DRIVE.exists()
    args.name = args.name or f"cnn_resnet50_s{args.seed}"
    args.data_dir = args.data_dir or (DRIVE / "datasets" / "panoramic_v1" if drive else Path("data/panoramic_v1"))
    args.out_dir = args.out_dir or (DRIVE / "results" / "panoramic" if drive else Path("outputs/results"))

    import torch
    import torchvision
    from torch import nn
    from torchvision.transforms import v2

    started = time.time()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = data.materialize(args.data_dir, "panoradent", args.local_data)
    train_rows, val_rows = data.load_rows(folder, ["train"]), data.load_rows(folder, ["val"])
    x_train = torch.from_numpy(load_pixels(train_rows, args.size))
    y_train = torch.from_numpy(targets(train_rows))
    x_val, y_val = torch.from_numpy(load_pixels(val_rows, args.size)), targets(val_rows)
    print(f"[cnn] images train={len(train_rows)} val={len(val_rows)} size={args.size} device={device}", flush=True)

    weights = None if args.random_weights else torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    model = torchvision.models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model = model.to(device, memory_format=torch.channels_last)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    # Labels do not name a side, so a left-right flip keeps them valid.
    augment = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomAffine(5, translate=(0.03, 0.03), scale=(0.95, 1.05)),
                          v2.ColorJitter(brightness=0.15, contrast=0.15)])

    def batch_of(pixels, index):
        x = pixels[index].to(device).unsqueeze(1).float() / 255
        return x.expand(-1, 3, -1, -1)

    def forward(x):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            return model(((x - mean) / std).to(memory_format=torch.channels_last)).float()

    def predict(pixels):
        model.eval()
        with torch.inference_mode():
            return np.concatenate([torch.sigmoid(forward(batch_of(pixels, torch.arange(i, min(i + 32, len(pixels))))))
                                   .cpu().numpy() for i in range(0, len(pixels), 32)])

    sampling, sampling_report = data.sampling_weights(train_rows, args.sampling)
    generator = torch.Generator().manual_seed(args.seed)
    sampling = torch.tensor(sampling, dtype=torch.double)
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                   {"params": plain, "weight_decay": 0.0}], lr=args.lr)
    steps = args.epochs * ((len(train_rows) + args.batch - 1) // args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps, pct_start=0.1)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order, losses = torch.multinomial(sampling, len(train_rows), replacement=True, generator=generator), []
        for index in order.split(args.batch):
            # One call per image: v2 transforms draw a single set of parameters per call.
            images = torch.stack([augment(image) for image in batch_of(x_train, index)])
            loss = loss_fn(forward(images), y_train[index].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        p_val = predict(x_val)
        scores = [auroc(y_val[:, i], p_val[:, i]) for i in range(len(CLASSES))]
        value = float(np.mean([s for s in scores if s is not None]))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_mean_auroc": value})
        print(f"[cnn] epoch {epoch}/{args.epochs} loss={np.mean(losses):.4f} val AUROC={value:.4f}", flush=True)
        if value > best:
            best, best_epoch = value, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    p_val = predict(x_val)
    thresholds = [best_threshold(y_val[:, i], p_val[:, i]) for i in range(len(CLASSES))]
    config = {"task": "panoramic_cnn_baseline", "architecture": "torchvision resnet50",
              "weights": None if args.random_weights else "IMAGENET1K_V2", "seed": args.seed, "size": args.size,
              "epochs": args.epochs, "batch": args.batch, "lr": args.lr, "weight_decay": args.weight_decay,
              "sampling": sampling_report, "best_epoch": best_epoch, "best_val_mean_auroc": best,
              "thresholds": dict(zip(CLASSES, thresholds)), "history": history,
              "torch": torch.__version__, "torchvision": torchvision.__version__,
              "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    payload = {"name": args.name, "config": config, "results": {}}
    for spec in args.sets:
        name, _, split = spec.partition(":")
        rows = data.load_rows(data.materialize(args.data_dir, name, args.local_data),
                              None if split in ("", "all") else [split])
        excluded = overlap_exclusions(args.data_dir, name)
        rows = [r for r in rows if r["image_id"] not in excluded]
        p = predict(torch.from_numpy(load_pixels(rows, args.size)))
        found, y = records(rows, p, thresholds), targets(rows)
        scored = L.scored_classes(name)
        areas = {c: auroc(y[:, CLASSES.index(c)], p[:, CLASSES.index(c)]) for c in scored}
        known = [a for a in areas.values() if a is not None]
        result = {"overlap_excluded": len(excluded), "strict": metrics.report(found, name, "prediction", args.bootstrap),
                  "at_0.5": metrics.report(found, name, "prediction_at_0.5", args.bootstrap),
                  "auroc": {"macro": float(np.mean(known)) if known else None, "per_class": areas}}
        payload["results"][spec] = result | {"predictions": found}
        print(f"[cnn] {spec}: images={len(rows)} macroF1={result['strict']['exact_classes']['macro_f1']:.3f} "
              f"macroAUROC={result['auroc']['macro']:.3f}", flush=True)
    config["minutes"] = (time.time() - started) / 60
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{args.name}.json"
    path.write_text(json.dumps(payload, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"[cnn] wrote {path} ({config['minutes']:.1f} min)", flush=True)
    return payload


if __name__ == "__main__":
    main()
