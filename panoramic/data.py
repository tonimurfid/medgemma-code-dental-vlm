"""Load packaged datasets, build model-ready images and train-only sampling weights."""

import json
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from panoramic.labels import CLASSES

IMAGE_MODES = ("native", "pad_square", "split_lr")


def materialize(data_dir: Path, name: str, local_root: Path) -> Path:
    """Copy one packaged zip from Drive to local disk once and extract it (Drive reads are slow)."""
    target = Path(local_root) / name
    marker = target / ".complete"
    if marker.exists():
        return target
    archive = Path(data_dir) / f"{name}.zip"
    if not archive.exists():
        raise FileNotFoundError(f"{archive} not found; run panoramic.prepare first")
    local_zip = Path(local_root) / f"{name}.zip"
    local_zip.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(archive, local_zip)
    root = Path(local_root).resolve()
    with zipfile.ZipFile(local_zip) as handle:
        for member in handle.namelist():
            if not (root / member).resolve().is_relative_to(root):
                raise ValueError(f"Unsafe path in {archive}: {member}")
        handle.extractall(root)
    local_zip.unlink()
    marker.write_text("ok\n")
    return target


def load_rows(dataset_dir: Path, splits=None):
    rows = [json.loads(line) for line in (Path(dataset_dir) / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["image_path"] = str(Path(dataset_dir) / row["image"])
        if any(c not in CLASSES for c in row["labels"]):
            raise ValueError(f"{row['image_id']}: unknown unified label")
    if splits:
        rows = [r for r in rows if r["source_split"] in set(splits)]
    if not rows:
        raise ValueError(f"No rows in {dataset_dir} for splits {splits}")
    return rows


def load_images(path, mode="native"):
    """Return the list of PIL images the model sees for one radiograph."""
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    if mode == "native":
        return [image]
    if mode == "pad_square":
        side = max(image.size)
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        return [canvas]
    if mode == "split_lr":
        half = image.width // 2
        # Patient's right side is on the viewer's left in a panoramic radiograph.
        return [image.crop((0, 0, half, image.height)), image.crop((half, 0, image.width, image.height))]
    raise ValueError(f"Unknown image mode {mode}; choose {IMAGE_MODES}")


def sampling_weights(rows, strategy="natural"):
    """Train-only weights; sqrt_inverse averages inverse-sqrt class frequency over positives."""
    if strategy not in {"natural", "sqrt_inverse"}:
        raise ValueError("Unknown sampling strategy")
    counts = Counter(c for r in rows for c in r["labels"])
    empty = sum(not r["labels"] for r in rows)
    if strategy == "natural":
        weights = [1.0] * len(rows)
    else:
        weights = [sum(counts[c] ** -0.5 for c in r["labels"]) / len(r["labels"]) if r["labels"]
                   else max(empty, 1) ** -0.5 for r in rows]
    total = sum(weights)
    report = {"strategy": strategy, "images_per_epoch": len(rows), "train_counts": dict(counts),
              "train_empty": empty,
              "expected_positive_fraction": {c: sum(w for r, w in zip(rows, weights) if c in r["labels"]) / total
                                             for c in CLASSES}}
    return weights, report


def shuffled_controls(rows, seed=42):
    """Derangement: every row gets another row's image (same dataset), labels unchanged."""
    if len(rows) < 2:
        raise ValueError("Need at least two rows for a shuffled-image control")
    order = list(range(len(rows)))
    rng = random.Random(seed)
    for _ in range(1000):
        rng.shuffle(order)
        if all(i != j and rows[i]["sha256_original"] != rows[j]["sha256_original"] for i, j in enumerate(order)):
            break
    else:
        raise ValueError("Could not build a derangement")
    return [dict(r, image_path=rows[j]["image_path"], control_donor=rows[j]["image_id"])
            for r, j in zip(rows, order)]
