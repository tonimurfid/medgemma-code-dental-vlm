"""Dataset contract and leakage-safe patient splitting (standard library only)."""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("Caries", "Gingivitis", "Malocclusion", "Pulpitis", "Tooth Loss", "Tooth Structure Loss")
SPLITS = ("train", "val", "test")
PROVENANCE = ("image_expert_verified", "visit_label_weak")
CLASS_RULES = ("single_confirmed_anomaly", "expert_primary_label")
QUESTION = "Which single dental anomaly is present? Reply with exactly one of: " + ", ".join(LABELS) + "."


def read_records(csv_path: Path, image_root: Path):
    root = image_root.resolve(strict=True)
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"patient_id", "record_id", "image", "label", "label_provenance", "annotation_reference",
                    "class_rule", "candidate_images"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV requires {sorted(required)}")
        rows = []
        seen_paths = {}
        record_labels = {}
        for line, row in enumerate(reader, start=2):
            patient = row["patient_id"].strip()
            image = row["image"].strip()
            label = row["label"].strip()
            provenance = row["label_provenance"].strip()
            reference = row["annotation_reference"].strip()
            class_rule = row["class_rule"].strip()
            candidates = [item.strip() for item in row["candidate_images"].split("|") if item.strip()]
            if not patient or not image or label not in LABELS:
                raise ValueError(f"Invalid patient/image/label at line {line}")
            if provenance not in PROVENANCE:
                raise ValueError(f"Invalid label_provenance at line {line}; choose {PROVENANCE}")
            if not reference:
                raise ValueError(f"Label provenance needs annotation_reference at line {line}")
            if provenance == "image_expert_verified" and class_rule not in CLASS_RULES:
                raise ValueError(f"Image label needs class_rule {CLASS_RULES} at line {line}")
            if provenance == "visit_label_weak" and (not candidates or image != sorted(set(candidates))[0]):
                raise ValueError(f"Weak visit row requires lexicographically first candidate image at line {line}")
            if provenance == "visit_label_weak":
                for candidate in candidates:
                    candidate_path = (root / candidate).resolve()
                    if not candidate_path.is_relative_to(root) or not candidate_path.is_file():
                        raise ValueError(f"Candidate image missing/outside image root at line {line}: {candidate}")
            path = (root / image).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Image missing or outside image root at line {line}: {image}")
            key = str(path)
            if key in seen_paths:
                raise ValueError(f"Duplicate image at line {line}; previous line {seen_paths[key]}")
            seen_paths[key] = line
            record = row["record_id"].strip()
            if not record:
                raise ValueError(f"Stable record_id/checkup_id required at line {line}")
            if record in record_labels and record_labels[record] != (patient, label):
                raise ValueError(f"Conflicting patient or label for record {record}")
            record_labels[record] = (patient, label)
            split = (row.get("split") or "").strip().lower()
            if split and split not in SPLITS:
                raise ValueError(f"Invalid split at line {line}: {split}")
            rows.append({"patient_id": patient, "record_id": record, "image": image,
                         "label": label, "label_provenance": provenance,
                         "annotation_reference": reference, "class_rule": class_rule,
                         "candidate_images": candidates,
                         "source": (row.get("source") or "").strip(), "split": split})
    if not rows:
        raise ValueError("CSV contains no examples")
    return rows


def assign_splits(rows, seed=42):
    assigned = [bool(r["split"]) for r in rows]
    if any(assigned) and not all(assigned):
        raise ValueError("Specify split for every row or for none")
    if all(assigned):
        groups = defaultdict(set)
        for row in rows:
            groups[row["patient_id"]].add(row["split"])
        leaks = [patient for patient, splits in groups.items() if len(splits) != 1]
        if leaks:
            raise ValueError(f"Patient leakage across splits: {leaks[:5]}")
        return rows
    patients = sorted({r["patient_id"] for r in rows})
    if len(patients) < 3:
        raise ValueError("Need at least three patients for automatic train/val/test split")
    random.Random(seed).shuffle(patients)
    n = len(patients)
    n_test = max(1, round(n * .15))
    n_val = max(1, round(n * .15))
    if n_test + n_val >= n:
        raise ValueError("Not enough patients")
    group = {p: ("test" if i < n_test else "val" if i < n_test + n_val else "train")
             for i, p in enumerate(patients)}
    for row in rows:
        row["split"] = group[row["patient_id"]]
    return rows


def write_manifests(rows, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split]
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in subset:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[split] = {"examples": len(subset), "patients": len({r["patient_id"] for r in subset}),
                          "labels": dict(Counter(r["label"] for r in subset)),
                          "provenance": dict(Counter(r["label_provenance"] for r in subset))}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_manifest(path: Path, image_root: Path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    root = image_root.resolve(strict=True)
    for row in rows:
        if row["label"] not in LABELS:
            raise ValueError("Unknown label in manifest")
        if row.get("label_provenance") not in PROVENANCE:
            raise ValueError("Unknown or missing label provenance in manifest")
        if not row.get("annotation_reference"):
            raise ValueError("Label provenance needs annotation_reference")
        if row["label_provenance"] == "image_expert_verified" and row.get("class_rule") not in CLASS_RULES:
            raise ValueError("Image-verified label needs documented single-label selection rule")
        if row["label_provenance"] == "visit_label_weak":
            for candidate in row.get("candidate_images", []):
                candidate_path = (root / candidate).resolve()
                if not candidate_path.is_relative_to(root) or not candidate_path.is_file():
                    raise ValueError(f"Candidate image missing/outside root: {candidate}")
        target = (root / row["image"]).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise ValueError(f"Image missing/outside root: {row['image']}")
    return rows


def require_image_verified(rows, allow_weak=False):
    if allow_weak:
        weak_records = set()
        for row in rows:
            if row.get("label_provenance") == "visit_label_weak":
                candidates = row.get("candidate_images", [])
                if not row.get("annotation_reference"):
                    raise ValueError("Weak visit label needs annotation_reference to the checkup note")
                if not candidates or row["image"] != sorted(set(candidates))[0]:
                    raise ValueError("Weak visit label needs deterministic candidate_images selection")
                if row["record_id"] in weak_records:
                    raise ValueError("Weak visit label permits only one image per checkup")
                weak_records.add(row["record_id"])
            elif (row.get("label_provenance") != "image_expert_verified" or
                  not row.get("annotation_reference") or row.get("class_rule") not in CLASS_RULES):
                raise ValueError("Unrecognized label provenance or missing image verification")
        return
    weak = sum(r.get("label_provenance") != "image_expert_verified" or
               not r.get("annotation_reference") or r.get("class_rule") not in CLASS_RULES
               for r in rows)
    if weak:
        raise ValueError(f"{weak} records lack expert-verified per-image label provenance; "
                         "COde visit-level labels alone do not establish image ground truth")


def audit_manifests(manifests: dict[str, list[dict]], image_root: Path, check_content=True):
    """Check IDs and exact duplicate images across splits before using a GPU.

    A shared patient or record between splits invalidates the holdout even when
    the corresponding image paths differ. Hashes detect identical image bytes
    saved under different paths; near duplicates require a separate review.
    """
    from PIL import Image, UnidentifiedImageError

    root = image_root.resolve(strict=True)
    seen_patients, seen_records, seen_paths, seen_hashes = {}, {}, {}, {}
    summary = {}
    for split, rows in manifests.items():
        labels = Counter()
        for row in rows:
            patient, record = row["patient_id"], row["record_id"]
            if not patient or not record:
                raise ValueError(f"Missing patient_id or record_id in {split}")
            for identifier, seen, description in (
                (patient, seen_patients, "Patient"), (record, seen_records, "Record")
            ):
                previous = seen.setdefault(identifier, split)
                if previous != split:
                    raise ValueError(f"{description} leakage across {previous}/{split}: {identifier}")
            path = (root / row["image"]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Missing/outside image root in {split}: {row['image']}")
            if path in seen_paths:
                raise ValueError(f"Repeated image path in {seen_paths[path]}/{split}: {row['image']}")
            seen_paths[path] = split
            if check_content:
                try:
                    with Image.open(path) as im:
                        im.verify()
                except (OSError, ValueError, UnidentifiedImageError) as exc:
                    raise ValueError(f"Unreadable image in {split}: {row['image']}") from exc
                # Streaming avoids copying full clinical images into memory.
                with path.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                if digest in seen_hashes:
                    raise ValueError(f"Identical image bytes in {seen_hashes[digest]}/{split}: {row['image']}")
                seen_hashes[digest] = split
            labels[row["label"]] += 1
        summary[split] = {"images": len(rows), "patients": len({r['patient_id'] for r in rows}),
                          "labels": dict(labels)}
    return summary
