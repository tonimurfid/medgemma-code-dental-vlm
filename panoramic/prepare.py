#!/usr/bin/env python3
"""Download, verify, convert and package the panoramic datasets for Colab training.

Runs on the Colab VM (CPU is enough). Raw archives stay on the VM's local disk
(``--work``); only compact per-dataset zips (re-encoded JPEG + manifest) are written to
``--out``, normally on the mounted Drive. Nothing is written to the controlling laptop.

    python -m panoramic.prepare --out /content/drive/MyDrive/ml-orchestrator/datasets/panoramic_v1
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from panoramic import fetch, labels
from panoramic.readers import READERS
from panoramic.sources import DATASETS, SOURCES

FORMAT_VERSION = 1
# DENTEX ships quadrant-only and enumeration-only subsets; only the diagnosis subset is used.
EXTRACT_FILTER = {"dentex": lambda name: "quadrant_enumeration_disease" in name.casefold()}


def log(message):
    print(message, flush=True)


def dhash(image, size=8):
    """64-bit difference hash for near-duplicate screening across datasets."""
    small = image.convert("L").resize((size + 1, size))
    pixels = list(small.tobytes())
    bits = 0
    for row in range(size):
        for col in range(size):
            bits = (bits << 1) | (pixels[row * (size + 1) + col] > pixels[row * (size + 1) + col + 1])
    return f"{bits:016x}"


def safe_extract(archive, target, keep=None):
    target = Path(target)
    root = target.resolve()
    with zipfile.ZipFile(archive) as handle:
        members = [m for m in handle.infolist() if keep is None or keep(m.filename)]
        if not members:
            raise ValueError(f"{archive}: no members selected for extraction")
        for member in members:
            destination = (target / member.filename).resolve()
            if not destination.is_relative_to(root):
                raise ValueError(f"Unsafe path in archive: {member.filename}")
        for member in members:
            handle.extract(member, target)
    # Some Mendeley archives nest a second zip; unpack one level if that is all there is.
    inner = [p for p in target.rglob("*.zip")]
    files = [p for p in target.rglob("*") if p.is_file() and p not in inner]
    if inner and not files:
        for nested in inner:
            safe_extract(nested, nested.parent / nested.stem)  # filter applied to the outer archive
            nested.unlink()
    return len(members)


def obtain(name, work, keep_archive):
    spec = SOURCES[name]
    archive = Path(work) / "archives" / spec["filename"]
    md5 = None
    if spec.get("zenodo_api"):
        md5, size = fetch.zenodo_md5(spec["zenodo_api"], spec["filename"])
        spec = dict(spec, size=size)
    fetch.download(spec["url"], archive, spec["size"], log=log)
    log(f"[{name}] verifying checksum ...")
    checks = fetch.verify(archive, spec["sha256"], md5)
    extracted = Path(work) / "extracted" / name
    if extracted.exists():
        shutil.rmtree(extracted)
    count = safe_extract(archive, extracted, EXTRACT_FILTER.get(name))
    log(f"[{name}] extracted {count} archive members")
    if not keep_archive:
        archive.unlink()
    return extracted, dict(checks, url=spec["url"], size=archive.stat().st_size if archive.exists() else spec["size"])


def convert(name, extracted, staging, max_side, quality):
    from PIL import Image

    records, vocabulary, notes = READERS[name](extracted)
    vocab_report = labels.check_vocabulary(name, vocabulary)
    images_dir = staging / name / "images"
    images_dir.mkdir(parents=True)
    rows, seen = [], {}
    for record in sorted(records, key=lambda r: (r["source_split"], r["source_id"])):
        names = list(record["counts"])
        unified = labels.unify(name, names)
        negative = any(labels.norm(n) in {labels.norm(x) for x in labels.MAPPINGS[name]["negative"]}
                       for n in names)
        raw = record["path"].read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        duplicate_of = seen.get(sha)
        seen.setdefault(sha, record["source_id"])
        with Image.open(record["path"]) as image:
            image.load()
            width, height = image.size
            gray = image.convert("L")
        if max(width, height) > max_side:
            gray.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        image_id = f"{name}_{record['source_split']}_{record['source_id']}"
        relative = f"images/{image_id}.jpg"
        gray.save(staging / name / relative, "JPEG", quality=quality, optimize=True)
        rows.append({
            "dataset": name, "image_id": image_id, "image": relative,
            "source_id": record["source_id"], "source_split": record["source_split"],
            "role": SOURCES[name]["role"], "labels": unified, "negative_label": negative,
            "source_counts": record["counts"], "site": record.get("site"),
            # No dataset ships patient IDs; MOPG-7 states one radiograph per patient.
            "patient_id": image_id, "original_size": [width, height],
            "stored_size": list(gray.size), "sha256_original": sha, "dhash": dhash(gray),
            "identical_bytes_as": duplicate_of,
            **({"original_stem": record["original_stem"]} if "original_stem" in record else {}),
        })
    return rows, vocab_report, notes, sorted(vocabulary)


def summarize(name, rows, vocab_report, notes, vocabulary, provenance):
    by_split = Counter(r["source_split"] for r in rows)
    label_counts = {s: dict(Counter(c for r in rows if r["source_split"] == s for c in r["labels"]))
                    for s in sorted(by_split)}
    dhash_groups = Counter(r["dhash"] for r in rows)
    split_of = {}
    for r in rows:
        split_of.setdefault(r["dhash"], set()).add(r["source_split"])
    return {
        "format_version": FORMAT_VERSION, "dataset": name, "source": {
            k: SOURCES[name][k] for k in ("title", "doi", "license", "role")},
        "download": provenance, "images": len(rows), "images_by_split": dict(by_split),
        "empty_label_images": sum(not r["labels"] for r in rows),
        "negative_label_images": sum(r["negative_label"] for r in rows),
        "unified_label_counts_by_split": label_counts,
        "scored_classes_exact": labels.scored_classes(name),
        "scored_classes_with_approximate": labels.scored_classes(name, include_approximate=True),
        "source_vocabulary": vocabulary, "vocabulary_check": vocab_report,
        "sites": dict(Counter(str(r["site"]) for r in rows)),
        "identical_byte_duplicates": sum(r["identical_bytes_as"] is not None for r in rows),
        "identical_dhash_pairs": sum(n - 1 for n in dhash_groups.values() if n > 1),
        "identical_dhash_across_splits": sum(len(s) > 1 for s in split_of.values()),
        "notes": notes,
    }


ATTRIBUTION = """This archive is a derived, re-encoded copy of {title} ({doi}), licensed {license}.
Changes: images converted to 8-bit grayscale JPEG and downscaled to at most {max_side} px on
the long side; box annotations reduced to image-level labels mapped to a unified scheme
(see panoramic/labels.py in medgemma-code-dental-vlm). Do not attempt re-identification.
"""


def package(name, staging, rows, summary, out_dir, max_side):
    folder = staging / name
    (folder / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (folder / "ATTRIBUTION.txt").write_text(ATTRIBUTION.format(max_side=max_side, **SOURCES[name]),
                                            encoding="utf-8")
    local_zip = staging / f"{name}.zip"
    with zipfile.ZipFile(local_zip, "w", zipfile.ZIP_STORED) as handle:  # JPEGs do not compress
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                handle.write(path, path.relative_to(staging))
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{name}.zip"
    shutil.copyfile(local_zip, out_dir / f"{name}.zip.tmp")
    (out_dir / f"{name}.zip.tmp").replace(final)
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return final


THUMB = (128, 64)
CONFIRM_R = 0.90


def thumbnail_vector(data):
    """Mean-centred, unit-norm 128x64 grayscale vector (aspect ratio ignored on purpose)."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        values = list(image.convert("L").resize(THUMB, Image.Resampling.BILINEAR).tobytes())
    mean = sum(values) / len(values)
    centred = [v - mean for v in values]
    norm = sum(v * v for v in centred) ** 0.5 or 1.0
    return [v / norm for v in centred]


def pearson(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross_dataset_overlap(out_dir, names, max_distance=4, confirm_r=CONFIRM_R):
    """Near-duplicates between PanoraDent and each external set.

    An 8x8 dHash is a weak discriminator for panoramic radiographs (they share one layout), so
    dHash pairs are only candidates; a pair is confirmed when the 128x64 thumbnails correlate
    at r >= confirm_r.
    """
    archives, rows = {}, {}
    for name in names:
        archives[name] = zipfile.ZipFile(out_dir / f"{name}.zip")
        rows[name] = [json.loads(x) for x in archives[name].read(f"{name}/manifest.jsonl").decode().splitlines()]
    report = {}
    train = rows.get("panoradent", [])
    cache = {}

    def vector(name, row):
        key = (name, row["image_id"])
        if key not in cache:
            cache[key] = thumbnail_vector(archives[name].read(f"{name}/{row['image']}"))
        return cache[key]

    for name, external in rows.items():
        if name == "panoradent" or not train:
            continue
        candidates, confirmed, all_r = 0, [], []
        for e in external:
            ev = int(e["dhash"], 16)
            for t in train:
                if bin(ev ^ int(t["dhash"], 16)).count("1") <= max_distance:
                    candidates += 1
                    r = pearson(vector(name, e), vector("panoradent", t))
                    all_r.append(r)
                    if r >= confirm_r:
                        confirmed.append({"external": e["image_id"], "panoradent_image": t["image_id"],
                                          "panoradent_split": t["source_split"], "r": round(r, 4)})
        report[name] = {"dhash_hamming_max": max_distance, "dhash_candidates": candidates,
                        "candidate_r_top10": [round(x, 4) for x in sorted(all_r, reverse=True)[:10]],
                        "candidate_r_median": round(sorted(all_r)[len(all_r) // 2], 4) if all_r else None,
                        "confirmed_r_min": confirm_r, "confirmed_count": len(confirmed),
                        "confirmed_external_images": len({c["external"] for c in confirmed}),
                        "confirmed_pairs": confirmed[:500]}
    for handle in archives.values():
        handle.close()
    (out_dir / "overlap_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--out", type=Path, required=True, help="Folder for packaged zips (Drive)")
    parser.add_argument("--work", type=Path, default=Path("/content/pano_work"))
    parser.add_argument("--max-side", type=int, default=2048)
    parser.add_argument("--quality", type=int, default=92)
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--rclone-dest", help="Upload each finished zip/summary to this rclone folder at once "
                                              "(e.g. gdrive:ml-orchestrator/datasets/panoramic_v1)")
    parser.add_argument("--from-extracted", type=Path,
                        help="Skip download: folder with one already-extracted subfolder per dataset (tests)")
    args = parser.parse_args(argv)

    results = {}
    for name in args.datasets:
        final = args.out / f"{name}.zip"
        if final.exists() and not args.overwrite:
            log(f"[{name}] {final} exists; skipping (use --overwrite to rebuild)")
            results[name] = "skipped_existing"
            continue
        started = time.time()
        if args.from_extracted:
            extracted, provenance = args.from_extracted / name, {"source": "local extracted folder"}
        else:
            try:
                extracted, provenance = obtain(name, args.work, args.keep_archives)
            except (RuntimeError, OSError) as error:  # source outage: continue with the other datasets
                log(f"[{name}] download failed, skipped: {error}")
                results[name] = f"download_failed: {error}"
                continue
        staging = args.work / "staging"
        if (staging / name).exists():
            shutil.rmtree(staging / name)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            rows, vocab_report, notes, vocabulary = convert(name, extracted, staging, args.max_side, args.quality)
        except (labels.UnmappedClassError, ValueError) as error:  # one dataset's label problem must not lose the others
            log(f"[{name}] conversion failed, skipped: {type(error).__name__}: {error}")
            results[name] = f"conversion_failed: {error}"
            shutil.rmtree(staging / name, ignore_errors=True)
            continue
        summary = summarize(name, rows, vocab_report, notes, vocabulary, provenance)
        package(name, staging, rows, summary, args.out, args.max_side)
        if args.rclone_dest:
            for artifact in (f"{name}.zip", f"{name}.summary.json"):
                fetch.rclone_copyto(args.out / artifact, f"{args.rclone_dest.rstrip('/')}/{artifact}", log=log)
            log(f"[{name}] uploaded to {args.rclone_dest}")
        if not args.from_extracted:
            shutil.rmtree(extracted)
        shutil.rmtree(staging / name)
        (staging / f"{name}.zip").unlink()
        log(f"[{name}] {len(rows)} images -> {final} ({final.stat().st_size / 2**20:.0f} MiB, "
            f"{time.time() - started:.0f}s)")
        log(json.dumps({k: summary[k] for k in ("images_by_split", "unified_label_counts_by_split",
                                                 "empty_label_images", "vocabulary_check", "sites",
                                                 "identical_dhash_across_splits")}, indent=1))
        results[name] = "built"
    present = [n for n in DATASETS if (args.out / f"{n}.zip").exists()]
    if "panoradent" in present and len(present) > 1:
        report = cross_dataset_overlap(args.out, present)
        log("[overlap] vs PanoraDent: " + json.dumps({k: {"candidates": v["dhash_candidates"],
                                                         "confirmed_images": v["confirmed_external_images"]}
                                                     for k, v in report.items()}))
        if args.rclone_dest:
            fetch.rclone_copyto(args.out / "overlap_report.json", f"{args.rclone_dest.rstrip('/')}/overlap_report.json", log=log)
    log("[done] " + json.dumps(results))
    failed = [n for n, r in results.items() if str(r).startswith(("download_failed", "conversion_failed"))]
    if failed:
        raise SystemExit(f"Failed datasets: {failed}; fix and rerun (finished datasets are skipped)")
    return results


if __name__ == "__main__":
    main()
