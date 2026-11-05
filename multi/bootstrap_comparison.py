#!/usr/bin/env python3
"""Paired patient-cluster bootstrap of saved visit-level predictions; CPU only."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from visit_multilabel import CLASSES


def index_records(rows):
    index = {}
    for row in rows:
        key = row["checkup_id"]
        if key in index:
            raise ValueError("Duplicate checkup in prediction file")
        if any(c not in CLASSES for c in row["true"]):
            raise ValueError("Unknown true label")
        pred = row["prediction"]
        if pred is not None and (not isinstance(pred, list) or any(c not in CLASSES for c in pred)):
            raise ValueError("Invalid prediction representation")
        index[key] = row
    return index


def row_stats(row):
    y = np.array([c in row["true"] for c in CLASSES], dtype=bool)
    pred = row["prediction"]
    p = np.array([c in (pred or []) for c in CLASSES], dtype=bool)
    return np.concatenate([y & p, ~y & p, y & ~p,
                           [pred is not None and np.array_equal(y, p), 1, pred is None]]).astype(float)


def scores(stats):
    n = len(CLASSES)
    tp, fp, fn = stats[:n], stats[n:2*n], stats[2*n:3*n]
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(n), where=denominator > 0)
    return np.array([f1.mean(), 2 * tp.sum() / denominator.sum() if denominator.sum() else 0,
                     stats[3*n] / stats[3*n+1], stats[3*n+2] / stats[3*n+1]])


def paired_comparison(reference, candidate, draws=2000, seed=42):
    a, b = index_records(reference), index_records(candidate)
    if not a or a.keys() != b.keys():
        raise ValueError("Prediction files must contain the exact same non-empty visit set")
    grouped = defaultdict(list)
    for key in a:
        if a[key]["patient_id"] != b[key]["patient_id"] or set(a[key]["true"]) != set(b[key]["true"]):
            raise ValueError("Patient or ground-truth mismatch; cannot compare these manifests")
        grouped[a[key]["patient_id"]].append(key)
    if len(grouped) < 2:
        raise ValueError("At least two patient clusters required")
    keys = sorted(grouped, key=str)
    sa = np.stack([sum((row_stats(a[k]) for k in grouped[p])) for p in keys])
    sb = np.stack([sum((row_stats(b[k]) for k in grouped[p])) for p in keys])
    point_a, point_b = scores(sa.sum(axis=0)), scores(sb.sum(axis=0))
    samples_a, samples_b = [], []
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        selected = rng.integers(0, len(keys), size=len(keys))
        samples_a.append(scores(sa[selected].sum(axis=0)))
        samples_b.append(scores(sb[selected].sum(axis=0)))
    samples_a, samples_b = np.array(samples_a), np.array(samples_b)
    result = {}
    for i, name in enumerate(("macro_f1", "micro_f1", "exact_set_accuracy", "invalid_rate")):
        result[name] = {"reference": float(point_a[i]), "candidate": float(point_b[i]),
                        "candidate_minus_reference": float(point_b[i] - point_a[i]),
                        "reference_percentile95": np.quantile(samples_a[:, i], [.025, .975]).tolist(),
                        "candidate_percentile95": np.quantile(samples_b[:, i], [.025, .975]).tolist(),
                        "paired_delta_percentile95": np.quantile(samples_b[:, i] - samples_a[:, i], [.025, .975]).tolist()}
    return {"visits": len(a), "patients": len(keys), "draws": draws, "seed": seed,
            "resampling_unit": "patient; all visits retained each time a patient is drawn",
            "estimand": "visit-weighted metrics; fixed six classes; absent-class F1 is zero",
            "limitations": "exploratory reused validation; fixed trained models; does not measure training-seed variability",
            "metrics": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out.resolve() in {args.reference.resolve(), args.candidate.resolve()}:
        parser.error("Aggregate output must not overwrite either prediction source")
    if args.draws < 100:
        parser.error("Use at least 100 bootstrap draws")
    a, b = [json.loads(p.read_text(encoding="utf-8")) for p in (args.reference, args.candidate)]
    if a.get("split") != "val" or b.get("split") != "val" or a.get("partial_debug_run") or b.get("partial_debug_run"):
        parser.error("Use complete validation predictions only")
    result = paired_comparison(a["predictions"], b["predictions"], args.draws, args.seed)
    result.update(reference=str(args.reference), candidate=str(args.candidate))
    result["source_sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for name, path in (("reference", args.reference), ("candidate", args.candidate))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
