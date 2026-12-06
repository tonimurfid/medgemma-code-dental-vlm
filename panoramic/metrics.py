"""Multi-label metrics restricted to the classes each dataset actually annotates (NumPy only)."""

import numpy as np

from panoramic import labels as L


def matrices(records, classes, field="prediction"):
    y = np.array([[c in r["true"] for c in classes] for r in records], dtype=bool)
    valid = np.array([r[field] is not None for r in records], dtype=bool)
    # An invalid answer predicts nothing: it cannot earn true positives.
    p = np.array([[c in (r[field] or []) for c in classes] for r in records], dtype=bool)
    return y, p, valid


def scores(y, p, valid):
    tp = (y & p).sum(0)
    fp = (~y & p).sum(0)
    fn = (y & ~p).sum(0)
    tn = (~y & ~p).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        recall = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        specificity = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
    positives = y.sum(0)
    # Macro F1 only over classes with at least one positive image in this sample.
    present = positives > 0
    macro = float(np.nanmean(f1[present])) if present.any() else float("nan")
    denom = 2 * tp.sum() + fp.sum() + fn.sum()
    return {"macro_f1": macro, "micro_f1": float(2 * tp.sum() / denom) if denom else float("nan"),
            "exact_match": float(((y == p).all(1) & valid).mean()),
            "invalid_rate": float((~valid).mean()),
            "f1": f1, "precision": precision, "recall": recall, "specificity": specificity,
            "positives": positives, "predicted": p.sum(0)}


def bootstrap(y, p, valid, draws=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    values = {"macro_f1": [], "micro_f1": []}
    for _ in range(draws):
        index = rng.integers(0, n, n)
        s = scores(y[index], p[index], valid[index])
        for key in values:
            values[key].append(s[key])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in values.items()}


def report(records, dataset, field="prediction", draws=1000, seed=42):
    out = {"images": len(records)}
    for tier, approximate in (("exact_classes", False), ("with_approximate_classes", True)):
        classes = L.scored_classes(dataset, include_approximate=approximate)
        if tier == "with_approximate_classes" and classes == L.scored_classes(dataset):
            out[tier] = "same as exact_classes"
            continue
        y, p, valid = matrices(records, classes, field)
        s = scores(y, p, valid)
        out[tier] = {
            "classes": classes,
            "macro_f1": s["macro_f1"], "micro_f1": s["micro_f1"],
            "exact_match_over_scored_classes": s["exact_match"], "invalid_rate": s["invalid_rate"],
            "per_class": {c: {k: (None if np.isnan(s[k][i]) else float(s[k][i])) for k in
                              ("f1", "precision", "recall", "specificity")} | {
                              "positives": int(s["positives"][i]), "predicted": int(s["predicted"][i])}
                          for i, c in enumerate(classes)},
            "bootstrap_95ci_images": bootstrap(y, p, valid, draws, seed) if draws and len(records) > 1 else None,
        }
    return out
