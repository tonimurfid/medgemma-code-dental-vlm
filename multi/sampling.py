"""Train-only visit weights for a controlled multi-label sampling experiment."""

from collections import Counter


def visit_weights(rows, strategy="natural"):
    if strategy not in {"natural", "sqrt_inverse"}:
        raise ValueError("Unknown sampling strategy")
    if not rows:
        raise ValueError("Empty training data")
    counts = Counter(c for row in rows for c in set(row["labels"]))
    empty = sum(not row["labels"] for row in rows)
    if strategy == "natural":
        weights = [1.0] * len(rows)
    else:
        # Averaging prevents multiplying weight solely by number of diagnoses.
        weights = [sum(counts[c] ** -0.5 for c in set(r["labels"])) / len(set(r["labels"]))
                   if r["labels"] else empty ** -0.5 for r in rows]
    total = sum(weights)
    report = {"strategy": strategy, "visits_per_epoch": len(rows),
              "replacement": strategy != "natural", "counts_from_train_only": True,
              "formula": ("uniform visit weights" if strategy == "natural" else
                          "mean inverse sqrt positive-class counts; empty visits use inverse sqrt empty count"),
              "expected_empty_fraction": sum(w for r, w in zip(rows, weights) if not r["labels"]) / total,
              "expected_multi_fraction": sum(w for r, w in zip(rows, weights) if len(r["labels"]) > 1) / total,
              "expected_positive_fraction": {c: sum(w for r, w in zip(rows, weights) if c in r["labels"]) / total
                                             for c in sorted(counts)}}
    return weights, report
