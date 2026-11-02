"""Reproducible whole-visit image shuffling within view-count groups."""

import random
from collections import defaultdict


def shuffle_visit_images(rows, seed=42):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[len(row["images"])].append(index)
    rng = random.Random(seed)
    result = [dict(row) for row in rows]
    for count, indices in sorted(groups.items()):
        donors = indices.copy()
        for _ in range(2000):
            rng.shuffle(donors)
            if all(rows[i]["patient_id"] != rows[j]["patient_id"]
                   and not set(rows[i]["images"]) & set(rows[j]["images"])
                   for i, j in zip(indices, donors)):
                break
        else:
            raise ValueError(f"Cannot assign different-patient donors for {count}-view group; do not relax this silently")
        for i, j in zip(indices, donors):
            result[i]["images"] = list(rows[j]["images"])
    return result
