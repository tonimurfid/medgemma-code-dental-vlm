#!/usr/bin/env python3
"""Paper analysis of saved panoramic predictions (NumPy only, no GPU). Writes aggregates only.

Balanced accuracy and F1 with image-bootstrap 95% CIs, trivial baselines, paired MedGemma 1.5 vs 2
differences, fine-tuned vs zero-shot, and shuffled vs matched images on the same subset. Strict parsing,
exact-mapping classes. Every comparison resamples the same images for both arms. Seed-averaged CIs
resample images only: they describe the three trained models, not the variability of retraining.

    python scripts/analyze_panoramic.py --results DIR --out results/panoramic/paper_analysis
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panoramic import labels as L  # noqa: E402
from panoramic import metrics as M  # noqa: E402
from panoramic.cnn_baseline import auroc  # noqa: E402

SETS = ("panoradent:test", "mopg7:all", "dentalopg:all")
SEEDS = (42, 43, 44)
MODELS = {"mg15": "MedGemma 1.5 4B", "mg2": "MedGemma 2 E4B"}
CNN = "ResNet-50"
METRICS = ("balanced_accuracy", "macro_f1", "micro_f1")


def arrays(records, classes):
    y, p, _ = M.matrices(records, classes)
    return y, p


def resample_counts(n, draws, seed):
    """First row: the observed sample. Others: how often each image occurs in a bootstrap draw."""
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=draws)])


def measure(y, p, w):
    """Metrics for every weight row; per-class arrays have shape (rows, classes)."""
    tp, fp, fn, tn = (w @ m.astype(float) for m in (y & p, ~y & p, y & ~p, ~y & ~p))
    with np.errstate(divide="ignore", invalid="ignore"):
        recall, specificity = tp / (tp + fn), tn / (tn + fp)
        f1 = np.where(tp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
        balanced = (recall + specificity) / 2
        micro = 2 * tp.sum(1) / (2 * tp + fp + fn).sum(1)
    return {"balanced_accuracy": np.nanmean(balanced, 1), "macro_f1": np.nanmean(f1, 1), "micro_f1": micro,
            "class_balanced_accuracy": balanced, "class_f1": f1, "class_recall": recall,
            "class_specificity": specificity}


def interval(values):
    low, high = np.nanpercentile(values[1:], [2.5, 97.5])
    return {"estimate": float(values[0]), "ci95": [float(low), float(high)]}


def summarize(m, classes):
    return {k: interval(m[k]) for k in METRICS} | {"per_class": {
        c: {k: interval(m["class_" + k][:, i]) for k in ("balanced_accuracy", "f1", "recall", "specificity")}
        for i, c in enumerate(classes)}}


def mean_of(measures):
    return {k: np.mean([m[k] for m in measures], 0) for k in measures[0]}


def difference(a, b, classes):
    out = {k: interval(a[k] - b[k]) for k in METRICS}
    out["per_class_balanced_accuracy"] = {
        c: interval(a["class_balanced_accuracy"][:, i] - b["class_balanced_accuracy"][:, i])
        for i, c in enumerate(classes)}
    return out


def transfer(rows, seed):
    """External minus in-domain balanced accuracy over the same findings. The two image samples are
    independent, so the in-domain draws are permuted before subtracting."""
    home, *external = SETS
    order = np.random.default_rng(seed + 1).permutation(np.arange(1, len(rows[home])))
    base = np.concatenate([rows[home][:1], rows[home][order]])
    return {"balanced_accuracy": {spec: interval(v) for spec, v in rows.items()},
            "external_minus_in_domain": {spec: interval(rows[spec] - base) for spec in external}}


def trivial(y, rates):
    """Always 'present', and guessing each class at its PanoraDent training rate (expected values)."""
    prevalence, q = y.mean(0), np.array(rates)
    always, guess = 2 * prevalence / (1 + prevalence), 2 * prevalence * q / (prevalence + q)
    k = len(q)
    return {"always_present": {"balanced_accuracy": 0.5, "macro_f1": float(always.mean()),
                               "micro_f1": float(2 * prevalence.sum() / (k + prevalence.sum())),
                               "per_class_f1": always.tolist()},
            "guess_at_training_prevalence": {"balanced_accuracy": 0.5, "macro_f1": float(guess.mean()),
                                             "micro_f1": float(2 * (prevalence * q).sum() / (prevalence + q).sum()),
                                             "per_class_f1": guess.tolist()}}


def analyze(load, train_rates, draws=5000, seed=42, with_cnn=False):
    out = {"method": {"bootstrap_draws": draws, "bootstrap_seed": seed, "unit": "image", "parsing": "strict",
                      "classes": "exact mappings only", "train_seeds": list(SEEDS)}, "sets": {}, "shuffled_control": {}}
    tuned = {m: {s: load(f"pano_{m}_s{s}") for s in SEEDS} for m in MODELS}
    zero = {m: load(f"{m}_zero_shot") for m in MODELS}
    shared = [c for c in L.scored_classes("panoradent")
              if all(c in L.scored_classes(spec.split(":")[0]) for spec in SETS)]
    rows, shared_seeds, shared_zero = {}, {}, {}
    for spec in SETS:
        dataset = spec.split(":")[0]
        classes = L.scored_classes(dataset)
        reference = tuned["mg15"][42][spec]
        order = [r["image_id"] for r in reference]
        if len(set(order)) != len(order):
            raise ValueError(f"{spec}: image ids are not unique")
        w = resample_counts(len(order), draws, seed)
        y = arrays(reference, classes)[0]

        def run(records):
            by_id = {r["image_id"]: r for r in records}
            if set(by_id) != set(order):
                raise ValueError(f"{spec}: runs cover different images")
            truth, p = arrays([by_id[i] for i in order], classes)
            if not np.array_equal(truth, y):
                raise ValueError(f"{spec}: runs disagree on the reference labels")
            return measure(y, p, w)

        fits = {m: {s: run(tuned[m][s][spec]) for s in SEEDS} for m in MODELS}
        zeros = {m: run(zero[m][spec]) for m in MODELS}

        columns = [classes.index(c) for c in shared]

        def over_shared(m):
            return m["class_balanced_accuracy"][:, columns].mean(1)

        def keep_shared(name, average, seed_runs):
            rows.setdefault(name, {})[spec] = over_shared(average)
            shared_seeds.setdefault(name, {})[spec] = {s: float(over_shared(m)[0]) for s, m in seed_runs.items()}

        block = {"images": len(order), "classes": classes, "positives": y.sum(0).tolist(),
                 "baselines": trivial(y, [train_rates[c] for c in classes]), "models": {}}
        for m in MODELS:
            average = mean_of(list(fits[m].values()))
            keep_shared(MODELS[m], average, fits[m])
            shared_zero.setdefault(MODELS[m], {})[spec] = interval(over_shared(zeros[m]))
            block["models"][m] = {
                "seed_mean": summarize(average, classes),
                "seed_sd": {k: float(np.std([fits[m][s][k][0] for s in SEEDS], ddof=1)) for k in METRICS},
                "per_seed": {s: {k: interval(fits[m][s][k]) for k in METRICS} for s in SEEDS},
                "zero_shot": summarize(zeros[m], classes),
                "tuned_minus_zero_shot": difference(average, zeros[m], classes)}
        block["mg2_minus_mg15"] = {
            "seed_mean": difference(mean_of(list(fits["mg2"].values())), mean_of(list(fits["mg15"].values())), classes),
            "per_seed": {s: {k: interval(fits["mg2"][s][k] - fits["mg15"][s][k]) for k in METRICS} for s in SEEDS}}
        cnn = {s: load(f"cnn_resnet50_s{s}") for s in SEEDS} if with_cnn else {}
        if cnn:
            runs = {s: run(cnn[s][spec]) for s in SEEDS}
            average = mean_of(list(runs.values()))
            fixed = [run([dict(r, prediction=r["prediction_at_0.5"]) for r in cnn[s][spec]]) for s in SEEDS]
            keep_shared(CNN, average, runs)
            keep_shared(f"{CNN}, threshold 0.5", mean_of(fixed), dict(zip(SEEDS, fixed)))
            areas = np.array([[auroc([c in r["true"] for r in cnn[s][spec]],
                                     [r["probabilities"][c] for r in cnn[s][spec]]) for c in classes] for s in SEEDS])
            block["cnn"] = {
                "seed_mean": summarize(average, classes),
                "seed_mean_threshold_0.5": {k: interval(mean_of(fixed)[k]) for k in METRICS},
                "per_seed_threshold_0.5": {s: {k: interval(m[k]) for k in METRICS} for s, m in zip(SEEDS, fixed)},
                "seed_sd": {k: float(np.std([runs[s][k][0] for s in SEEDS], ddof=1)) for k in METRICS},
                "per_seed": {s: {k: interval(runs[s][k]) for k in METRICS} for s in SEEDS},
                "auroc": {"macro_mean": float(areas.mean()), "macro_seed_sd": float(areas.mean(1).std(ddof=1)),
                          "per_class_mean": dict(zip(classes, areas.mean(0).tolist()))},
                "medgemma_minus_cnn": {m: difference(mean_of(list(fits[m].values())), average, classes)
                                       for m in MODELS},
                "medgemma_minus_cnn_threshold_0.5": {
                    m: difference(mean_of(list(fits[m].values())), mean_of(fixed), classes) for m in MODELS}}
        out["sets"][spec] = block
    out["shared_findings"] = {"classes": shared, "models": {k: transfer(v, seed) for k, v in rows.items()}}
    out["shared_findings"] |= {"per_seed_balanced_accuracy": shared_seeds, "zero_shot_balanced_accuracy": shared_zero}
    out["shared_findings"]["in_domain_medgemma_minus_cnn"] = {
        f"{m} minus {c}": interval(rows[m][SETS[0]] - rows[c][SETS[0]])
        for m in MODELS.values() for c in rows if c.startswith(CNN)}
    for m in MODELS:
        for spec, shuffled in load(f"pano_{m}_s42_shuffled").items():
            dataset, _, split = spec.partition(":")
            source = next(v for k, v in tuned[m][42].items() if k.split(":")[0] == dataset)
            matched = {r["image_id"]: r for r in source if split == "all" or r["source_split"] == split}
            if set(matched) != {r["image_id"] for r in shuffled}:
                raise ValueError(f"{m} {spec}: shuffled and matched runs cover different images")
            classes = L.scored_classes(dataset)
            w = resample_counts(len(shuffled), draws, seed)
            y, p_shuffled = arrays(shuffled, classes)
            y2, p_matched = arrays([matched[r["image_id"]] for r in shuffled], classes)
            assert np.array_equal(y, y2)
            a, b = measure(y, p_matched, w), measure(y, p_shuffled, w)
            out["shuffled_control"].setdefault(spec, {
                "images": len(shuffled), "train_seed": 42,
                "always_present_macro_f1": trivial(y, [1.0] * len(classes))["always_present"]["macro_f1"]})[m] = {
                "matched": {k: interval(a[k]) for k in METRICS}, "shuffled": {k: interval(b[k]) for k in METRICS},
                "matched_minus_shuffled": difference(a, b, classes)}
    return out


def cell(v, sign=False):
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"{f.format(v['estimate'])} ({f.format(v['ci95'][0])} to {f.format(v['ci95'][1])})"


def markdown(out):
    lines = ["# Panoramic study: paper analysis", "",
             "Generated by `scripts/analyze_panoramic.py`; aggregates only. Strict parsing, exact-mapping classes. "
             f"95% CIs are percentile intervals from {out['method']['bootstrap_draws']} image-level bootstrap draws.",
             "Seed-mean CIs resample images with the three trained models held fixed; the seed SD is listed separately. "
             "Intervals are not adjusted for multiple comparisons. Images from one patient cannot be grouped where "
             "patient IDs are missing.", ""]
    for metric, title in zip(METRICS, ("Balanced accuracy (macro)", "Macro-F1", "Micro-F1")):
        lines += [f"## {title}", "", "| Set | Always present | Guess at training rate | Model | Zero-shot | "
                  "Fine-tuned, mean of 3 seeds | Seed SD |", "|---|---|---|---|---|---|---|"]
        for spec, b in out["sets"].items():
            for m, name in MODELS.items():
                r = b["models"][m]
                lines.append(f"| {spec} | {b['baselines']['always_present'][metric]:.3f} | "
                             f"{b['baselines']['guess_at_training_prevalence'][metric]:.3f} | {name} | "
                             f"{cell(r['zero_shot'][metric])} | {cell(r['seed_mean'][metric])} | {r['seed_sd'][metric]:.3f} |")
            if "cnn" in b:
                r = b["cnn"]
                lines.append(f"| {spec} | {b['baselines']['always_present'][metric]:.3f} | "
                             f"{b['baselines']['guess_at_training_prevalence'][metric]:.3f} | {CNN} | n/a | "
                             f"{cell(r['seed_mean'][metric])} | {r['seed_sd'][metric]:.3f} |")
        lines.append("")
    lines += ["## Paired difference, MedGemma 2 minus MedGemma 1.5 (fine-tuned)", "",
              "| Set | Runs | Balanced accuracy | Macro-F1 | Micro-F1 |", "|---|---|---|---|---|"]
    for spec, b in out["sets"].items():
        rows = [("mean of 3 seeds", b["mg2_minus_mg15"]["seed_mean"])]
        rows += [(f"seed {s}", v) for s, v in b["mg2_minus_mg15"]["per_seed"].items()]
        lines += [f"| {spec} | {n} | " + " | ".join(cell(v[k], True) for k in METRICS) + " |" for n, v in rows]
    if all("cnn" in b for b in out["sets"].values()):
        lines += ["", f"## Paired difference, fine-tuned MedGemma minus {CNN} (means of 3 seeds)", "",
                  "CNN thresholds were chosen per class on PanoraDent validation images; MedGemma has no tunable threshold. "
                  "The second balanced accuracy column uses a CNN threshold of 0.5 for every finding. The last two columns "
                  "describe the CNN alone.", "",
                  "| Set | Model | Balanced accuracy | Balanced accuracy, CNN at 0.5 | Macro-F1 | CNN balanced accuracy at 0.5 | CNN macro AUROC |",
                  "|---|---|---|---|---|---|---|"]
        for spec, b in out["sets"].items():
            for m, name in MODELS.items():
                d = b["cnn"]["medgemma_minus_cnn"][m]
                half = b["cnn"]["medgemma_minus_cnn_threshold_0.5"][m]
                lines.append(f"| {spec} | {name} | {cell(d['balanced_accuracy'], True)} | "
                             f"{cell(half['balanced_accuracy'], True)} | {cell(d['macro_f1'], True)}"
                             f" | {b['cnn']['seed_mean_threshold_0.5']['balanced_accuracy']['estimate']:.3f} | "
                             f"{b['cnn']['auroc']['macro_mean']:.3f} |")
    shared = out["shared_findings"]
    home, *external = SETS
    lines += ["", "## Same findings on every set: balanced accuracy and change from in-domain to external", "",
              f"Averaged over {', '.join(shared['classes'])} only, so the sets can be compared. Means of 3 seeds.", "",
              "| Model | " + " | ".join([home, *external, *(f"{s} minus {home}" for s in external)]) + " |",
              "|" + "---|" * (2 + 2 * len(external))]
    for name, r in shared["models"].items():
        lines.append(f"| {name} | " + " | ".join(
            [cell(r["balanced_accuracy"][s]) for s in SETS]
            + [cell(r["external_minus_in_domain"][s], True) for s in external]) + " |")
    if shared["in_domain_medgemma_minus_cnn"]:
        lines += ["", f"Paired differences on {home}, same findings:", ""]
        lines += [f"- {k}: {cell(v, True)}" for k, v in shared["in_domain_medgemma_minus_cnn"].items()]
    lines += ["", "## Per finding, fine-tuned (mean of 3 seeds)", "",
              "| Set | Finding | Positives | Model | Balanced accuracy | F1 | Always-present F1 | Recall | Specificity |",
              "|---|---|---|---|---|---|---|---|---|"]
    for spec, b in out["sets"].items():
        for i, c in enumerate(b["classes"]):
            for m, name in MODELS.items():
                r = b["models"][m]["seed_mean"]["per_class"][c]
                lines.append(f"| {spec} | {c} | {b['positives'][i]}/{b['images']} | {name} | "
                             f"{cell(r['balanced_accuracy'])} | {cell(r['f1'])} | "
                             f"{b['baselines']['always_present']['per_class_f1'][i]:.3f} | "
                             f"{r['recall']['estimate']:.3f} | {r['specificity']['estimate']:.3f} |")
            if "cnn" in b:
                r = b["cnn"]["seed_mean"]["per_class"][c]
                lines.append(f"| {spec} | {c} | {b['positives'][i]}/{b['images']} | {CNN} | "
                             f"{cell(r['balanced_accuracy'])} | {cell(r['f1'])} | "
                             f"{b['baselines']['always_present']['per_class_f1'][i]:.3f} | "
                             f"{r['recall']['estimate']:.3f} | {r['specificity']['estimate']:.3f} |")
    lines += ["", "## Shuffled-image control (seed 42, same images in both arms)", "",
              "| Set | Model | Metric | Matched | Shuffled | Matched minus shuffled |", "|---|---|---|---|---|---|"]
    for spec, b in out["shuffled_control"].items():
        for m, name in MODELS.items():
            for k in METRICS[:2]:
                lines.append(f"| {spec} (n={b['images']}) | {name} | {k} | {cell(b[m]['matched'][k])} | "
                             f"{cell(b[m]['shuffled'][k])} | {cell(b[m]['matched_minus_shuffled'][k], True)} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--train-summary", type=Path, required=True, help="panoradent.summary.json from prepare")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cnn", action="store_true", help="Include cnn_resnet50_s<seed>.json")
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    summary = json.loads(args.train_summary.read_text())
    n = summary["images_by_split"]["train"]
    rates = {c: v / n for c, v in summary["unified_label_counts_by_split"]["train"].items()}

    def load(name):
        payload = json.loads((args.results / f"{name}.json").read_text())
        return {spec: r["predictions"] for spec, r in payload["results"].items()}

    out = analyze(load, rates, args.draws, with_cnn=args.cnn)
    args.out.with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
    args.out.with_suffix(".md").write_text(markdown(out))


if __name__ == "__main__":
    main()
