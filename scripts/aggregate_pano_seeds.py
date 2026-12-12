#!/usr/bin/env python3
"""Aggregate panoramic fine-tuning results over seeds: mean ± sample SD of macro/micro-F1 per set per model.

Input: evaluation JSONs named <prefix>_s<seed>.json (as written by panoramic.evaluate to Drive
results/panoramic/), plus optional adapter run_config.json files for training metadata. Output contains
aggregate metrics only (no per-image predictions).

    python scripts/aggregate_pano_seeds.py --results DIR [--configs DIR] --out results/panoramic/pano_seeds_summary
"""

import argparse
import json
import statistics
from pathlib import Path

MODELS = {"pano_mg15": "MedGemma 1.5 4B (QLoRA)", "pano_mg2": "MedGemma 2 E4B (QLoRA, 280 image tokens)"}
SETS = ["panoradent:test", "mopg7:all", "dentalopg:all"]
SEEDS = [42, 43, 44]


def stats(values):
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else float("nan")
    return {"mean": mean, "sd": sd, "n": len(values), "min": min(values), "max": max(values)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--configs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    summary = {"description": "Fine-tuned adapters, strict scoring, exact classes; mean and sample SD over seeds",
               "seeds": SEEDS, "models": {}}
    for prefix, label in MODELS.items():
        per_seed, training = {}, {}
        for seed in SEEDS:
            payload = json.loads((args.results / f"{prefix}_s{seed}.json").read_text())
            per_seed[seed] = {}
            for spec in SETS:
                block = payload["results"][spec]["strict"]
                exact = block["exact_classes"]
                per_seed[seed][spec] = {"macro_f1": exact["macro_f1"], "micro_f1": exact["micro_f1"],
                                        "invalid_rate": exact["invalid_rate"], "images": block["images"]}
            if args.configs:
                path = args.configs / f"{prefix}_s{seed}" / "run_config.json"
                if path.exists():
                    config = json.loads(path.read_text())
                    result = config.get("result", {})
                    training[seed] = {"seed": config.get("seed"), "device": config.get("device"),
                                      "best_eval_loss": result.get("best_eval_loss"),
                                      "best_checkpoint": Path(result.get("best_checkpoint") or "").name or None,
                                      "minutes": result.get("minutes")}
        aggregate = {spec: {metric: stats([per_seed[s][spec][metric] for s in SEEDS])
                            for metric in ("macro_f1", "micro_f1")} for spec in SETS}
        summary["models"][prefix] = {"label": label, "per_seed": per_seed, "aggregate": aggregate,
                                     "training": training}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = ["# Panoramic QLoRA: seed variability (seeds 42, 43, 44)", "",
             "Aggregate metrics only; per-image predictions stay on Drive (`ml-orchestrator/results/panoramic/`).",
             "Fine-tuned adapters, strict scoring, exact classes. Mean ± sample SD over 3 seeds (min–max in brackets).",
             "Seed controls LoRA initialisation, the weighted training sampler and `data_seed`; every other setting",
             "is identical to the s42 runs (MG1.5: launcher `e0b60a3`; MG2: launcher `343dcf0`, 280 image tokens).", ""]
    for metric, title in (("macro_f1", "Macro-F1"), ("micro_f1", "Micro-F1")):
        lines += [f"## {title}", "", "| Set | " + " | ".join(MODELS[p] for p in MODELS) + " |",
                  "|---|" + "---|" * len(MODELS)]
        for spec in SETS:
            cells = []
            for prefix in MODELS:
                s = summary["models"][prefix]["aggregate"][spec][metric]
                cells.append(f"{s['mean']:.3f} ± {s['sd']:.3f} ({s['min']:.3f}–{s['max']:.3f})")
            lines.append(f"| {spec} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Per seed (macro-F1 / micro-F1)", "", "| Model | Seed | " + " | ".join(SETS) + " |",
              "|---|---|" + "---|" * len(SETS)]
    for prefix in MODELS:
        for seed in SEEDS:
            row = summary["models"][prefix]["per_seed"][seed]
            cells = [f"{row[spec]['macro_f1']:.3f} / {row[spec]['micro_f1']:.3f}" for spec in SETS]
            lines.append(f"| {prefix} | {seed} | " + " | ".join(cells) + " |")
    lines.append("")
    if any(summary["models"][p]["training"] for p in MODELS):
        lines += ["## Training", "", "| Model | Seed | GPU | Best eval loss | Best checkpoint | Minutes |",
                  "|---|---|---|---|---|---|"]
        for prefix in MODELS:
            for seed, t in sorted(summary["models"][prefix]["training"].items()):
                loss = f"{t['best_eval_loss']:.4f}" if t["best_eval_loss"] is not None else "n/a"
                mins = f"{t['minutes']:.1f}" if t["minutes"] is not None else "n/a"
                lines.append(f"| {prefix} | {seed} | {t['device']} | {loss} | {t['best_checkpoint']} | {mins} |")
        lines.append("")
    args.out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
