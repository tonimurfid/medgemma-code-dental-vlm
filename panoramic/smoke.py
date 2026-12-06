#!/usr/bin/env python3
"""Free CPU smoke test of the whole pipeline on a Colab CPU runtime (no paid GPU).

For each model: load the real gated processor and config, encode one real image per
dataset and image mode (token counts), then train a tiny *random* model of the same
architecture for a few steps with checkpointing, resume it, and run the evaluator on a
few images per set. Proves data -> processor -> masking -> Trainer -> checkpoint ->
resume -> generation -> parsing -> metrics. It does not measure model quality or VRAM.
"""

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from panoramic import data, evaluate, modeling, train
from panoramic.sources import DATASETS


def token_report(model_id, data_dir, local_data, image_tokens=None):
    processor = modeling.load_processor(model_id, image_tokens)
    report = {}
    for name in DATASETS:
        try:
            rows = data.load_rows(data.materialize(data_dir, name, local_data))
        except FileNotFoundError as error:
            report[name] = f"missing: {error}"
            continue
        row = next((r for r in rows if r["labels"]), rows[0])
        for mode in data.IMAGE_MODES:
            encoded = modeling.encode(processor, row, mode, max_tokens=10**6)
            report[f"{name}/{mode}"] = {"tokens": int(encoded["input_ids"].shape[-1]),
                                        "image_tokens": modeling.image_token_count(processor, encoded),
                                        "stored_size": row["stored_size"]}
    return report


def run(model, data_dir, local_data, work, image_tokens=None):
    model_id = modeling.resolve_model(model)
    summary = {"model": model_id}
    t0 = time.time()
    summary["tokens"] = token_report(model_id, data_dir, local_data, image_tokens)
    out = work / f"smoke_{model}"
    if out.exists():
        shutil.rmtree(out)
    common = ["--model", model, "--run-name", f"smoke_{model}", "--data-dir", str(data_dir),
              "--local-data", str(local_data), "--out", str(out), "--tiny-random", "--limit-train", "8",
              "--limit-val", "2", "--save-steps", "1", "--grad-accum", "1"]
    if image_tokens:
        common += ["--image-tokens", str(image_tokens)]
    train.main(common + ["--max-steps", "2"])
    first = sorted(p.name for p in out.glob("checkpoint-*"))
    adapter = train.main(common + ["--max-steps", "3", "--resume"])
    state = json.loads((adapter / "run_config.json").read_text())["result"]
    summary["checkpoints_after_first_run"] = first
    summary["resumed_to_step"] = state["global_step"]
    if state["global_step"] != 3:
        raise RuntimeError(f"Resume did not continue to step 3 (got {state['global_step']})")
    result = evaluate.main(["--adapter", str(adapter), "--data-dir", str(data_dir), "--local-data", str(local_data),
                            "--out-dir", str(work / "results"), "--limit", "3", "--bootstrap", "20",
                            "--sets", *[f"{n}:all" for n in DATASETS if (Path(data_dir) / f"{n}.zip").exists()]])
    summary["eval_sets"] = {k: v["strict"]["exact_classes"]["invalid_rate"] for k, v in result["results"].items()}
    summary["minutes"] = (time.time() - t0) / 60
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["medgemma15", "medgemma2"])
    parser.add_argument("--data-dir", type=Path, default=train.DRIVE / "datasets" / "panoramic_v1")
    parser.add_argument("--local-data", type=Path, default=Path("/content/pano_data"))
    parser.add_argument("--work", type=Path, default=Path("/content/pano_smoke"))
    parser.add_argument("--medgemma2-image-tokens", type=int, default=560)
    parser.add_argument("--report", type=Path, help="Also write the JSON report here (e.g. on Drive)")
    args = parser.parse_args(argv)
    report = {}
    for model in args.models:
        try:
            tokens = args.medgemma2_image_tokens if model == "medgemma2" else None
            report[model] = {"status": "passed", **run(model, args.data_dir, args.local_data, args.work, tokens)}
        except Exception as error:  # report every model; do not hide the failure
            traceback.print_exc()
            report[model] = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        print(f"[smoke] {model}: {report[model]['status']}", flush=True)
    text = json.dumps(report, indent=2, default=str)
    print("[smoke] report\n" + text, flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    if any(v["status"] != "passed" for v in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
