#!/usr/bin/env python3
"""Zero-shot or adapter evaluation on PanoraDent test and the external panoramic sets.

    python -m panoramic.evaluate --model medgemma15 --name mg15_zero_shot
    python -m panoramic.evaluate --adapter /content/drive/MyDrive/ml-orchestrator/checkpoints/pano_mg15_s42/adapter

Only the classes a dataset annotates are scored (labels.scored_classes). Primary metrics
use exact mappings; approximate mappings are reported separately.
"""

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from panoramic import data, metrics, modeling, prompting
from panoramic.train import DRIVE

DEFAULT_SETS = ["panoradent:test", "mopg7:all", "dentalopg:all", "dentex:all"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="medgemma15, medgemma2 or Hub id (default: from adapter run_config)")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--name", help="Result name (default: adapter run name or <model>_zero_shot)")
    parser.add_argument("--sets", nargs="+", default=DEFAULT_SETS, help="dataset:split|all")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--local-data", type=Path, default=Path("/content/pano_data"))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--image-mode", choices=data.IMAGE_MODES)
    parser.add_argument("--image-tokens", type=int)
    parser.add_argument("--image-control", choices=("matched", "shuffled"), default="matched")
    parser.add_argument("--control-seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--limit", type=int, default=0, help="Per set; debugging only")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--keep-overlap", action="store_true",
                        help="Do not drop external images confirmed as near-duplicates of PanoraDent train/val")
    parser.add_argument("--tiny-random", action="store_true")
    args = parser.parse_args(argv)
    run = {}
    if args.adapter:
        run = json.loads((args.adapter / "run_config.json").read_text(encoding="utf-8"))
        if run.get("task") != "panoramic_multilabel_set_generation":
            raise SystemExit("Adapter is not from panoramic.train")
        if run.get("prompt_version") != prompting.PROMPT_VERSION:
            raise SystemExit("Adapter was trained with a different prompt version")
    args.model_id = modeling.resolve_model(args.model) if args.model else run.get("model")
    if not args.model_id:
        raise SystemExit("Give --model for a zero-shot run")
    if run and args.model_id != run["model"]:
        raise SystemExit(f"Adapter was trained on {run['model']}, not {args.model_id}")
    args.image_mode = args.image_mode or run.get("image_mode", "native")
    args.image_tokens = args.image_tokens if args.image_tokens is not None else run.get("image_tokens")
    args.tiny_random = args.tiny_random or run.get("mode") == "tiny"
    args.name = args.name or (args.adapter.parent.name if args.adapter else
                              args.model_id.split("/")[-1] + "_zero_shot")
    if args.image_control != "matched":
        args.name += f"_{args.image_control}"
    drive = DRIVE.exists()
    args.data_dir = args.data_dir or (DRIVE / "datasets" / "panoramic_v1" if drive else Path("data/panoramic_v1"))
    args.out_dir = args.out_dir or (DRIVE / "results" / "panoramic" if drive else Path("outputs/results"))
    args.run = run
    return args


def overlap_exclusions(data_dir, dataset):
    path = Path(data_dir) / "overlap_report.json"
    if not path.exists() or dataset == "panoradent":
        return set()
    report = json.loads(path.read_text(encoding="utf-8")).get(dataset, {})
    return {p["external"] for p in report.get("confirmed_pairs", []) if p["panoradent_split"] in ("train", "val")}


def main(argv=None):
    args = parse_args(argv)
    import torch

    processor = modeling.load_processor(args.model_id, args.image_tokens)
    model, _ = modeling.load_model(args.model_id, "tiny" if args.tiny_random else "bf16")
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    device = next(model.parameters()).device
    payload = {"name": args.name, "model": args.model_id, "adapter": str(args.adapter) if args.adapter else None,
               "prompt_version": prompting.PROMPT_VERSION, "image_mode": args.image_mode,
               "image_tokens": args.image_tokens, "image_control": args.image_control,
               "partial_debug_run": bool(args.limit), "tiny_random": args.tiny_random, "results": {}}
    for spec in args.sets:
        name, _, split = spec.partition(":")
        folder = data.materialize(args.data_dir, name, args.local_data)
        rows = data.load_rows(folder, None if split in ("", "all") else [split])
        excluded = set() if args.keep_overlap else overlap_exclusions(args.data_dir, name)
        if excluded:
            print(f"[eval] {spec}: dropping {len(excluded & {r['image_id'] for r in rows})} images that "
                  "near-duplicate PanoraDent train/val", flush=True)
            rows = [r for r in rows if r["image_id"] not in excluded]
        if args.limit:
            rows = rows[:args.limit]
        shown = data.shuffled_controls(rows, args.control_seed) if args.image_control == "shuffled" else rows
        started, records = time.time(), []
        for number, (row, image_row) in enumerate(zip(rows, shown), 1):
            inputs = modeling.encode_prompt(processor, image_row, args.image_mode).to(device)
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            raw = processor.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            records.append({"image_id": row["image_id"], "source_split": row["source_split"], "site": row["site"],
                            "true": row["labels"], "raw": raw, "prediction": prompting.parse(raw),
                            "prediction_lenient": prompting.parse_lenient(raw),
                            **({"image_donor": image_row["control_donor"]} if args.image_control == "shuffled" else {})})
            if number % 50 == 0:
                print(f"[eval] {spec}: {number}/{len(rows)} ({(time.time() - started) / number:.2f}s/image)", flush=True)
        result = {"overlap_excluded": len(excluded), "strict": metrics.report(records, name, "prediction", args.bootstrap),
                  "lenient": metrics.report(records, name, "prediction_lenient", args.bootstrap),
                  "seconds_per_image": (time.time() - started) / len(rows)}
        payload["results"][spec] = result | {"predictions": records}
        exact = result["strict"]["exact_classes"]
        print(f"[eval] {spec}: images={len(rows)} macroF1={exact['macro_f1']:.3f} "
              f"microF1={exact['micro_f1']:.3f} invalid={exact['invalid_rate']:.3f} "
              f"lenient macroF1={result['lenient']['exact_classes']['macro_f1']:.3f}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{args.name}.json"
    path.write_text(json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"[eval] wrote {path}", flush=True)
    return payload


if __name__ == "__main__":
    main()
