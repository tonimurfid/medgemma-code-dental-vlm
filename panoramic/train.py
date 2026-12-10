#!/usr/bin/env python3
"""QLoRA fine-tuning of MedGemma 1.5 4B / MedGemma 2 E4B on PanoraDent multi-label findings.

GPU run (L4, through mlctl; needs explicit approval to spend compute units):
    python -m panoramic.train --model medgemma15 --run-name pano_mg15_s42
CPU pipeline test with a tiny random model of the same architecture (free):
    python -m panoramic.train --model medgemma15 --tiny-random --max-steps 2 --run-name smoke

Checkpoints (adapter only) go to Drive every --save-steps; rerun with --resume after a
disconnect. W&B receives metrics only (WANDB_LOG_MODEL=false).
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from panoramic import data, modeling, prompting
from panoramic.labels import CLASSES

DRIVE = Path("/content/drive/MyDrive/ml-orchestrator")


def default_paths(run_name):
    if DRIVE.exists():
        return DRIVE / "datasets" / "panoramic_v1", DRIVE / "checkpoints" / run_name
    return Path("data/panoramic_v1"), Path("outputs") / run_name


def versions():
    import importlib.metadata as md

    found = {}
    for package in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "pillow", "numpy"):
        try:
            found[package] = md.version(package)
        except md.PackageNotFoundError:
            found[package] = None
    return found


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="medgemma15", help="medgemma15, medgemma2 or a Hub id")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--data-dir", type=Path, help="Folder with packaged zips (default: Drive)")
    parser.add_argument("--local-data", type=Path, default=Path("/content/pano_data"))
    parser.add_argument("--out", type=Path, help="Run folder (default: Drive checkpoints/<run-name>)")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--lora-vision", action="store_true", help="Also adapt the vision tower (ablation)")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--image-mode", choices=data.IMAGE_MODES, default="native")
    parser.add_argument("--image-tokens", type=int, help="MedGemma 2 visual token budget (70/140/280/560/1120)")
    parser.add_argument("--sampling", choices=("natural", "sqrt_inverse"), default="sqrt_inverse")
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--tiny-random", action="store_true",
                        help="Random tiny model with the real config/processor; CPU pipeline test only")
    args = parser.parse_args(argv)
    data_dir, out = default_paths(args.run_name)
    args.data_dir = args.data_dir or data_dir
    args.out = args.out or out
    args.model_id = modeling.resolve_model(args.model)
    return args


def main(argv=None):
    args = parse_args(argv)
    os.environ["WANDB_LOG_MODEL"] = "false"
    started = time.time()
    checkpoints = sorted(args.out.glob("checkpoint-*")) if args.out.exists() else []
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        raise SystemExit(f"{args.out} is not empty; pass --resume to continue it or choose a new --run-name")
    if args.resume and not checkpoints:
        print(f"[train] --resume given but no checkpoint in {args.out}; starting fresh", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    folder = data.materialize(args.data_dir, "panoradent", args.local_data)
    train_rows = data.load_rows(folder, ["train"])
    val_rows = data.load_rows(folder, ["val"])
    if args.limit_train:
        train_rows = train_rows[:args.limit_train]
    if args.limit_val:
        val_rows = val_rows[:args.limit_val]
    weights, sampling = data.sampling_weights(train_rows, args.sampling)
    print(f"[train] images train={len(train_rows)} val={len(val_rows)}; sampling={json.dumps(sampling)}", flush=True)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(args.seed)  # before LoRA initialisation
    processor = modeling.load_processor(args.model_id, args.image_tokens)
    processor.tokenizer.padding_side = "right"
    mode = "tiny" if args.tiny_random else "qlora"
    model, dtype = modeling.load_model(args.model_id, mode)
    if mode == "qlora":
        half = modeling.prepare_qlora(model)
        print(f"[train] frozen embedding parameters kept in {dtype}: {half:,}", flush=True)
    else:
        model.enable_input_require_grads()
    targets = modeling.lora_targets(model, args.lora_vision)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, bias="none",
                                             task_type="CAUSAL_LM", target_modules=targets))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[train] LoRA targets={len(targets)} trainable={trainable:,} ({100 * trainable / total:.3f}%)", flush=True)
    model.config.use_cache = False

    collator = modeling.Collator(processor, args.image_mode, args.max_tokens)
    probe = collator([train_rows[0]])
    print(f"[train] first example: {probe['input_ids'].shape[-1]} tokens, "
          f"{modeling.image_token_count(processor, probe)} image tokens, "
          f"target={prompting.answer(train_rows[0]['labels'])!r}", flush=True)

    use_wandb = args.wandb and bool(os.environ.get("WANDB_API_KEY"))
    if args.wandb and not use_wandb:
        print("[train] --wandb given but WANDB_API_KEY is not set; metrics stay local", flush=True)
    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", "ml-orchestrator")
    on_cpu = not torch.cuda.is_available()
    config = TrainingArguments(
        output_dir=str(args.out), run_name=args.run_name, per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_steps=0.03, weight_decay=0.0,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=dtype == torch.bfloat16, use_cpu=on_cpu,
        logging_steps=1 if args.max_steps > 0 else 10,
        eval_strategy="steps", eval_steps=args.save_steps, save_strategy="steps", save_steps=args.save_steps,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, remove_unused_columns=False, report_to=["wandb"] if use_wandb else [],
        seed=args.seed, data_seed=args.seed, dataloader_num_workers=0,
    )

    class WeightedTrainer(Trainer):
        def _get_train_sampler(self, *unused, **unused_kwargs):
            from torch.utils.data import WeightedRandomSampler

            generator = torch.Generator().manual_seed(args.seed)
            return WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True, generator=generator)

    trainer_class = Trainer if args.sampling == "natural" else WeightedTrainer
    trainer = trainer_class(model=model, args=config, train_dataset=train_rows, eval_dataset=val_rows,
                              data_collator=collator)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    run_config = {
        "task": "panoramic_multilabel_set_generation", "prompt_version": prompting.PROMPT_VERSION,
        "classes": list(CLASSES), "model": args.model_id, "mode": mode, "image_mode": args.image_mode,
        "image_tokens": args.image_tokens, "rank": args.rank, "alpha": args.alpha, "lora_vision": args.lora_vision,
        "lr": args.lr, "epochs": args.epochs, "max_steps": args.max_steps, "grad_accum": args.grad_accum,
        "sampling": sampling, "seed": args.seed, "train_images": len(train_rows), "val_images": len(val_rows),
        "data_dir": str(args.data_dir), "versions": versions(), "python": platform.python_version(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "trainable_parameters": trainable,
    }
    (args.out / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    trainer.train(resume_from_checkpoint=True if (args.resume and checkpoints) else None)
    adapter = args.out / "adapter"
    trainer.save_model(str(adapter))
    processor.save_pretrained(str(adapter))
    result = {"best_checkpoint": trainer.state.best_model_checkpoint, "best_eval_loss": trainer.state.best_metric,
              "global_step": trainer.state.global_step, "minutes": (time.time() - started) / 60}
    if torch.cuda.is_available():
        result["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        result["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    (adapter / "run_config.json").write_text(json.dumps(run_config | {"result": result}, indent=2) + "\n",
                                             encoding="utf-8")
    print("[train] done " + json.dumps(result), flush=True)
    return adapter


if __name__ == "__main__":
    main()
