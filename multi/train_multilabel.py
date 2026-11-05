#!/usr/bin/env python3
"""QLoRA MedGemma on all usable COde visits with six-target set generation."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preflight_multilabel import check
from visit_multilabel import Collator, SUPERVISION_VERSION
from sampling import visit_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/multilabel"))
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/extracted"))
    parser.add_argument("--out", type=Path, default=Path("outputs/multilabel"))
    parser.add_argument("--model", default="google/medgemma-1.5-4b-it")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--answer-format", choices=("set", "binary"), default="set")
    parser.add_argument("--sampling", choices=("natural", "sqrt_inverse"), default="natural")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Output directory is non-empty; choose a fresh --out to protect prior checkpoints")
    if args.epochs <= 0 or args.max_tokens < 1:
        parser.error("Epochs and max tokens must be positive")
    rows = check(args.image_root.resolve(strict=True), args.manifest_dir)
    print("Visits/patients:", {s: (len(v), len({r["patient_id"] for r in v})) for s, v in rows.items()})

    weights, sampling_report = visit_weights(rows["train"], args.sampling)
    print("Sampling:", json.dumps(sampling_report), flush=True)

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed

    # Seed before model/LoRA initialization, not only during Trainer construction.
    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "right"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForImageTextToText.from_pretrained(args.model, quantization_config=quant,
                                                        torch_dtype=dtype, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    targets = [name for name, _ in model.named_modules() if "language_model" in name and name.endswith(suffixes)]
    if not targets:
        raise RuntimeError("No language-layer LoRA targets found")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                            bias="none", task_type="CAUSAL_LM", target_modules=targets))
    model.print_trainable_parameters()
    model.config.use_cache = False
    smoke = args.max_steps > 0
    config = TrainingArguments(
        output_dir=str(args.out), per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=8, num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, gradient_checkpointing=True, bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16, logging_steps=1 if smoke else 20,
        eval_strategy="no" if smoke else "epoch", save_strategy="no" if smoke else "epoch",
        save_total_limit=2, load_best_model_at_end=not smoke,
        metric_for_best_model="eval_loss" if not smoke else None,
        greater_is_better=False if not smoke else None,
        remove_unused_columns=False, report_to=[], seed=args.seed,
    )
    class SamplingTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            from torch.utils.data import WeightedRandomSampler
            dataset = self.train_dataset if train_dataset is None else train_dataset
            if self.args.world_size != 1 or len(dataset) != len(rows["train"]):
                raise ValueError("This sampler supports one GPU and an unchanged training manifest")
            generator = torch.Generator().manual_seed(args.seed)
            return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True,
                                         generator=generator)

    trainer_class = SamplingTrainer if args.sampling != "natural" else Trainer
    trainer = trainer_class(model=model, args=config, train_dataset=rows["train"],
                      eval_dataset=None if smoke else rows["val"],
                      data_collator=Collator(processor, args.image_root, args.max_tokens, args.answer_format))
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    print(f"Peak allocated GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"Peak reserved GPU memory: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
    trainer.save_model(str(args.out))
    processor.save_pretrained(str(args.out))
    (args.out / "research_scope.json").write_text(json.dumps({
        "task": "six_target_multilabel_set_generation", "scope": "visit_derived_weak_labels",
        "model": args.model, "manifest_dir": str(args.manifest_dir),
        "answer_format": args.answer_format,
        "supervision_version": SUPERVISION_VERSION,
        "sampling": sampling_report, "seed_before_initialization": True,
        "smoke_run": smoke, "seed": args.seed, "epochs": args.epochs,
        "best_checkpoint_selected_by": "validation_loss" if not smoke else None,
        "test_reused_after_prior_six_class_pilot": True,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
