"""Experimental visit-level MedGemma QLoRA training on six COde classes.

Run preflight_six_class.py --processor first. Outputs are adapters, not clinical tools.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from codevlm.visit_model import VisitCollator
from preflight_six_class import check_splits, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/six_class"))
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/extracted"))
    parser.add_argument("--out", type=Path, default=Path("outputs/six_class"))
    parser.add_argument("--model", default="google/medgemma-1.5-4b-it")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=-1,
                        help="Use 2 for a GPU smoke test; -1 uses epochs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = check_splits(args.image_root.resolve(strict=True), args.manifest_dir)
    print("Manifest:", json.dumps(summary))
    train = load(args.manifest_dir / "train.jsonl")
    val = load(args.manifest_dir / "val.jsonl")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA needs a CUDA GPU")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(args.model)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "right"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForImageTextToText.from_pretrained(args.model, quantization_config=quant,
                                                        torch_dtype=dtype, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    targets = [name for name, _ in model.named_modules()
               if "language_model" in name and name.endswith(suffixes)]
    if not targets:
        raise RuntimeError("No language-layer LoRA modules found; inspect loaded model architecture")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                            bias="none", task_type="CAUSAL_LM", target_modules=targets))
    model.print_trainable_parameters()
    model.config.use_cache = False

    smoke = args.max_steps > 0
    settings = TrainingArguments(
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
    trainer = Trainer(model=model, args=settings, train_dataset=train, eval_dataset=val if not smoke else None,
                      data_collator=VisitCollator(processor, args.image_root, args.max_tokens))
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    print(f"Peak allocated GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"Peak reserved GPU memory: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
    trainer.save_model(str(args.out))
    processor.save_pretrained(str(args.out))
    (args.out / "research_scope.json").write_text(json.dumps({
        "scope": "visit_derived_single_target_six_class",
        "no_image_level_ground_truth": True,
        "patient_disjoint_corrected_code_protocol": True,
        "model": args.model, "smoke_run": smoke,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
