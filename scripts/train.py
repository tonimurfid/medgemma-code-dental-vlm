import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from codevlm.data import audit_manifests, load_manifest, require_image_verified
from codevlm.model import MODEL_ID, OneExampleCollator


def main():
    parser = argparse.ArgumentParser(description="MedGemma 1.5 4B QLoRA, single-image dental label")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1,
                        help="Use 2 for a quick GPU smoke test; -1 trains for --epochs")
    parser.add_argument("--allow-weak-visit-labels", action="store_true",
                        help="Exploratory engineering only; requires deterministic one-image-per-checkup")
    args = parser.parse_args()
    train = load_manifest(args.train, args.image_root)
    val = load_manifest(args.val, args.image_root)
    if not train or not val:
        raise ValueError("Both train and val require examples")
    require_image_verified(train + val, allow_weak=args.allow_weak_visit_labels)
    print("Preflight:", audit_manifests({"train": train, "val": val}, args.image_root))
    weak_used = any(r["label_provenance"] == "visit_label_weak" for r in train + val)
    if weak_used:
        print("EXPLORATORY ONLY: visit-level weak labels are not per-image diagnoses")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires an NVIDIA CUDA GPU")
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
        raise RuntimeError("No language-layer LoRA targets found; inspect this model's module names")
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, bias="none",
                      task_type="CAUSAL_LM", target_modules=targets)
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.config.use_cache = False
    settings = TrainingArguments(output_dir=str(args.out), per_device_train_batch_size=1,
                                per_device_eval_batch_size=1, gradient_accumulation_steps=8,
                                num_train_epochs=args.epochs, max_steps=args.max_steps,
                                learning_rate=args.lr, gradient_checkpointing=True,
                                bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
                                logging_steps=20, eval_strategy="epoch", save_strategy="epoch",
                                save_total_limit=2, load_best_model_at_end=True,
                                metric_for_best_model="eval_loss", greater_is_better=False,
                                remove_unused_columns=False, report_to=[], seed=args.seed)
    trainer = Trainer(model=model, args=settings, train_dataset=train, eval_dataset=val,
                      data_collator=OneExampleCollator(processor, args.image_root, args.max_tokens))
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    print(f"Peak allocated GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"Peak reserved GPU memory: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
    trainer.save_model(str(args.out))
    processor.save_pretrained(str(args.out))
    (args.out / "research_scope.json").write_text(json.dumps({
        "scope": "exploratory_weak_visit_labels" if weak_used else "expert_verified_per_image",
        "single_image_not_original_code_benchmark": True,
        "model": args.model,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
