# COde × MedGemma 1.5: dental VLM adaptation

Starter repository for a **reproducible feasibility study**: adapt `google/medgemma-1.5-4b-it` to the COde dental anomaly benchmark with QLoRA, while retaining an untouched patient-disjoint test set. The published COde study already fine-tuned Qwen-VL 3B/7B for six-way anomaly classification and dental report generation. This project does **not** claim those tasks or LoRA are new.

## Scope

- First task: predict one of `Caries`, `Gingivitis`, `Malocclusion`, `Pulpitis`, `Tooth Loss`, or `Tooth Structure Loss` from a dental image and a fixed question.
- Baselines: majority class, zero-shot MedGemma, QLoRA MedGemma; compare with the COde paper's Qwen results only when the input modalities and test protocol actually match.
- The included code uses **one image per example**. The paper's benchmark includes photos, radiographs, age, gender, and chief complaint. A single-image result is a **different task** and must not be presented as a direct reproduction. Extend the processor and collator before using the full multimodal record.
- The author-provided 600-record test set should remain untouched. Before training, verify patient identities across all splits. The original paper describes test selection by common anomaly, not a guaranteed patient-disjoint split.

## Data and access

1. Read the [COde paper](https://doi.org/10.1038/s41597-026-07342-9), [dataset card](https://huggingface.co/datasets/zirak-ai/COde), and its data-use agreement. Download the ZIP yourself. **Do not commit images, patient records, reports, or access tokens.**
2. Accept [MedGemma's model terms](https://huggingface.co/google/medgemma-1.5-4b-it) with your own Hugging Face account, then `huggingface-cli login` (or set `HF_TOKEN` outside the repository).
3. Audit COde's extracted files and decide which image is paired with which *verified* anomaly label. The full ZIP layout has not been validated in this repository. Make an input CSV with `patient_id,image,label`; `image` is relative to a local image root. Optionally add `record_id` and `source`. See `examples/records.csv` for the contract only; its paths do not point to real images.
4. If the official test set cannot be reliably mapped to patient identities, create a new patient-level holdout and describe the difference from the paper. Do not reuse patient IDs between train and test.

## Run

Python 3.11+ and an NVIDIA CUDA GPU are recommended. Dependencies and model APIs change; `requirements.txt` contains version ranges, not an exact lockfile. Record exact package versions in experiments.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/prepare.py --csv data/records.csv --image-root data/images --out data/manifests
python scripts/train.py --train data/manifests/train.jsonl --val data/manifests/val.jsonl --image-root data/images --out outputs/smoke --max-steps 2
python scripts/train.py --train data/manifests/train.jsonl --val data/manifests/val.jsonl --image-root data/images --out outputs/medgemma-code
python scripts/evaluate.py --manifest data/manifests/test.jsonl --image-root data/images --model google/medgemma-1.5-4b-it --out outputs/zero_shot.json
python scripts/evaluate.py --manifest data/manifests/test.jsonl --image-root data/images --model google/medgemma-1.5-4b-it --adapter outputs/medgemma-code --out outputs/tuned.json
```

`prepare.py` refuses missing files, unsupported labels, conflicting labels for the same record, and duplicate image paths across patients. It splits by patient (70/15/15, seeded) if no `split` column is supplied. To keep the official benchmark test, set every row's `split` explicitly (`train`, `val`, `test`) and provide stable `patient_id` for leakage checks. Its random split is *not stratified*; inspect class counts before training. CSV `image` paths cannot escape `--image-root`.

Training uses 4-bit quantization and LoRA on language-layer projection modules, batch size 1, gradient accumulation 8, gradient checkpointing, up to 2 epochs, and evaluation loss for checkpoint selection. It masks the user prompt in the loss. Start with `--max-steps 2`, watch `nvidia-smi`, and record the printed peak allocated/reserved memory. This is a starting configuration, not a validated optimal recipe. Save only the adapter. For an image-free control, add a separate text-only experiment with identical metadata and split.

## Reporting checklist

- Patient counts and images by split, missingness, class balance, modality, and duplicate screening.
- Macro F1, balanced accuracy, per-class F1, confusion matrix, invalid-label rate, patient-bootstrap 95% intervals; report zero-shot and tuned results on the **same** test manifest.
- Zero-shot prompt fixed before test evaluation; tune hyperparameters on validation only. Separate image-only, metadata-only, and complete-record protocols; do not compare their scores as if identical.
- Record hardware, peak memory, wall time, random seeds, package versions, model revision, and data revision.
- COde is single-center; a patient split measures within-center generalization, **not** cross-site robustness. No claim of zero pretraining overlap is possible without full disclosure of pretraining data.

## References

- Lv H, Haq I, et al. **A benchmark multimodal oro-dental dataset for large vision-language models.** *Scientific Data* (2026). DOI: [10.1038/s41597-026-07342-9](https://doi.org/10.1038/s41597-026-07342-9). Original Qwen-VL baselines and COde benchmark.
- Google. [MedGemma 1.5 model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card). Multimodal 4B backbone, intended adaptation, limitations, and licensing.
- [Original COde code](https://github.com/zirak-ai/COde). Preprocessing, SFT settings, and evaluation implementation.

This repository is research software, not a clinical diagnostic device.
