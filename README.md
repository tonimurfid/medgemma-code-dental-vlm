# COde × MedGemma 1.5: dental VLM adaptation

Starter repository for a **reproducible feasibility study**: adapt `google/medgemma-1.5-4b-it` to the COde dental anomaly benchmark with QLoRA, while retaining an untouched patient-disjoint test set. The published COde study already fine-tuned Qwen-VL 3B/7B for six-way anomaly classification and dental report generation. This project does **not** claim those tasks or LoRA are new.

## Scope

- Conditional first task: predict one of `Caries`, `Gingivitis`, `Malocclusion`, `Pulpitis`, `Tooth Loss`, or `Tooth Structure Loss` from a dental image and a fixed question **only after per-image expert verification and an explicit single-label selection rule**.
- Baselines: majority class, zero-shot MedGemma, QLoRA MedGemma; compare with the COde paper's Qwen results only when the input modalities and test protocol actually match.
- The included code uses **one image per example**. COde's diagnoses are attached to a **checkup**, derived from clinical notes, and are not verified ground truth for each individual photograph or radiograph. The paper's benchmark uses a list of images per checkup and clinical context. Do **not** broadcast the checkup label to each image. This repository cannot train directly on the released COde labels; obtain an image-verified subset or separately implement the original checkup-level multimodal protocol. A single-image result is a **different task** and must not be presented as a direct reproduction.
- **Audit of COde revision `35797b6626e207dcf3aa89cc8fefaa6ee7782684` (2026-10-07):** `complete_dataset.csv` has 8,175 train and 600 test checkups, but 245 patient IDs occur in both splits. The official test set is therefore not patient-disjoint from the official train set. For a patient-disjoint evaluation retaining all 600 official test visits, exclude **every** official-train visit belonging to any patient in the official test set, then form a patient-disjoint validation split from the remaining train patients. This changes the training population, so label it a corrected protocol rather than a direct official-benchmark reproduction. If reporting the uncorrected official protocol as a secondary comparison, disclose the patient overlap explicitly. The official `train-cls.json` has 14,696 examples (including three with zero images), and `test_cls.json` has 1,793. The train assistant strings have 3,258 unique values. The authors' preprocessing notebook constructs classification responses as comma-separated normalized disease names; this is potentially **multi-label**, and the released target vocabulary and label frequencies must be audited before choosing a loss or evaluation metric. The classification JSON is also augmented with subsets of images, so the 1,793 test examples are not 1,793 independent patients or visits. Aggregate and resample metrics at the visit/patient level. Exact image paths do not overlap across the two JSON files, which does not resolve patient overlap.

## Data and access

1. Read the [COde paper](https://doi.org/10.1038/s41597-026-07342-9) and [dataset card](https://huggingface.co/datasets/zirak-ai/COde). Run `python scripts/download_code.py --agreement-only`, read the downloaded agreement PDF, then run `python scripts/download_code.py --extract` on a machine with sufficient disk space. It downloads the official ZIP, records the exact dataset revision and SHA-256 checksums, summarizes archive structure, and safely extracts to `data/raw/extracted`. It does not accept any terms for you. **Do not commit images, patient records, reports, or access tokens.**
2. Accept [MedGemma's model terms](https://huggingface.co/google/medgemma-1.5-4b-it) with your own Hugging Face account, then `hf auth login` (or set `HF_TOKEN` outside the repository).
3. Audit COde's extracted files and the official `train-cls`/`test-cls` tasks. The full ZIP layout and six-class disease mapping have not been validated in this repository. Establish an inclusion rule for visits with multiple diseases and confirm exactly how each of the six class names maps to the source diagnoses. For **this one-image code**, have an expert verify the selected label against the actual image and record its annotation reference. Make a CSV with `patient_id,record_id,image,label,label_provenance,annotation_reference,class_rule,candidate_images`; `record_id` must be a stable checkup ID, and `image` is relative to a local image root. `label_provenance` is `image_expert_verified` for genuinely reviewed images or `visit_label_weak` for an exploratory engineering run. The class rule for verified images is `single_confirmed_anomaly` (the only target among the six) or `expert_primary_label` (expert-designated primary target; report coexisting findings). Record the expert review source in `annotation_reference`; this field is a **provenance declaration, not automated proof**. For weak visit labels, enter all available image paths from the checkup in `candidate_images` separated with `|`, and choose the lexicographically first path for `image`; only one row per checkup is allowed. This is a deterministic software check, not proof that every candidate image was listed. For expert-verified rows `candidate_images` can be empty. Optionally add `source`. See `examples/records.csv` for the contract only; its files and annotations are placeholders.
4. If the official test set cannot be reliably mapped to patient identities, create a new patient-level holdout and describe the difference from the paper. Do not reuse patient IDs between train and test.

## Next: official-format audit

**Target audit (patient-disjoint manifest, seed 42):** train has 12,025 examples / 3,319 patients / 5,610 checkups with 1,229 distinct comma-delimited label components and 4,637 multi-label examples; validation has 2,098 examples / 586 patients / 983 checkups with 430 components and 854 multi-label examples. Test has 1,793 examples / 572 patients / 600 checkups, only 12 label components, and no multi-label examples. English and Chinese names both occur. The raw training task is therefore not the same as a clean six-class test: audit exact singleton-label coverage and define a bilingual label mapping before choosing a six-class filter, a multi-label objective, or generative supervision. Do not describe the unfiltered targets as six-way classification.

After extraction, run `python scripts/audit_official.py` and inspect its aggregate mapping status. It prints no patient IDs, image paths, or clinical text. Mapping must cover the intended train and test records before building a corrected split; unresolved or ambiguous examples need manual schema investigation, not a guessed patient assignment. At the audited dataset revision, all 14,693 image-bearing train examples and all 1,793 test examples map uniquely. Next run `python scripts/prepare_official_cls.py`, followed by `python scripts/audit_target_alignment.py` to measure exact train/validation coverage for each test label before selecting the learning objective; it preserves the 600-visit official test set, quarantines train examples from any test patient, discards zero-image train examples, and creates seeded train/validation manifests by patient in `data/official_splits/`. Its JSONL files contain patient IDs and clinical prompts and are ignored by Git. Check `summary.json` and label balance before modeling. The current `scripts/train.py` does **not** accept these multi-image JSONL manifests.

The official classification JSON uses `messages` plus a variable-length `images` list (0–14 images observed). The included `prepare.py`, `train.py`, and `evaluate.py` implement a separate **single-image, expert-verified** task; do not pass the official JSON directly to them or reinterpret checkup labels as image labels. A visit-level multi-image adapter, explicit target mapping, and patient-disjoint resplit are required before training on the released classification files. Some model processors may limit the number of images or context length, so profile a representative high-image-count example before choosing a cap and document any omission rule. Keep the 600 official test visits out of tuning. Map each JSON example to a checkup and patient ID, remove official-train examples from all patients represented in the official test set, and split the remaining patients into train/validation before fitting.

## Six-class visit-level pilot (patient-disjoint corrected protocol)

The six test conditions occur in English and Chinese. `scripts/prepare_six_class.py` maps both languages to six canonical **English** labels, retains only exact singleton targets, chooses one example per checkup (the available image subset with most views), and resolves actual files under `Images/`. It excludes mixed-target checkups, uses a fixed English image-only question, and selects up to `--max-images` views evenly across the original list. This is a **visit-derived weak-label task**: diagnoses came from visit notes, are not verified as visible in each selected image, and the view cap may hide findings. It is a different training protocol from the original Qwen paper, and the 600 test visits stay untouched until evaluation.

```bash
git pull
# After accepting MedGemma terms on Hugging Face, authenticate on this server:
hf auth login
python scripts/prepare_six_class.py --max-images 2
python scripts/preflight_six_class.py --processor
# Only after processor preflight succeeds and GPU is available:
python scripts/train_six_class.py --max-steps 2 --out outputs/smoke_six_class
```

**Observed two-view subset (2026-10-07):** 1,941 train visits / 1,479 patients; 309 validation visits / 237 patients; 600 test visits / 572 patients. Test contains 100 visits per canonical class. Train is imbalanced (e.g., 1,039 gingivitis visits versus 70 Class III malocclusion visits), and two-view selection omits views for 1,348 train visits. Report macro F1 and balanced accuracy; do not use raw accuracy alone. If processor loading returns 401 for `google/medgemma-1.5-4b-it`, sign into the model page with the intended Hugging Face account, review/accept its access terms there, then use `hf auth login` and `hf auth whoami` on the server. Do not put access tokens in the repository.

**Observed A100 two-view smoke run (2026-10-07):** 29,802,496 trainable LoRA parameters (0.6883% of 4.33B), two optimizer steps completed with nonzero gradient norms; peak PyTorch allocated 8.08 GiB and reserved 8.82 GiB. These are process allocator statistics, not total GPU occupancy and not a full-run bound. Gradient checkpointing emitted the frozen-input warning; LoRA gradients were nonzero. The two losses (1.8167, 0.7154) are not validation performance. To verify generation on validation before an epoch, run `python scripts/evaluate_six_class.py --split val --limit 12 --adapter outputs/smoke_six_class --out outputs/val_smoke.json`; metrics from 12 ordered visits are for debugging only. For full training, run `python scripts/train_six_class.py --epochs 2 --out outputs/six_class_2view`. Evaluate zero-shot and tuned models on validation with `scripts/evaluate_six_class.py` (without `--limit`); reserve test for the locked final comparison. The evaluator reports strict exact-label accuracy, balanced accuracy, macro F1, per-class F1, confusion matrix, and invalid output rate. Its local prediction JSON contains patient/checkup IDs.

A successful two-step run confirms the model/processor/QLoRA forward and backward path on this GPU; it does **not** estimate model quality. Check the peak allocated/reserved VRAM printed by the script. The model and processor paths have not yet been run with a real COde image on an A100, so report failures rather than starting a full epoch. For a later four-view experiment, rerun preparation with `--max-images 4`, repeat processor and GPU smoke tests, and keep the resulting `data/six_class/summary.json`. Do not run the original `scripts/train.py` on these visit manifests. Full validation/test evaluation and visit-level performance metrics still need implementation and verification before claiming results.

## Run

Use `uv` to create a Python 3.11 environment and an NVIDIA CUDA GPU for training. Your system Python can remain at 3.10; `uv venv --python 3.11` can install Python 3.11 if needed. Dependencies and model APIs change; `requirements.txt` contains version ranges, not an exact lockfile. Record exact package versions in experiments.

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"
python scripts/download_code.py --agreement-only
# After personally reviewing data/raw/Data Usage Agreement.pdf:
python scripts/download_code.py --extract
# Audit data/raw/download_manifest.json and data/raw/extracted before building the CSV.
python scripts/prepare.py --csv data/records.csv --image-root data/images --out data/manifests
python scripts/preflight.py --manifest-dir data/manifests --image-root data/images --processor
python scripts/train.py --train data/manifests/train.jsonl --val data/manifests/val.jsonl --image-root data/images --out outputs/smoke --max-steps 2
python scripts/train.py --train data/manifests/train.jsonl --val data/manifests/val.jsonl --image-root data/images --out outputs/medgemma-code
python scripts/evaluate.py --manifest data/manifests/test.jsonl --image-root data/images --model google/medgemma-1.5-4b-it --out outputs/zero_shot.json
python scripts/evaluate.py --manifest data/manifests/test.jsonl --image-root data/images --model google/medgemma-1.5-4b-it --adapter outputs/medgemma-code --out outputs/tuned.json
```

The default run commands require an **expert-verified per-image subset**; they reject raw checkup-level labels. To verify the pipeline on COde without new expert annotations, add `--allow-weak-visit-labels` separately to the preflight, train and evaluation commands and use `visit_label_weak` records. This route is **exploratory engineering only**: labels may be invisible in the selected image, resulting scores cannot establish image-grounded diagnosis and must not be compared to the COde benchmark. Both training metadata and evaluation JSON tag this scope. `prepare.py` refuses missing files, unsupported labels, conflicting labels for the same record, and duplicate image paths across patients. It splits by patient (70/15/15, seeded) if no `split` column is supplied. To keep the official benchmark test, set every row's `split` explicitly (`train`, `val`, `test`) and provide stable `patient_id` for leakage checks. Its random split is *not stratified*; inspect class counts before training. CSV `image` paths cannot escape `--image-root`. `preflight.py` checks patient and record leakage, exact image-byte duplicates across splits, image decoding, and optionally the real model processor's prompt masking and image tensor for one case in each split. It cannot detect visually similar images or establish that a diagnosis is visible in an image; manual review is required.

Training uses 4-bit quantization and LoRA on language-layer projection modules, batch size 1, gradient accumulation 8, gradient checkpointing, up to 2 epochs, and evaluation loss for checkpoint selection. It masks the user prompt in the loss. Start with `--max-steps 2`, watch `nvidia-smi`, and record the printed peak allocated/reserved memory. This is a starting configuration, not a validated optimal recipe. Save only the adapter. For an image-free control, add a separate text-only experiment with identical metadata and split.

The model/PEFT forward path and peak VRAM **have not been GPU smoke-tested**. The processor check validates encoding only; a two-step GPU run must succeed before any full training. The current evaluation loads the full model at BF16/FP16, so budget memory for that separately from 4-bit training.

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
