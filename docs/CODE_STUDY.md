> **Earlier study (COde, single-visit dental photographs).** This file keeps the original README of the repository's first study, unchanged except for this note and the relative links. The current work is the panoramic radiograph study described in the [main README](../README.md). Scripts mentioned here live in `scripts/`, `multi/` and `src/`.

# COde × MedGemma 1.5: dental VLM adaptation

Starter repository for a **reproducible feasibility study**: adapt `google/medgemma-1.5-4b-it` to the COde dental anomaly benchmark with QLoRA, while retaining an untouched patient-disjoint test set. The published COde study already fine-tuned Qwen-VL 3B/7B for six-way anomaly classification and dental report generation. This project does **not** claim those tasks or LoRA are new.

## Next study: panoramic findings with image-level labels

`panoramic/` trains MedGemma 1.5 4B and MedGemma 2 E4B with QLoRA on PanoraDent (expert boxes reduced to seven image-level findings) and tests on MOPG-7, DentalOPG-1550 and DENTEX without further tuning. It runs on Colab through `mlctl`, with datasets prepared on the Colab VM and stored on Drive. See [docs/PANORAMIC.md](PANORAMIC.md) for the label mapping, commands and limits.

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

A successful two-step run confirms the model/processor/QLoRA forward and backward path on this GPU; it does **not** estimate model quality. Check the peak allocated/reserved VRAM printed by the script. The model and processor paths have not yet been run with a real COde image on an A100, so report failures rather than starting a full epoch. For a later four-view experiment, rerun preparation with `--max-images 4`, repeat processor and GPU smoke tests, and keep the resulting `data/six_class/summary.json`. Do not run the original `scripts/train.py` on these visit manifests. The visit-level evaluation script has been added but has only passed local metric/parser tests; its real MedGemma generation path still needs GPU verification. Patient-level confidence intervals, alternative view caps, class-imbalance strategies, and a final locked test analysis remain to be implemented before research claims.

## Two-view validation pilot and class sampling

The 309-visit patient-disjoint validation split (237 patients) gave the following early results at seed 42. These are visit-derived labels, not image-verified diagnoses; they do not establish generalization to other centers.

| Model | Accuracy | Balanced accuracy | Macro F1 | Invalid outputs |
| --- | ---: | ---: | ---: | ---: |
| Zero-shot MedGemma | 0.197 | 0.218 | 0.115 | 42/309 |
| Two-epoch natural-sampling QLoRA | 0.809 | 0.387 | 0.396 | 0/309 |

The tuned model predicted Gingivitis or Tooth Structure Loss in **295/309** visits and never predicted Class III Malocclusion. Train contains 1,039 Gingivitis visits versus only 70 Class III visits. Accuracy alone obscures this imbalance; the balanced accuracy and per-class confusion matrix are primary checks. A majority-Gingivitis predictor has 173/309 = 0.560 validation accuracy and 1/6 = 0.167 balanced accuracy.

The training script now supports `--sampling natural` (baseline), `sqrt_inverse` (recommended next ablation), and `inverse` (stronger balancing). Sampling draws `len(train)` visits with replacement per epoch, with per-visit probability proportional to class count raised to -0.5 or -1.0. Run the new sampler through a two-step GPU smoke test before its full two-epoch comparison:

```bash
git pull
python scripts/train_six_class.py --sampling sqrt_inverse --max-steps 2 --out outputs/smoke_sqrt
python scripts/train_six_class.py --sampling sqrt_inverse --epochs 2 --out outputs/six_class_sqrt_2view
python scripts/evaluate_six_class.py --split val --adapter outputs/six_class_sqrt_2view --out outputs/val_sqrt.json
```

Compare all variants on the identical validation manifest and fixed English prompt. Keep the balanced 600-visit test set untouched while choosing the protocol. Also evaluate an image-ablated or shuffled-image control before claiming image-grounded recognition; the current task uses weak visit-derived labels and may learn class priors. The class-balanced run may repeatedly sample scarce visits and overfit, so report patient counts and variability over seeds before any publication claim.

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

## Target Conference

_Last checked: 7 October 2026. Rankings below use **ICORE2026** and refer to the main conference series; a workshop paper does not automatically inherit its parent conference's rank. Venue fit and priority are project planning judgments, not acceptance predictions._

### Submission strategy

- **Primary working target: ICIP 2027 (B).** Develop a rigorous dental image analysis study with strong visual baselines, patient-disjoint evaluation, and controlled experiments on view selection and parameter-efficient adaptation.
- **Medical research stretch target: MICCAI 2027 (A).** Prioritize this if the study produces a substantive methodological contribution or a rigorous evaluation with useful new findings about medical VLMs.
- **Multimodal methods stretch target: ICME 2027 (A).** Prioritize this if the contribution becomes a generalizable method for combining multiple images and clinical text. The current pilot is image-only with a fixed question; clinical-text experiments are planned extensions, not implemented results.
- **Near-term alternative: ICPRAM 2027 (C).** Consider only if a complete, defensible paper is ready before its second-stage deadline. A successful smoke test alone is not a submission-ready study.

A candidate research question is: **When do multiple dental views and clinical context add value to a medical VLM beyond strong visual and text-only baselines?** The clinical-context part requires an additional protocol and leakage audit. Since COde labels originate from clinical notes, using those same notes as input may expose the answer directly; define what information is available at prediction time and exclude diagnosis-revealing text.

### Venue shortlist and ICORE ranking

| Venue | Full conference name | ICORE2026 | Fit for this project | Planning role |
| --- | --- | --- | --- | --- |
| MICCAI | Medical Image Computing and Computer-Assisted Intervention | A | Medical foundation models, VLM evaluation, computer-aided diagnosis, multimodal clinical information | Medical research stretch target |
| ICME | IEEE International Conference on Multimedia and Expo | A | Multi-image representation, image-text integration, multimodal learning methods | Multimodal methods stretch target |
| ICIP | IEEE International Conference on Image Processing | B | Dental image analysis, classification, view selection, efficient adaptation and visual evaluation | Primary working target |
| ACCV | Asian Conference on Computer Vision | B | Vision and language, biomedical image analysis, broadly useful computer vision methods | Future-cycle alternative |
| ICPR | International Conference on Pattern Recognition | B | Classification, class imbalance, learning methods and controlled empirical comparisons | Future-cycle alternative |
| ICPRAM | International Conference on Pattern Recognition Applications and Methods | C | Applied pattern recognition and reproducible experimental studies | Near-term alternative |

Ranking sources: [MICCAI](https://portal.core.edu.au/conf-ranks/1607/), [ACCV](https://portal.core.edu.au/conf-ranks/167/), [ICPR](https://portal.core.edu.au/conf-ranks/1169/), [ICME and ICPRAM](https://portal.core.edu.au/conf-ranks/?by=all&page=16&sort=dfor1&source=all), and [ICIP](https://portal.core.edu.au/conf-ranks/?by=all&page=31&sort=afor1&source=all). Select **ICORE2026** when checking the portal; older ranking editions may differ.

### Dates, locations and submission status

| Edition | Location | Conference dates | Paper deadline / status as of 7 October 2026 | Official source |
| --- | --- | --- | --- | --- |
| MICCAI 2027 | Auckland, New Zealand | 26 September–1 October 2027 | Paper deadline **to be announced** by the MICCAI Society; do not treat third-party estimates as confirmed | [MICCAI Society upcoming conferences](https://miccai.org/upcoming-conferences/) |
| ICME 2027 | Xiamen, China | 13–17 July 2027 | Event dates confirmed by IEEE CASS; paper deadline **not yet verified** | [IEEE CASS event listing](https://ieee-cas.org/event/conference/2027-ieee-international-conference-multimedia-expo-icme) |
| ICIP 2027 | Singapore | 29 November–3 December 2027 | **31 March 2027**, listed by IEEE Signal Processing Society; deadline timezone not verified | [IEEE SPS deadline listing](https://signalprocessingsociety.org/events/2027-ieee-international-conference-image-processing-icip), [conference website](https://2027.ieeeicip.org/) |
| ICPRAM 2027 | Valletta, Malta | 20–22 February 2027 | Second-stage position / regular papers: **22 October 2026, AoE**; first-stage deadline has expired | [Important dates](https://icpram.scitevents.org/ImportantDates.aspx), [call for papers](https://icpram.scitevents.org/CallForPapers.aspx?y=2027), [venue information](https://icpram.scitevents.org/VisaInformation.aspx) |
| ACCV 2026 | Osaka, Japan | 14–18 December 2026 | Main-paper deadline **5 July 2026, 23:59 GMT** has passed; retain the series for future planning | [Official call for papers](https://accv2026.org/submissions/) |
| ICPR 2026 | Lyon, France | 17–22 August 2026 | Conference already held; retain the series for future planning | [Official conference website](https://icpr2026.org/) |

ICPRAM's official site states that remote presentation is exceptionally permitted when a speaker cannot travel; confirm eligibility with the organizer rather than assuming unrestricted online participation. See the [official conference page](https://icpram.scitevents.org/?y=2027).

Registration fees, travel funding, page limits, submission formats, and attendance requirements for each target have not been verified here. Check the relevant edition's call for papers before submission. Recheck deadlines when the submission system opens.

### What the paper needs before submission

The repository currently establishes an engineering feasibility pilot. Adapting MedGemma with QLoRA to COde is not, by itself, a novelty claim: the original COde study already evaluates adapted VLMs.

- **Explicit task definition:** describe six-class singleton selection, visit-derived weak labels, bilingual label mapping, corrected patient-disjoint splitting, and the difference from the original benchmark.
- **Strong baselines:** majority class, zero-shot MedGemma, adapted MedGemma, and a competitive visual encoder such as MedSigLIP. Compare published Qwen results only when modalities, populations and evaluation protocols match.
- **Controlled ablations:** one versus two versus additional views, view-selection rules, class-imbalance treatment, and adaptation settings. Add text-only and image-plus-text controls only after implementing and auditing the clinical-text protocol.
- **Reliable evaluation:** select checkpoints and prompts on validation; evaluate the locked test set only for final comparisons. Report macro F1, balanced accuracy, per-class performance, confusion matrices, invalid output rate, multiple training seeds, and patient-level uncertainty estimates.
- **Evidence-grounding analysis:** investigate whether the selected images support each condition, report omitted views, and use expert review where available. Do not equate visit labels with verified image-visible diagnoses.
- **Reproducibility and limits:** record dataset/model revisions, package versions, trainable parameters, runtime and memory; release reproducible code and aggregate results without committing patient data. Limit generalization claims to the single-center setting actually evaluated.

For MICCAI, relevant official subject areas explicitly include **Multimodal Models / LLMs / VLMs**, foundation models, computer-aided diagnosis, and evaluation / benchmarking / reproducibility: [MICCAI 2026 subject areas](https://papers.miccai.org/miccai-2026/categories/). ACCV explicitly lists **Biomedical Image Analysis** and **Vision and Language** in its [call for papers](https://accv2026.org/submissions/).

## References

- Lv H, Haq I, et al. **A benchmark multimodal oro-dental dataset for large vision-language models.** *Scientific Data* (2026). DOI: [10.1038/s41597-026-07342-9](https://doi.org/10.1038/s41597-026-07342-9). Original Qwen-VL baselines and COde benchmark.
- Google. [MedGemma 1.5 model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card). Multimodal 4B backbone, intended adaptation, limitations, and licensing.
- [Original COde code](https://github.com/zirak-ai/COde). Preprocessing, SFT settings, and evaluation implementation.

This repository is research software, not a clinical diagnostic device.


## Expanded six-target multi-label experiment (exploratory)

The two-view six-class pilot has already trained on its entire **1,941-visit single-target train subset**. Its locked 600-visit test result with square-root inverse class sampling was 0.617 balanced accuracy and 0.612 macro F1. The following **separate** experiment uses more eligible classification visits by predicting a *set* of six canonical conditions per checkup. It is not the same task or a direct comparison to the earlier single-label scores.

The new `multi/` pipeline collapses augmented JSON examples into one visit, maps English/Chinese aliases for the six targets, retains co-occurring targets, and preserves all visits with images and consistent six-target labels across augmented examples. Diagnoses outside the six targets are counted but not emitted in the prompt or target. An empty six-target set receives the explicit answer `None of the six`. Treating an unmentioned one of the six targets as absent is an **annotation assumption**, not expert-confirmed image-level absence. Labels are derived from visit notes; image visibility is unknown. Inspect `data/multilabel/summary.json` before any GPU training; the exact usable count and target frequencies cannot be inferred from the previous single-target subset. The same corrected patient-disjoint official manifests and 600 test visits are retained. The six-class test was already viewed while developing this project, so subsequent multi-label test results are **exploratory**, not an untouched confirmatory evaluation. Use a new independent holdout or external data for final claims.

On the server, in the existing `uv` environment with the COde archive and authorized MedGemma access:

```bash
git pull
python multi/prepare_multilabel.py --max-images 2 --out data/multilabel_v2
python multi/compare_multilabel_manifests.py
python multi/preflight_multilabel.py --manifest-dir data/multilabel_v2 --processor
python multi/train_multilabel.py --manifest-dir data/multilabel_v2 --max-steps 2 --out outputs/multilabel_v2_smoke
python multi/train_multilabel.py --manifest-dir data/multilabel_v2 --epochs 2 --out outputs/multilabel_v2_2view
python multi/evaluate_multilabel.py --manifest-dir data/multilabel_v2 --split val --adapter outputs/multilabel_v2_2view --out outputs/multilabel_v2_val.json
```

Inspect preparation counts, especially `conflicting_target_sets`, `no_six_target`, `multi_target`, per-class positives, and visits with other diagnoses. Stop if target mapping or image selection looks implausible. The two-step smoke run checks GPU compatibility; run the full training only if it succeeds. The trainer uses QLoRA on language layers, one visit per batch, eight-step gradient accumulation, validation-loss checkpoint selection and two epochs. The evaluator reports exact-set accuracy, micro/macro F1, per-class precision/recall/F1, and invalid-output rate. Invalid generated sets count as empty predictions for F1 and as incorrect for exact-set accuracy. Neither this task nor the original pilot establishes image-grounded clinical diagnosis without expert review. Keep JSONL manifests and prediction files local because they contain patient/checkup IDs.

### Label parser revision (29 October 2026)

Preparation now uses `label_text_v2`: Unicode/whitespace/case normalization and removal of exactly one reviewed affirmative list header at the beginning of an answer. The 104 header templates in `multi/label_headers.json` were reviewed from the training-only aggregate audit. No clinical synonym expansion or fuzzy substring mapping is performed. Class I/II malocclusion, periodontitis and Kennedy class III edentulism remain outside their non-equivalent six-target labels. On the supplied audit, 127 previously unmapped component strings become recognizable targets; their visit frequencies overlap and cannot establish a count of uniquely recovered visits. Rebuild on the server and compare manifests to establish actual changes, including conflict resolution. Preparation defaults to `data/multilabel_v2`; training/evaluation still require the explicit `--manifest-dir` above. Do not overwrite old adapters. Inspect comparison counts before a new GPU run. This repair does not establish image visibility, confirm negative labels, or solve scarce multi-target examples. The old validation contained 34 multi-target visits and the model emitted no multi-target predictions; do not describe the pilot as demonstrated multi-label recognition.


### Controlled fixed-answer experiment (30 October 2026)

The V2 set-output run reached validation macro F1 0.390 on 983 visits. It generated two multi-target predictions, recovered none of the 66 annotated multi-target sets exactly, and emitted no Class III predictions. This motivates a **format ablation**, not a claim that decoding format alone explains performance. Keep the V2 manifests, two views, natural visit sampling, seed 42, learning rate, language-layer QLoRA and two epochs fixed. Train from the base model with `--answer-format binary`; outputs contain exactly six semicolon-separated Yes/No decisions in canonical class order. The evaluator automatically obtains the format from adapter metadata (old adapters default to set format). It rejects incomplete binary answers. This does not change class imbalance, establish absence from unmentioned annotations, or guarantee better recognition. Evaluate macro/micro F1 and minority recall as well as invalid outputs and multi-target results; all-No answers may still occur.

```bash
git pull
python multi/preflight_multilabel.py --manifest-dir data/multilabel_v2 --answer-format binary --processor
python multi/train_multilabel.py --manifest-dir data/multilabel_v2 --answer-format binary --max-steps 2 --out outputs/multilabel_v2_binary_smoke
python multi/train_multilabel.py --manifest-dir data/multilabel_v2 --answer-format binary --epochs 2 --out outputs/multilabel_v2_binary
python multi/evaluate_multilabel.py --manifest-dir data/multilabel_v2 --split val --adapter outputs/multilabel_v2_binary --out outputs/multilabel_v2_binary_val.json
```

Run each dependent step only if the preceding one succeeds. The evaluator now includes true/predicted cardinalities and empty/positive/multi-target subgroup exact-match statistics for either format. Local checks covered all 64 label combinations in both answer formats, invalid-output handling, and prompt/target consistency on synthetic images. The binary GPU training path still needs a server smoke run. Do not evaluate test to choose this format.


### Binary supervision bug and correction (2 November 2026)

The first binary-format training run was invalid as a format ablation: `encode()` supplied a binary question but called `answer(labels)` without forwarding the format, so the loss still supervised condition-name sets. All 983 validation outputs failed the strict binary parser; inspection showed condition names and `None of the six`. Do not interpret its zero F1 as a measurement of clinical recognition or a properly trained binary model.

The encoder now builds its full conversation through the same format-aware message helper. It decodes the unmasked supervised tokens and verifies their format and label set before returning a batch. New training metadata records `supervision_version: 2`; evaluation rejects legacy binary adapters lacking that version. Old set-format adapters remain compatible. The regression test exercises collator -> encoder -> loss-label masking with empty, singleton, multiple and all-positive target sets. It fails against the old encoder and passes against the fix. It uses a synthetic processor and CPU tensor operations; it does not establish real MedGemma/GPU compatibility. Run processor preflight and a GPU smoke run with the fixed code.

```bash
python -m unittest discover -s tests -p test_multilabel_supervision.py -v
python multi/reparse_predictions.py --input outputs/multilabel_v2_binary_val.json --format set --out outputs/multilabel_v2_mismatched_run_diagnostic.json
python multi/preflight_multilabel.py --manifest-dir data/multilabel_v2 --answer-format binary --processor
python multi/train_multilabel.py --manifest-dir data/multilabel_v2 --answer-format binary --max-steps 2 --out outputs/multilabel_v2_binary_fixed_smoke
python multi/train_multilabel.py --manifest-dir data/multilabel_v2 --answer-format binary --epochs 2 --out outputs/multilabel_v2_binary_fixed
python multi/evaluate_multilabel.py --manifest-dir data/multilabel_v2 --split val --adapter outputs/multilabel_v2_binary_fixed --out outputs/multilabel_v2_binary_fixed_val.json
```

The reparse command uses saved raw text only and writes a separate diagnostic file. It does not repair or relabel the learned adapter as a binary experiment. Do not overwrite the original failed-run artifacts or use the old adapter as a starting point for the corrected comparison. The corrected training command initializes from the base model.


## Image-grounding check and visual linear probe (2 November 2026)

The corrected Yes/No experiment had zero invalid outputs but validation macro F1 0.320, versus 0.390 for V2 set generation on the same 983 visits. It recognized no multi-target set exactly. The next checks investigate image dependence and establish a simpler visual comparator rather than immediately launching another VLM training.

### Shuffled-image validation

`--image-control shuffled --control-seed 42` replaces each visit's complete selected image list with another validation patient's image list of the same length. The original labels and question remain fixed. Each donor list is used once, every donor is from a different patient, no recipient image path is reused in its own donor list, and the assignment is reproducible from manifest order and seed. If a view-count group cannot be assigned safely the script fails. Assignment is constructed on the full split before optional debug limits. Donor labels are not used to select images; coincidental label agreement is possible. This is a within-validation intervention, not an external-domain test. A large performance drop supports dependence on correct image pairing; a small drop warrants investigation of priors, weak labels, and sensitivity, and is not proof of complete image independence.

Use the existing **set-format** adapter `outputs/multilabel_v2_2view`. No MedGemma retraining is required. Compare with `outputs/multilabel_v2_val.json`, and keep the test set out of development.

### Frozen visual baseline

`multi/train_visual_baseline.py` uses the CLIP ViT-B/32 **vision encoder only**, frozen, via Transformers. This general-domain baseline does not claim medical pretraining or SOTA performance. It normalizes each image's pooled feature, averages across the same selected visit views, and normalizes the visit feature. A training-fitted StandardScaler and six independent L2-regularized logistic classifiers yield six sigmoid probabilities. Each class uses balanced weights computed from train only; C=1, seed=42, and threshold=0.5 are fixed. This uses a weighted logistic loss, equivalent to binary cross entropy with sample weights and L2 regularization, implemented through scikit-learn. The baseline's balancing differs from natural-sampling VLM training, so this is a practical comparator, not an isolated architecture ablation. Likewise CLIP's native preprocessing differs from MedGemma's resolution, and a performance difference cannot be attributed only to language modeling.

Only train/validation features are extracted. The cache fingerprint includes selected image bytes, manifest rows and encoder revision. The script saves features, classifier and probabilities under `outputs/visual_clip_v2/`; all are local. It reports the same multi-label metrics plus an all-negative comparator. A smoke run only encodes two visits per split; it does not report model quality.

### One server command

```bash
git pull
bash scripts/run_visual_checks.sh
```

The runner uses the existing `.venv/bin/python`, runs targeted tests, evaluates shuffled images with the existing set adapter, checks the new CLIP extraction path on a few visits, and fits/evaluates the visual baseline. Each dependent step stops on failure. It prints all three validation metric reports at the end. CLIP weights will download on first use. Logs: `outputs/multilabel_v2_shuffled_eval.log`, `outputs/visual_clip_v2_smoke.log`, `outputs/visual_clip_v2_train.log`. Run inside tmux or nohup if SSH may disconnect. Completed classifier outputs are protected against overwrite; use a new baseline `--out` for an intentional repeat.

Local verification: deterministic different-patient shuffle, unchanged labels and view counts, impossible-group rejection, independent-label classifier recovery on held-out synthetic features, degenerate-class rejection, script syntax. The CLIP pretrained extraction and MedGemma shuffled generation paths still require the server run; no real-data performance or GPU memory claim is made for the new baseline.


## Next: patient uncertainty and controlled sampling study

See [the complete experiment plan](SAMPLING_STUDY_PLAN.md). The runner first computes paired patient-cluster bootstrap intervals from saved full V2 validation predictions (CLIP versus existing MedGemma, and matched versus shuffled images). It then runs a preflight, a weighted-sampler GPU smoke test, and two fresh two-epoch set-output MedGemma adapters: natural versus square-root inverse-frequency multi-label sampling. Both are seeded **before** LoRA initialization; a new natural reference is included because older training only seeded the Trainer after constructing the adapter.

```bash
git pull
# CPU analysis only:
bash scripts/run_sampling_study.sh analysis
# Full study, including both new training runs:
bash scripts/run_sampling_study.sh
```

Use the existing uv environment; the runner calls `.venv/bin/python`. Full training is estimated at roughly 5.5–6 hours plus evaluation based on previous A100 runs, not a guaranteed runtime. All new artifacts go to `outputs/sampling_study_v2/`. The runner uses a file lock, stops on errors, and preserves existing checkpoint directories. Completed adapters can be reused with matching study metadata; interrupted partial training is not automatically resumed.

Bootstrap: 2,000 draws, paired patient clusters, visit-weighted metrics and percentile 95% intervals; reports are aggregate-only. The intervals condition on fitted models and do not capture training-seed variability or remove the exploratory status of reused validation data. Sampling: a positive visit's weight is the mean inverse square root of its positive classes' train counts; an empty visit uses its train empty-set count. Draws per epoch equal training visits, with replacement for the weighted run. This encourages rare labels but does not guarantee equal class frequencies. Record expected sampling frequencies printed by training.

Primary comparison is validation macro F1 with the paired difference interval; also inspect minority precision/recall, micro F1, exact-set accuracy, invalids and multi-target exact matches. No test evaluation is included. If improvement is promising, training-seed replication is a later step. Local tests verify alignment, cluster/metric behavior and weight calculations; GPU execution remains to be verified on the server.
