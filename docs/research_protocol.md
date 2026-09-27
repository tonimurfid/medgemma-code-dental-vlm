# Research protocol (draft, 2026-09-27)

## Decision before training

**Unit of prediction: a dental checkup, not an individual image.** The published COde classification benchmark supplies age, gender, chief complaint, photographs and radiographs for a checkup; its six-class target was extracted from the clinical record and reviewed for consistency with the report. It does not provide independent disease labels for each photograph. Therefore, a single-image row paired with the visit label is weak supervision. Do not interpret its generated class as an image-verified diagnosis or compare its score directly with the published multimodal Qwen result.

The current `scripts/train.py` and `scripts/evaluate.py` implement a **single-image protocol**, not a replication of the published benchmark. The default requires expert-verified image labels. An explicit `--allow-weak-visit-labels` mode permits an exploratory one-image-per-checkup experiment with deterministic image selection and a checkup-level target; its result estimates prediction of the checkup label from one selected image, **not** an image diagnosis. Their model-dependent path has not been run on the real COde ZIP. The primary study still requires a checkup-level multi-image adapter after inspecting the extracted dataset.

## Data audit gate

1. Read the COde data-use agreement and record data revision and checksums. Keep raw images, reports, and any identifiers out of Git.
2. Inspect the actual ZIP and author-released classification train/test files. Write down the join keys among patient, checkup, image, and six-class target. Resolve visits with multiple diagnoses using the released benchmark's eligibility rule, not an invented mapping.
3. Count patients/checkups/images per split, modality and class. Check patient overlap and exact image hashes across partitions; review near duplicates or repeat visits. Freeze a patient-disjoint test set before prompt design and augmentation.
4. Build a bounded, deterministic image-selection rule per modality, independent of target label. Record available versus selected images and missingness. All visit images may exceed a single GPU's memory.
   Lexicographic first-filename selection is only a reproducible engineering smoke rule: it may systematically choose a photo instead of a radiograph. A scientific single-image arm needs a prespecified modality/view/quality criterion and reported selection rates.
5. Only age, gender, chief complaint, and selected images may enter the published classification-style input. Exclude the diagnosis, examination, report, treatment and any fields derived from the target. Audit whether chief complaint explicitly names the disease.
6. Hold the test set unused until prompt, training settings and label parsing are fixed. The paper's 600 selected records should be audited for patient overlap before reuse; otherwise report a new patient-disjoint benchmark rather than claiming exact reproduction.

## Primary research questions

1. On the *same* patient-disjoint checkups and input budget, does MedGemma 1.5 4B QLoRA improve six-class performance over its zero-shot base?
2. How much do clinical text and images each contribute? Is the fused model better than complaint-only/text-only/image-only controls and a shuffled or blank-image negative control?
3. Does adaptation of a generative medical VLM offer a useful performance–compute tradeoff against a MedSigLIP frozen-embedding classifier? Google recommends MedSigLIP for image classification without a generation requirement.
4. How sensitive are results to training-set size, selected image modality/count, and patient grouping? Does expert review support visual identifiability of the six classes?

## Minimum viable study

- First build a checkup-level loader that accepts a prespecified maximum number of images per modality and the allowed clinical metadata. Train/validate/test by patient; keep all representations or QA variants of a checkup together.
- Compare majority class, MedGemma zero-shot, MedGemma QLoRA, text-only MedGemma, image-only MedGemma, fused MedGemma, and MedSigLIP embeddings + a linear classifier. Use identical eligible visits across arms or explicitly report the differing denominators.
- Use a fixed prompt and constrained answer vocabulary for six-class output. Count unparsable or invalid generations as errors. For multi-label visits, apply the documented benchmark rule; do not silently force a single class.
- Report macro F1, balanced accuracy, per-class recall/F1, confusion matrix, invalid response rate, patient-bootstrap 95% confidence intervals, trainable parameters, peak VRAM, wall time, and hardware. Use at least three seeds for a paper claim.
- Add a complaint-only and shuffled/blank-image control to test shortcut learning. Review a stratified sample with a qualified dentist for whether the included images actually support the target.

## Full-paper extensions

- Prespecified training fractions (10/25/50/100%) with patient-based sampling; photograph-only, radiograph-only, and fused modalities; image count cap ablation; LoRA rank and vision-freeze ablation.
- Generic Gemma 3 4B and Qwen2.5-VL 3B controls under matching patient subset, modalities, and compute budget if resources allow. The published COde Qwen-7B 78.92% accuracy / 79.39% F1 is context, not a direct comparator for a changed input or split.
- An additional temporal test within the same clinic can explore temporal shift; it cannot support an external-institution claim. A genuinely external site would require a separate dataset with compatible labels and permissions.

## Claims and limits

- COde authors already fine-tuned Qwen-VL models with LoRA on classification/report generation. Novelty cannot be “first VLM fine-tuning on COde,” “first LoRA dental VLM,” or a guaranteed exclusion of COde from all MedGemma pretraining.
- A fixed prompt followed by a generated category is a valid VLM implementation, but its empirical task remains classification. Distinctive VLM evidence requires controlled multimodal contribution and grounding, not the mere formatting of labels as text.
- COde is from one clinic; a patient-disjoint split tests within-center generalization. It does not isolate scanner effects or establish cross-center robustness.
- The current repository has no measured training throughput, VRAM, or COde benchmark score. Its two-step smoke run must be performed on the target GPU with the real processor and images before a full run.

## Primary sources

- Lv H, Haq I, et al. *A benchmark multimodal oro-dental dataset for large vision-language models.* Scientific Data (2026), DOI: https://doi.org/10.1038/s41597-026-07342-9 ; authors' code: https://github.com/zirak-ai/COde
- COde dataset and Data Usage Agreement: https://huggingface.co/datasets/zirak-ai/COde
- Google, *MedGemma 1.5 model card*: https://developers.google.com/health-ai-developer-foundations/medgemma/model-card
- Google, *MedSigLIP model card*: https://developers.google.com/health-ai-developer-foundations/medsiglip/model-card
