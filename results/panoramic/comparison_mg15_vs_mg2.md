# MedGemma 1.5 4B vs MedGemma 2 E4B on panoramic radiographs

Same data, prompt (version 1), sampling (sqrt_inverse), 3 epochs of QLoRA on PanoraDent train (915 images), same evaluation sets. Aggregate metrics only; strict scoring, exact classes unless noted. 95% CIs are image-level bootstrap intervals.

## Fine-tuned (macro-F1, 95% CI)

| Set | MedGemma 1.5 | MedGemma 2 | Difference (MG2 − MG1.5) | CIs overlap |
|---|---|---|---|---|
| panoradent:test | 0.491 (0.445–0.537) | 0.463 (0.434–0.490) | -0.028 | yes |
| mopg7:all | 0.644 (0.630–0.656) | 0.683 (0.670–0.696) | +0.039 | no |
| dentalopg:all | 0.603 (0.587–0.621) | 0.566 (0.544–0.587) | -0.038 | yes |

## Fine-tuned (micro-F1, 95% CI)

| Set | MedGemma 1.5 | MedGemma 2 | CIs overlap |
|---|---|---|---|
| panoradent:test | 0.678 (0.644–0.711) | 0.660 (0.624–0.694) | yes |
| mopg7:all | 0.670 (0.658–0.682) | 0.681 (0.669–0.693) | yes |
| dentalopg:all | 0.606 (0.590–0.622) | 0.546 (0.527–0.568) | no |

## Zero-shot (macro-F1) and invalid rate

| Set | MG1.5 strict | MG1.5 invalid | MG2 strict | MG2 lenient | MG2 invalid |
|---|---|---|---|---|---|
| panoradent:test | 0.344 | 0.000 | 0.031 | 0.230 | 0.984 |
| mopg7:all | 0.408 | 0.000 | 0.013 | 0.400 | 0.996 |
| dentalopg:all | 0.457 | 0.000 | 0.021 | 0.415 | 0.996 |

## Shuffled-image control (fine-tuned adapters, macro-F1)

| Set | MG1.5 matched | MG1.5 shuffled | MG2 matched | MG2 shuffled |
|---|---|---|---|---|
| panoradent:test | 0.491 | 0.276 | 0.463 | 0.307 |
| mopg7:test | 0.644 (all) | 0.517 | 0.683 (all) | 0.535 |

## Per class F1, fine-tuned (strict)

### panoradent:test

| Class | Positives | MG1.5 F1 | MG2 F1 | MG1.5 recall | MG2 recall |
|---|---|---|---|---|---|
| caries | 98 | 0.479 | 0.564 | 0.408 | 0.582 |
| missing_tooth | 137 | 0.875 | 0.832 | 0.898 | 0.847 |
| root_canal_treated | 48 | 0.854 | 0.866 | 0.917 | 0.875 |
| impacted_tooth | 83 | 0.611 | 0.548 | 0.578 | 0.410 |
| periapical_lesion | 12 | 0.200 | 0.000 | 0.167 | 0.000 |
| retained_root | 42 | 0.419 | 0.433 | 0.310 | 0.500 |
| tooth_fracture | 7 | 0.000 | 0.000 | 0.000 | 0.000 |

### mopg7:all

| Class | Positives | MG1.5 F1 | MG2 F1 | MG1.5 recall | MG2 recall |
|---|---|---|---|---|---|
| caries | 792 | 0.406 | 0.493 | 0.385 | 0.583 |
| missing_tooth | 1120 | 0.768 | 0.764 | 0.960 | 0.907 |
| root_canal_treated | 603 | 0.757 | 0.791 | 0.902 | 0.786 |
| retained_root | 348 | 0.360 | 0.408 | 0.316 | 0.638 |

### dentalopg:all

| Class | Positives | MG1.5 F1 | MG2 F1 | MG1.5 recall | MG2 recall |
|---|---|---|---|---|---|
| caries | 869 | 0.458 | 0.403 | 0.364 | 0.327 |
| missing_tooth | 701 | 0.701 | 0.629 | 0.890 | 0.760 |
| root_canal_treated | 291 | 0.652 | 0.665 | 0.849 | 0.595 |
| impacted_tooth | 261 | 0.415 | 0.340 | 0.567 | 0.272 |
| periapical_lesion | 87 | 0.052 | 0.040 | 0.034 | 0.023 |
| retained_root | 403 | 0.315 | 0.291 | 0.199 | 0.208 |

## Caveats

- Fine-tuned differences are small (at most 0.06). The marginal CIs do not overlap in two places: MedGemma 2 has the higher macro-F1 on MOPG-7, and MedGemma 1.5 the higher micro-F1 on DentalOPG-1550 (its macro-F1 CIs only touch at 0.587). Everything else overlaps. One seed per model, and non-overlapping marginal CIs are not a paired test, so neither model is shown to be better overall.
- Visual tokens differ slightly: MedGemma 1.5 uses a fixed 256 per image; MedGemma 2 ran with a budget of 280 (264 in the first training example).
- MOPG-7 keeps a high score under shuffled images for both models (and its test split is used for the control, while the matched rows above use all of MOPG-7), so part of the MOPG-7 score reflects label prevalence rather than image content.
- Zero-shot MedGemma 2 fails the output format (invalid rate ≥ 0.98); its strict zero-shot numbers measure format compliance more than recognition.
- MedGemma 2 training needed `modeling.prepare_qlora` (frozen embeddings kept in bf16) to fit an L4; MedGemma 1.5 was trained with PEFT's default float32 upcast. LoRA settings were otherwise the same.
- DENTEX is not included (its source was unavailable).
