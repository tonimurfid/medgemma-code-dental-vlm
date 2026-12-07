# MedGemma 1.5 panoramic QLoRA: fine-tuned results (pano_mg15_s42)

Aggregate metrics only. Source: `pano_mg15_s42.json` on Drive (`ml-orchestrator/results/panoramic/`); per-image predictions are not in this repository.

- Model: `google/medgemma-1.5-4b-it` + LoRA adapter `pano_mg15_s42` (launcher commit `e0b60a3`), image mode `native`, 256 image tokens per image.
- Training: PanoraDent train 915 / val 191 images, 3 epochs (345 steps), sqrt_inverse sampling, Colab L4, 86.2 min, best eval loss 0.3162 (checkpoint-345), peak GPU memory 7.79 GiB allocated / 8.37 GiB reserved, 29,802,496 trainable parameters (1.183%).
- Zero-shot baseline and shuffled-image control: not run yet at the time of writing.

## Strict scoring

| Set | Images | Scored classes | Macro-F1 (95% CI) | Micro-F1 (95% CI) | Exact match | Invalid rate |
|---|---|---|---|---|---|---|
| panoradent:test | 189 | 7 (exact) | 0.491 (0.445–0.537) | 0.678 (0.644–0.711) | 0.201 | 0.000 |
| mopg7:all | 1941 | 3 (exact) | 0.644 (0.630–0.656) | 0.670 (0.658–0.682) | 0.294 | 0.000 |
| mopg7:all | 1941 | 4 (exact + approximate) | 0.573 (0.556–0.589) | 0.641 (0.628–0.652) | 0.240 | 0.000 |
| dentalopg:all | 1525 | 3 (exact) | 0.603 (0.587–0.621) | 0.606 (0.590–0.622) | 0.268 | 0.000 |
| dentalopg:all | 1525 | 6 (exact + approximate) | 0.432 (0.414–0.450) | 0.540 (0.525–0.555) | 0.150 | 0.000 |

Lenient scoring gives the same macro-F1 on all three sets (0.491 / 0.644 / 0.603 for the exact classes).

## Per class (strict)

### panoradent:test

| Class | Mapping | F1 | Precision | Recall | Specificity | Positives | Predicted |
|---|---|---|---|---|---|---|---|
| caries | exact | 0.479 | 0.580 | 0.408 | 0.681 | 98 | 69 |
| missing_tooth | exact | 0.875 | 0.854 | 0.898 | 0.596 | 137 | 144 |
| root_canal_treated | exact | 0.854 | 0.800 | 0.917 | 0.922 | 48 | 55 |
| impacted_tooth | exact | 0.611 | 0.649 | 0.578 | 0.755 | 83 | 74 |
| periapical_lesion | exact | 0.200 | 0.250 | 0.167 | 0.966 | 12 | 8 |
| retained_root | exact | 0.419 | 0.650 | 0.310 | 0.952 | 42 | 20 |
| tooth_fracture | exact | 0.000 | n/a | 0.000 | 1.000 | 7 | 0 |

### mopg7:all

| Class | Mapping | F1 | Precision | Recall | Specificity | Positives | Predicted |
|---|---|---|---|---|---|---|---|
| caries | exact | 0.406 | 0.428 | 0.385 | 0.646 | 792 | 712 |
| missing_tooth | exact | 0.768 | 0.640 | 0.960 | 0.264 | 1120 | 1679 |
| root_canal_treated | exact | 0.757 | 0.652 | 0.902 | 0.783 | 603 | 834 |
| retained_root | approximate | 0.360 | 0.418 | 0.316 | 0.904 | 348 | 263 |

### dentalopg:all

| Class | Mapping | F1 | Precision | Recall | Specificity | Positives | Predicted |
|---|---|---|---|---|---|---|---|
| caries | exact | 0.458 | 0.618 | 0.364 | 0.703 | 869 | 511 |
| missing_tooth | exact | 0.701 | 0.578 | 0.890 | 0.447 | 701 | 1080 |
| root_canal_treated | exact | 0.652 | 0.529 | 0.849 | 0.822 | 291 | 467 |
| impacted_tooth | approximate | 0.415 | 0.327 | 0.567 | 0.759 | 261 | 452 |
| periapical_lesion | approximate | 0.052 | 0.103 | 0.034 | 0.982 | 87 | 29 |
| retained_root | approximate | 0.315 | 0.762 | 0.199 | 0.978 | 403 | 105 |

## Notes

- MOPG-7 and DentalOPG-1550 are external sets (not used for training); PanoraDent test is the in-distribution test split.
- Rare classes are weak: tooth fracture was never predicted on PanoraDent test (7 positives) and periapical lesion has F1 0.20 (12 positives). Caries recall is 0.36–0.41 on all three sets.
- Missing tooth is over-predicted on the external sets (recall 0.89–0.96, specificity 0.26–0.45).
- Metrics are computed from generated label lists; no AUROC is available.
- Cross-dataset duplicate screen (dHash candidates confirmed by thumbnail correlation r >= 0.90): 0 confirmed duplicates between PanoraDent and MOPG-7 (11 candidates, max r 0.71) or DentalOPG-1550 (534 candidates, max r 0.69).
