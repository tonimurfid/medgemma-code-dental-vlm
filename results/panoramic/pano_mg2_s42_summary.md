# MedGemma 2 E4B panoramic QLoRA: results (pano_mg2_s42)

Aggregate metrics only; per-image predictions stay on Drive (`ml-orchestrator/results/panoramic/`).

- Model: `google/medgemma-2-E4B-it` + LoRA adapter `pano_mg2_s42`, launcher commit `343dcf0`, image mode `native`, visual token budget 280 (264 image tokens in the first training example).
- Training: PanoraDent train 915 / val 191 images, 3 epochs (345 steps), sqrt_inverse sampling, Colab L4, 68.9 min, best eval loss 0.3455 (checkpoint-250), peak GPU memory 10.54 GiB allocated / 10.98 GiB reserved, 34,881,536 trainable parameters (0.622%). The 3,489,660,928 frozen embedding parameters were kept in bf16 (`modeling.prepare_qlora`), which is what lets the model fit a 22 GiB L4.

## Macro-F1, strict scoring, exact classes (95% bootstrap CI)

| Set | Fine-tuned | Zero-shot (strict) | Zero-shot (lenient) |
|---|---|---|---|
| panoradent:test | 0.463 (0.434–0.490) | 0.031 (0.000–0.068) | 0.230 (0.203–0.265) |
| mopg7:all | 0.683 (0.670–0.696) | 0.013 (0.004–0.023) | 0.400 (0.386–0.413) |
| dentalopg:all | 0.566 (0.544–0.587) | 0.021 (0.007–0.039) | 0.415 (0.396–0.436) |

| Set | Fine-tuned micro-F1 | Fine-tuned invalid rate | Zero-shot invalid rate |
|---|---|---|---|
| panoradent:test | 0.660 | 0.000 | 0.984 |
| mopg7:all | 0.681 | 0.000 | 0.996 |
| dentalopg:all | 0.546 | 0.000 | 0.996 |

Shuffled-image control (fine-tuned adapter, images shuffled across examples):

| Set | Macro-F1 | Micro-F1 |
|---|---|---|
| panoradent:test | 0.307 | 0.494 |
| mopg7:test | 0.535 | 0.563 |

## Per class, fine-tuned (strict)

### panoradent:test

| Class | Mapping | F1 | Precision | Recall | Specificity | Positives | Predicted |
|---|---|---|---|---|---|---|---|
| caries | exact | 0.564 | 0.548 | 0.582 | 0.484 | 98 | 104 |
| missing_tooth | exact | 0.832 | 0.817 | 0.847 | 0.500 | 137 | 142 |
| root_canal_treated | exact | 0.866 | 0.857 | 0.875 | 0.950 | 48 | 49 |
| impacted_tooth | exact | 0.548 | 0.829 | 0.410 | 0.934 | 83 | 41 |
| periapical_lesion | exact | 0.000 | n/a | 0.000 | 1.000 | 12 | 0 |
| retained_root | exact | 0.433 | 0.382 | 0.500 | 0.769 | 42 | 55 |
| tooth_fracture | exact | 0.000 | n/a | 0.000 | 1.000 | 7 | 0 |

### mopg7:all

| Class | Mapping | F1 | Precision | Recall | Specificity | Positives | Predicted |
|---|---|---|---|---|---|---|---|
| caries | exact | 0.493 | 0.427 | 0.583 | 0.460 | 792 | 1082 |
| missing_tooth | exact | 0.764 | 0.659 | 0.907 | 0.361 | 1120 | 1541 |
| root_canal_treated | exact | 0.791 | 0.797 | 0.786 | 0.910 | 603 | 595 |
| retained_root | approximate | 0.408 | 0.300 | 0.638 | 0.674 | 348 | 741 |

### dentalopg:all

| Class | Mapping | F1 | Precision | Recall | Specificity | Positives | Predicted |
|---|---|---|---|---|---|---|---|
| caries | exact | 0.403 | 0.524 | 0.327 | 0.607 | 869 | 542 |
| missing_tooth | exact | 0.629 | 0.537 | 0.760 | 0.442 | 701 | 993 |
| root_canal_treated | exact | 0.665 | 0.755 | 0.595 | 0.955 | 291 | 229 |
| impacted_tooth | approximate | 0.340 | 0.452 | 0.272 | 0.932 | 261 | 157 |
| periapical_lesion | approximate | 0.040 | 0.167 | 0.023 | 0.993 | 87 | 12 |
| retained_root | approximate | 0.291 | 0.483 | 0.208 | 0.920 | 403 | 174 |

## Notes

- Zero-shot MedGemma 2 almost never answers in the requested label-list format (invalid rate 0.98–1.00 under strict parsing); lenient parsing recovers part of the signal. The zero-shot run also took 4.4 h on an L4, most of this run's compute units.
- The shuffled-image control drops PanoraDent test from the matched score to the value above, so the model uses the image; the MOPG-7 test score stays high, which points to a strong label prior on that set.
- See `comparison_mg15_vs_mg2.md` for MedGemma 1.5 vs 2.
