# Fine-tuning MedGemma for panoramic radiograph findings: external validation and the limits of F1

*Working title. Draft of Methods and Results only. Numbers come from `results/panoramic/paper_analysis.json`
and the dataset summaries. `[TODO]` marks anything not yet done or checked.*

## Methods

### Study design

We fine-tuned two open medical vision-language models on one public set of dental panoramic radiographs and tested them, without further tuning, on that dataset's held-out test split and on two external public datasets. We asked whether fine-tuning improves image-level recognition of dental findings, whether any improvement carries over to external data, and how the two model generations compare with each other and with a conventional image classifier.

### Datasets and labels

We used PanoraDent v1 (1,295 radiographs from two hospitals; CC BY 4.0) for training, model selection and in-domain testing, with its fixed split of 915 training, 191 validation and 189 test images. External testing used all labelled images of the multi-clinic MOPG-7 v1 dataset (1,941 radiographs from four centres; CC0) and of the detection subset of DentalOPG-1550 v3 (1,525 radiographs; CC BY 4.0). [TODO: cite the three dataset records and articles; confirm the country of origin of each.]

The datasets provide bounding boxes. We reduced these to image-level labels: an image was positive for a finding if it had at least one box of a corresponding source class. The label set had seven findings: caries, missing tooth, root canal treated tooth, impacted tooth, periapical lesion, retained root and tooth fracture. Source classes were matched by name and each match was graded as exact or approximate before evaluation. Each dataset was scored only on findings it annotates. The analyses reported here use exact matches: all seven findings for PanoraDent, and caries, missing tooth and root canal treated tooth for both external datasets.

We screened the external images for duplicates of PanoraDent images with a 64-bit difference hash (Hamming distance of 4 or less) and checked candidates by thumbnail correlation (threshold 0.90). There were 11 candidates in MOPG-7 and 534 in DentalOPG; none was confirmed (highest correlations 0.71 and 0.69).

### Models and fine-tuning

We studied MedGemma 1.5 4B (`google/medgemma-1.5-4b-it`) and MedGemma 2 E4B (`google/medgemma-2-E4B-it`). Both received the radiograph and one fixed instruction that listed the seven findings and asked for those visible, in a fixed order and separated by semicolons, or "No listed findings". MedGemma 1.5 used 256 visual tokens per image; MedGemma 2 used a budget of 280.

Each model was adapted with QLoRA: 4-bit NF4 base weights and low-rank adapters (rank 16, alpha 32, dropout 0.05) on the language-model attention and feed-forward layers. The vision encoder was not adapted. Adapters had 29.8 million (MedGemma 1.5) and 34.9 million (MedGemma 2) trainable parameters. We trained for three epochs (345 optimiser steps) with a peak learning rate of 1e-4, a 3% warm-up, cosine decay and an effective batch size of eight. Images were sampled with replacement, with weights based on the inverse square root of finding frequency. The checkpoint with the lowest PanoraDent validation loss was kept. No test image was used for training or selection.

Each model was trained with three seeds (42, 43 and 44), which controlled adapter initialisation and image sampling. Five runs used an NVIDIA L4 GPU and one (MedGemma 1.5, seed 44) an A100. To fit MedGemma 2 on an L4, its frozen embedding tables stayed in bfloat16, whereas MedGemma 1.5 used the library default of 32-bit; this is a small technical difference between the two training set-ups.

### Comparators

The unmodified models were tested zero-shot with the same instruction. Because F1 depends on prevalence, we added two rules that ignore the image: reporting every finding in every image, and guessing each finding at its PanoraDent training prevalence (expected value).

As a conventional comparator we trained a ResNet-50 with ImageNet weights to predict the seven findings with independent sigmoid outputs and a binary cross-entropy loss. It used the same training images, the same sampling scheme and three seeds (42, 43 and 44), with images resized to 896 x 896 pixels. Training ran for 20 epochs with AdamW (batch size 16, peak learning rate 1e-4, weight decay 0.05) and random flips, small affine changes and brightness and contrast changes. All layers were trained. The epoch with the highest mean validation area under the receiver operating characteristic curve (AUROC) was kept, and one threshold per finding was chosen to maximise balanced accuracy on the PanoraDent validation split. We also report results at a fixed threshold of 0.5, because thresholds chosen on one dataset may not suit another. This secondary analysis was added after we saw the external results of the first seed.

### Outcomes and statistical analysis

For testing, the base weights were loaded in bfloat16 rather than 4-bit. Answers were generated greedily and read by a strict parser. An answer outside the requested format was invalid and counted as predicting no finding. As a secondary reading for zero-shot answers, a keyword parser also accepted free text.

The main outcome was balanced accuracy, the mean of sensitivity and specificity, averaged over findings; an image-independent rule scores 0.5. We also report macro-F1 and micro-F1. We chose balanced accuracy as the main outcome after seeing that the image-independent rules reached high F1 scores, so this choice was not prespecified.

We calculated 95% percentile intervals from 5,000 bootstrap samples of images. Model comparisons were paired, using the same resampled images for both models. For the main estimates we averaged each metric over the three seeds within each bootstrap sample. These intervals therefore describe uncertainty from the images, not from retraining; we report the standard deviation (SD) over seeds separately. Intervals were not adjusted for multiple comparisons.

To test whether predictions depended on the image, we gave each case the radiograph of another case from the same dataset and kept the original labels. This control used seed 42 on the PanoraDent test split (n = 189) and the MOPG-7 test split (n = 198), and was compared with the correctly matched images of the same cases.

## Results

### Fine-tuning improved recognition on all three datasets

Without fine-tuning, neither model performed above chance (balanced accuracy 0.496 to 0.505; Table 1). The two failed differently. MedGemma 1.5 always followed the answer format but barely responded to the image: it gave a single answer for all 189 PanoraDent test images and only two distinct answers on each external dataset. MedGemma 2 answered in free text, so more than 98% of its answers were invalid under strict parsing. Reading that text with the keyword parser did not help (balanced accuracy 0.502, 0.484 and 0.485).

After fine-tuning, balanced accuracy was 0.661 for MedGemma 1.5 and 0.636 for MedGemma 2 on the PanoraDent test split. It was similar on external data for MedGemma 1.5 (MOPG-7 0.665; DentalOPG 0.675) and for MedGemma 2 on MOPG-7 (0.683), and lower for MedGemma 2 on DentalOPG (0.621). The external averages cover three findings rather than seven, so they should not be compared directly with the in-domain average.

**Table 1. Balanced accuracy, averaged over findings (95% CI).** Fine-tuned values are means of three seeds.

| Dataset | Model | Zero-shot | Fine-tuned | Seed SD |
|---|---|---|---|---|
| PanoraDent test (n = 189) | MedGemma 1.5 | 0.500 (0.500 to 0.500) | 0.661 (0.641 to 0.682) | 0.009 |
| | MedGemma 2 | 0.501 (0.497 to 0.506) | 0.636 (0.618 to 0.653) | 0.006 |
| MOPG-7 (n = 1,941) | MedGemma 1.5 | 0.498 (0.496 to 0.499) | 0.665 (0.656 to 0.675) | 0.008 |
| | MedGemma 2 | 0.502 (0.500 to 0.504) | 0.683 (0.674 to 0.693) | 0.015 |
| DentalOPG (n = 1,525) | MedGemma 1.5 | 0.496 (0.487 to 0.503) | 0.675 (0.664 to 0.687) | 0.009 |
| | MedGemma 2 | 0.505 (0.501 to 0.509) | 0.621 (0.608 to 0.634) | 0.011 |

### F1 overstated performance

Reporting every finding in every image gave a macro-F1 of 0.442 on PanoraDent, 0.595 on MOPG-7 and 0.559 on DentalOPG (Table 2). The fine-tuned models exceeded this rule by only 0.012 to 0.079. For MedGemma 2 on DentalOPG, micro-F1 (0.556) was below that of the rule (0.578).

**Table 2. Macro-F1 (95% CI) against a rule that reports every finding.**

| Dataset | Always present | MedGemma 1.5 | MedGemma 2 |
|---|---|---|---|
| PanoraDent test | 0.442 | 0.501 (0.470 to 0.528) | 0.454 (0.424 to 0.480) |
| MOPG-7 | 0.595 | 0.668 (0.656 to 0.679) | 0.674 (0.662 to 0.686) |
| DentalOPG | 0.559 | 0.608 (0.591 to 0.624) | 0.574 (0.555 to 0.593) |

### Performance differed widely between findings

Root canal treated teeth were recognised best, with balanced accuracy of 0.91 to 0.93 on PanoraDent and 0.77 to 0.85 on the external datasets (Table 3). Missing teeth were intermediate (0.61 to 0.73): sensitivity was high (0.71 to 0.95) but specificity was low (0.27 to 0.60). Caries stayed close to chance everywhere (0.49 to 0.57), although it was present in 41% to 57% of images and was the second most common finding in the training data.

On the PanoraDent test split, the other findings had balanced accuracies of 0.68 and 0.67 (impacted tooth, MedGemma 1.5 and 2), 0.68 and 0.62 (retained root) and 0.55 and 0.52 (periapical lesion). No run reported a tooth fracture. Only 12 test images had a periapical lesion and seven a fracture, so these two estimates are imprecise.

**Table 3. Balanced accuracy for findings annotated in all three datasets (95% CI, mean of three seeds).**

| Finding | Model | PanoraDent test | MOPG-7 | DentalOPG |
|---|---|---|---|---|
| Caries | MedGemma 1.5 | 0.569 (0.513 to 0.625) | 0.542 (0.524 to 0.559) | 0.517 (0.498 to 0.538) |
| | MedGemma 2 | 0.553 (0.502 to 0.605) | 0.529 (0.512 to 0.546) | 0.486 (0.466 to 0.507) |
| Missing tooth | MedGemma 1.5 | 0.729 (0.667 to 0.791) | 0.611 (0.597 to 0.626) | 0.665 (0.646 to 0.684) |
| | MedGemma 2 | 0.684 (0.621 to 0.745) | 0.674 (0.659 to 0.690) | 0.607 (0.586 to 0.627) |
| Root canal treated | MedGemma 1.5 | 0.926 (0.891 to 0.958) | 0.843 (0.828 to 0.858) | 0.843 (0.821 to 0.865) |
| | MedGemma 2 | 0.910 (0.864 to 0.951) | 0.847 (0.831 to 0.864) | 0.770 (0.744 to 0.797) |

### Neither model was better on every dataset

Averaged over seeds, MedGemma 1.5 had higher balanced accuracy on PanoraDent (difference, MedGemma 2 minus MedGemma 1.5, -0.026; 95% CI -0.046 to -0.006) and DentalOPG (-0.054; -0.067 to -0.041). MedGemma 2 was higher on MOPG-7 (+0.018; +0.008 to +0.028). The direction of the balanced accuracy difference was the same for all three seeds on each dataset. Macro-F1 was less stable: on MOPG-7 the difference was +0.039, -0.049 and +0.030 for seeds 42, 43 and 44, so a single training run could have supported either conclusion.

### Predictions depended on the image

Swapping the radiographs reduced balanced accuracy from 0.654 to 0.491 for MedGemma 1.5 and from 0.632 to 0.504 for MedGemma 2 on PanoraDent, and from 0.645 to 0.516 and from 0.681 to 0.540 on MOPG-7. The paired reductions were 0.128 to 0.162, and every 95% CI excluded zero. Macro-F1 on MOPG-7 was still 0.517 and 0.535 with the wrong images, which again shows how strongly F1 reflects prevalence.

### A conventional classifier was better in-domain, but its thresholds did not transfer to DentalOPG

On the PanoraDent test split, ResNet-50 had higher balanced accuracy (0.734; 95% CI 0.700 to 0.765) than MedGemma 1.5 and MedGemma 2 (Table 4). On MOPG-7 it scored 0.687, slightly above MedGemma 1.5 and not clearly different from MedGemma 2. On DentalOPG it fell to 0.531, below both fine-tuned models.

Most of this fall came from the decision thresholds. For root canal treated teeth on DentalOPG, ResNet-50 still ranked images well (AUROC 0.889), but at the PanoraDent thresholds it flagged almost every image (sensitivity 0.994, specificity 0.050). With a fixed threshold of 0.5, its balanced accuracy on DentalOPG was 0.638: below MedGemma 1.5 and slightly above MedGemma 2. Its macro AUROC was also lower on DentalOPG (0.695) than on MOPG-7 (0.783), so poorer ranking contributed as well.

Caries was difficult for ResNet-50 too, with an AUROC of 0.611 on PanoraDent, 0.588 on MOPG-7 and 0.484 on DentalOPG.

**Table 4. Balanced accuracy of ResNet-50, and paired difference of each fine-tuned MedGemma model minus ResNet-50 (95% CI, means of three seeds).**

| Dataset | ResNet-50 threshold | ResNet-50 | MedGemma 1.5 minus ResNet-50 | MedGemma 2 minus ResNet-50 |
|---|---|---|---|---|
| PanoraDent test | Validation | 0.734 | -0.072 (-0.103 to -0.039) | -0.098 (-0.130 to -0.065) |
| | Fixed 0.5 | 0.681 | -0.020 (-0.043 to +0.003) | -0.046 (-0.067 to -0.024) |
| MOPG-7 | Validation | 0.687 | -0.021 (-0.031 to -0.011) | -0.003 (-0.014 to +0.008) |
| | Fixed 0.5 | 0.698 | -0.033 (-0.043 to -0.023) | -0.015 (-0.025 to -0.004) |
| DentalOPG | Validation | 0.531 | +0.144 (+0.133 to +0.156) | +0.091 (+0.078 to +0.104) |
| | Fixed 0.5 | 0.638 | +0.037 (+0.025 to +0.049) | -0.017 (-0.030 to -0.003) |

## Limitations to carry into the Discussion

- Image-level labels derived from boxes; a missing box was read as absence. Definitions and annotators differ between datasets.
- PanoraDent and DentalOPG provide no patient identifiers, so images of one patient could not be grouped.
- DentalOPG images were distributed after being stretched to 640 x 640 pixels.
- Three seeds give only a rough estimate of variation from retraining.
- Balanced accuracy was chosen as the main outcome after seeing results.
- The vision encoder was not adapted, and only one prompt was tested.
- ResNet-50 and MedGemma differ in more than architecture: ResNet-50 was trained end to end for 20 epochs with augmentation, MedGemma for three epochs with a frozen vision encoder.
- MedGemma gives no probabilities here, so AUROC and threshold changes could be studied only for ResNet-50.
- The shuffled-image control covered one seed and two datasets.
- A planned fourth dataset (DENTEX) could not be processed and was not evaluated.
