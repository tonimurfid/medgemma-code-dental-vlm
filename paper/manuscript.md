---
title: "Fine-tuned MedGemma and a conventional classifier for panoramic radiograph findings: a comparison with external testing"
bibliography: references.bib
---

<!-- Source for paper/word/*.docx, built by scripts/build_word.py. Numbers: results/panoramic/paper_analysis.json. References: scripts/build_references.py. [TODO] marks open points. Author details are in title_page.md only, because the journal reviews double-blind. -->

## Abstract

We tested whether fine-tuned medical vision-language models recognise findings on dental panoramic radiographs better than a conventional classifier, and whether performance carries over to other datasets. MedGemma 1.5 4B and MedGemma 2 E4B were fine-tuned on 915 radiographs from the public PanoraDent dataset to report seven findings per image. They were compared with the unmodified models, with rules that ignore the image, and with a ResNet-50 trained on the same images. Each trained model was run with three seeds. Testing used the PanoraDent test split (189 radiographs) and, for three findings with matching labels, two external datasets (1,941 and 1,525 radiographs). All datasets came from Bangladesh. The main outcome, chosen after initial results were seen, was balanced accuracy averaged over findings (0.5 is chance). Without fine-tuning, neither MedGemma model exceeded chance. After fine-tuning, balanced accuracy on PanoraDent was 0.661 for MedGemma 1.5 and 0.636 for MedGemma 2, against 0.734 for ResNet-50. Over the three shared findings, every model was less accurate on both external datasets, by 0.032 to 0.228. ResNet-50 lost most on one dataset, largely because its decision thresholds did not transfer. External results for caries were close to chance for every model. Reporting every finding in every image gave a macro-F1 of up to 0.595. Fine-tuned MedGemma recognised some findings but did not replace a conventional classifier, and the ranking of models changed between datasets. Results from one dataset should not be taken as evidence of performance on another.

**Keywords** Panoramic radiography; Vision-language model; Deep learning; Convolutional neural network; External validation; Dental caries

## Introduction

Panoramic radiographs show the whole dentition in one image and are widely used in dental assessment, but overlapping structures make them hard to read. Deep learning systems trained for specific findings can do well on them. One system tested on 6,669 radiographs from the Netherlands, Brazil and Taiwan reached a mean area under the curve of 96.2% over eight findings, with no significant difference between internal and external test sets [@wang2025multinational]. Performance does not always carry over, however. Models for apical lesions trained on images from Berlin had a lower F1 score on images from Lucknow (32.7% against 54.1%) [@krois2021generalizability], and a detector for several dental conditions also declined on multi-centre external data [@muresanu2024automating]. The pattern is common in radiology: in a systematic review of 86 algorithms, 81% performed worse on external than on internal data [@yu2022external].

Vision-language models offer a different approach, in which one model answers in text and can be adapted to a new task with modest data. Several groups have built or tested such models for dentistry. General and medical models scored poorly on a benchmark of panoramic radiograph questions, where the best reached 41.45% accuracy, and fine-tuning improved a general model [@hao2025mmoral]. Later work added tool use and reinforcement learning [@fan2026oralgptplus], larger multimodal dental datasets [@meng2025dentvlm], small models that run on a phone [@bian2026pocketdentist] and tooth-level reports with a separate in-house test set [@li2026pandent]. One recent study of panoramic radiographs states that vision-language models still lag behind task-specific models on most individual tasks [@yu2026opgagent].

MedGemma is a family of open medical vision-language models intended as a starting point for fine-tuning, and its developers report that tuning it can work better than tuning its general-purpose base model when data are limited [@sellergren2026medgemma]. The published list of training data for MedGemma 2 does not mention dental radiographs [@medgemma2card]. MedGemma has already been tested on dental images. It was one of many unmodified models in two panoramic benchmarks [@hao2025mmoral; @li2026pandent], it was compared with a proprietary model on eight case reports [@elfadaly2026multimodal], and an earlier 4B version was one of 14 models in a benchmark in which compact models were fine-tuned with low-rank adapters [@bian2026pocketdentist]. That benchmark is the closest to our work: it includes grading bone loss and labelling several findings on panoramic radiographs. However, it tested models on held-out splits of the datasets used for tuning and did not report a convolutional baseline. In a search of arXiv, PubMed, Crossref and the web on 15 December 2026, we did not find a study that tested a fine-tuned MedGemma on external panoramic datasets and compared it with a conventional classifier trained on the same images. The search was not systematic, so such a study may exist.

Two further problems make results in this area hard to interpret. F1 scores depend on how common a finding is, so a high value may say little about what a model sees in the image [@maierhein2024metrics]. And many studies report a single training run, which hides variation between runs.

We therefore fine-tuned two generations of MedGemma on one public panoramic dataset and asked three questions. Does fine-tuning improve recognition of dental findings beyond chance and beyond rules that ignore the image? Does the improvement carry over to external datasets? And how do the models compare with a ResNet-50 trained on the same images?

## Materials and Methods

### Study design

We fine-tuned two open medical vision-language models on one public set of dental panoramic radiographs and tested them, without further tuning, on that dataset's held-out test split and on two external public datasets. We asked whether fine-tuning improves image-level recognition of dental findings, whether any improvement carries over to external data, and how the two model generations compare with each other and with a conventional image classifier (Fig. 1).

![**Fig. 1** Study design. Three models were trained on PanoraDent, each with three random seeds, and tested without further tuning on one in-domain and two external test sets. The unmodified MedGemma models were tested in the same way. AUROC, area under the receiver operating characteristic curve](figures/fig1_study_flow.png)

### Datasets and labels

All three datasets come from Bangladesh. We used PanoraDent v1 (1,295 radiographs from two hospitals in Sylhet; CC BY 4.0) [@panoradent2026] for training, model selection and in-domain testing, with its fixed split of 915 training, 191 validation and 189 test images. External testing used all labelled images of a multi-clinic dataset (1,941 radiographs from four centres in Tangail, Dhaka and Gaibandha; CC0) [@mopg2026], which we call MOPG-7 after the name of its archive file, and of the detection subset of DentalOPG-1550 v3 (1,525 radiographs; CC BY 4.0) [@dentalopg2026]. The DentalOPG record names a Bangladeshi university and annotation reviewer but not the clinics where the images were taken. [TODO: confirm with its authors.]

The datasets provide bounding boxes. We reduced these to image-level labels: an image was positive for a finding if it had at least one box of a corresponding source class. The label set had seven findings: caries, missing tooth, root canal treated tooth, impacted tooth (third molars only in PanoraDent), periapical lesion, retained root and tooth fracture. Source classes were matched by name and each match was graded as exact or approximate before evaluation. Each dataset was scored only on findings it annotates. The analyses reported here use exact matches: all seven findings for PanoraDent, and caries, missing tooth and root canal treated tooth for both external datasets.

We screened the external images for duplicates of PanoraDent images with a 64-bit difference hash (Hamming distance of 4 or less) and checked candidates by thumbnail correlation (threshold 0.90). There were 11 candidates in MOPG-7 and 534 in DentalOPG; none was confirmed (highest correlations 0.71 and 0.69). We did not compare the two external datasets with each other. Copies shared between training and test images are a known problem in public dental datasets [@jasim2026dentunity].

### Models and fine-tuning

We studied MedGemma 1.5 4B (`google/medgemma-1.5-4b-it`) [@sellergren2026medgemma15] and MedGemma 2 E4B (`google/medgemma-2-E4B-it`) [@medgemma2card]. Both received the radiograph and one fixed instruction that listed the seven findings and asked for those visible, in a fixed order and separated by semicolons, or "No listed findings". MedGemma 1.5 used 256 visual tokens per image; MedGemma 2 used its default budget of 280. Its developers used 1,120 tokens for single two-dimensional images in training and evaluation [@medgemma2card], so our setting gave it less image detail.

Each model was adapted with quantised low-rank adaptation (QLoRA) [@dettmers2023qlora]: 4-bit NF4 base weights and low-rank adapters (rank 16, alpha 32, dropout 0.05) on the language-model attention and feed-forward layers. The vision encoder was not adapted. Adapters had 29.8 million (MedGemma 1.5) and 34.9 million (MedGemma 2) trainable parameters. We trained for three epochs (345 optimiser steps) with a peak learning rate of 1e-4, a 3% warm-up, cosine decay and an effective batch size of eight. Images were sampled with replacement, with weights based on the inverse square root of finding frequency. The checkpoint with the lowest PanoraDent validation loss was kept. No test image was used for training or selection.

Each model was trained with three seeds (42, 43 and 44), which controlled adapter initialisation and image sampling. Five runs used an NVIDIA L4 GPU and one (MedGemma 1.5, seed 44) an A100. To fit MedGemma 2 on an L4, its frozen embedding tables stayed in bfloat16, whereas MedGemma 1.5 used the library default of 32-bit; this is a small technical difference between the two training set-ups.

### Comparators

The unmodified models were tested zero-shot with the same instruction. Because F1 depends on prevalence, we added two rules that ignore the image: reporting every finding in every image, and guessing each finding at its PanoraDent training prevalence (expected value).

As a conventional comparator we trained a ResNet-50 [@he2016resnet] with ImageNet [@deng2009imagenet] weights to predict the seven findings with independent sigmoid outputs and a binary cross-entropy loss. It used the same training images, the same sampling scheme and three seeds (42, 43 and 44), with images resized to 896 x 896 pixels. Training ran for 20 epochs with AdamW (batch size 16, peak learning rate 1e-4, weight decay 0.05) and random flips, small affine changes and brightness and contrast changes. All layers were trained. The epoch with the highest mean validation area under the receiver operating characteristic curve (AUROC) was kept, and one threshold per finding was chosen to maximise balanced accuracy on the PanoraDent validation split. We also report results at a fixed threshold of 0.5, because thresholds chosen on one dataset may not suit another. This secondary analysis was added after we saw the external results of the first seed.

### Outcomes and statistical analysis

For testing, the base weights were loaded in bfloat16 rather than 4-bit. Answers were generated greedily and read by a strict parser. An answer outside the requested format was invalid and counted as predicting no finding. As a secondary reading for zero-shot answers, a keyword parser also accepted free text.

The main outcome was balanced accuracy, the mean of sensitivity and specificity, averaged over findings [@brodersen2010balanced]; an image-independent rule scores 0.5. We also report macro-F1 and micro-F1. We chose balanced accuracy as the main outcome after seeing that the image-independent rules reached high F1 scores, so this choice was not prespecified.

The external datasets share only three findings with PanoraDent. To measure the change from in-domain to external data, we therefore also averaged balanced accuracy over those three findings on every dataset. This analysis was added while the Discussion was being written. The in-domain and external image samples were resampled independently for it.

We calculated 95% percentile intervals from 5,000 bootstrap samples of images. Model comparisons were paired, using the same resampled images for both models. For the main estimates we averaged each metric over the three seeds within each bootstrap sample. These intervals therefore describe uncertainty from the images, not from retraining; we report the standard deviation (SD) over seeds separately. Intervals were not adjusted for multiple comparisons.

To test whether predictions depended on the image, we gave each case the radiograph of another case from the same dataset and kept the original labels. This control used seed 42 on the PanoraDent test split (n = 189) and the MOPG-7 test split (n = 198), and was compared with the correctly matched images of the same cases.

### Ethics

This study used only public, de-identified datasets and involved no contact with patients. The record of the MOPG-7 dataset reports approval by the research ethics committee of the releasing university [@mopg2026]. [TODO: state the decision of the authors' own institution, for example that no approval was required.]

### Use of artificial intelligence tools

Claude (Anthropic), an AI assistant based on a large language model, was used to write the analysis code, run the training and evaluation jobs, search the literature, prepare the figures and draft the manuscript. [TODO: add only once it is true: "The authors checked the code, results, references and text, revised the manuscript, and take full responsibility for its content."]

## Results

### Fine-tuning improved recognition on all three datasets

Without fine-tuning, neither model performed above chance (balanced accuracy 0.496 to 0.505; Table 1, Fig. 2). The two failed differently. MedGemma 1.5 always followed the answer format but barely responded to the image: it gave a single answer for all 189 PanoraDent test images and only two distinct answers on each external dataset. MedGemma 2 answered in free text, so more than 98% of its answers were invalid under strict parsing. Reading that text with the keyword parser did not help (balanced accuracy 0.502, 0.484 and 0.485).

After fine-tuning, balanced accuracy was 0.661 for MedGemma 1.5 and 0.636 for MedGemma 2 on the PanoraDent test split. On external data it was 0.665 (MOPG-7) and 0.675 (DentalOPG) for MedGemma 1.5, and 0.683 and 0.621 for MedGemma 2. The external averages cover three findings rather than seven, so they cannot be compared directly with the in-domain averages; Table 5 gives a like-for-like comparison.

**Table 1. Balanced accuracy, averaged over findings (95% CI).** Fine-tuned values are means of three seeds.

| Dataset | Model | Zero-shot | Fine-tuned | Seed SD |
|---|---|---|---|---|
| PanoraDent test (n = 189) | MedGemma 1.5 | 0.500 (0.500 to 0.500) | 0.661 (0.641 to 0.682) | 0.009 |
| | MedGemma 2 | 0.501 (0.497 to 0.506) | 0.636 (0.618 to 0.653) | 0.006 |
| MOPG-7 (n = 1,941) | MedGemma 1.5 | 0.498 (0.496 to 0.499) | 0.665 (0.656 to 0.675) | 0.008 |
| | MedGemma 2 | 0.502 (0.500 to 0.504) | 0.683 (0.674 to 0.693) | 0.015 |
| DentalOPG (n = 1,525) | MedGemma 1.5 | 0.496 (0.487 to 0.503) | 0.675 (0.664 to 0.687) | 0.009 |
| | MedGemma 2 | 0.505 (0.501 to 0.509) | 0.621 (0.608 to 0.634) | 0.011 |

![**Fig. 2** Balanced accuracy of all models. Large markers show the estimate, averaged over three seeds for trained models, and bars the 95% bootstrap confidence interval, which the marker hides where it is narrow. Small vertical lines show each training seed. Panel a covers all seven findings; panels b to d cover caries, missing tooth and root canal treated tooth, so they can be compared. Open markers are models without fine-tuning](figures/fig2_balanced_accuracy.png)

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

Swapping the radiographs (Fig. 3) reduced balanced accuracy from 0.654 to 0.491 for MedGemma 1.5 and from 0.632 to 0.504 for MedGemma 2 on PanoraDent, and from 0.645 to 0.516 and from 0.681 to 0.540 on MOPG-7. The paired reductions were 0.128 to 0.162, and every 95% CI excluded zero. Macro-F1 on MOPG-7 was still 0.517 and 0.535 with the wrong images, which again shows how strongly F1 reflects prevalence.

![**Fig. 3** Shuffled-image control for the fine-tuned models (seed 42): a balanced accuracy, b macro-F1. Filled markers show results with the matching radiograph and open markers with the radiograph of another case; bars are 95% bootstrap confidence intervals. Balanced accuracy fell towards chance when the images were swapped. PanoraDent test, n = 189; MOPG-7 test split, n = 198](figures/fig3_shuffled_control.png)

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

### Every model lost accuracy on external data

When the same three findings were averaged on every dataset, balanced accuracy was lower on both external datasets for every model (Table 5). MedGemma 1.5 lost 0.076 on MOPG-7 and 0.066 on DentalOPG. MedGemma 2 lost 0.032 and 0.094. The largest loss was for ResNet-50 on DentalOPG with validation thresholds (0.228); with a threshold of 0.5 it was 0.096, close to that of MedGemma 2.

On these three findings, the in-domain advantage of ResNet-50 over MedGemma 1.5 was small and uncertain (MedGemma 1.5 minus ResNet-50, -0.017; 95% CI -0.052 to +0.017). Its clearer advantage over all seven findings therefore came mainly from the other four, which the external datasets could not test.

**Table 5. Balanced accuracy over caries, missing tooth and root canal treated tooth only (95% CI, means of three seeds), and change from the PanoraDent test split.**

| Model | PanoraDent test | MOPG-7 | DentalOPG | Change, MOPG-7 | Change, DentalOPG |
|---|---|---|---|---|---|
| MedGemma 1.5 | 0.742 (0.710 to 0.773) | 0.665 (0.656 to 0.675) | 0.675 (0.664 to 0.687) | -0.076 (-0.109 to -0.043) | -0.066 (-0.100 to -0.032) |
| MedGemma 2 | 0.716 (0.686 to 0.745) | 0.683 (0.674 to 0.693) | 0.621 (0.608 to 0.634) | -0.032 (-0.063 to -0.001) | -0.094 (-0.126 to -0.062) |
| ResNet-50, validation thresholds | 0.759 (0.730 to 0.786) | 0.687 (0.679 to 0.695) | 0.531 (0.525 to 0.536) | -0.072 (-0.101 to -0.043) | -0.228 (-0.256 to -0.200) |
| ResNet-50, threshold 0.5 | 0.734 (0.706 to 0.761) | 0.698 (0.690 to 0.706) | 0.638 (0.628 to 0.648) | -0.036 (-0.064 to -0.006) | -0.096 (-0.125 to -0.067) |

## Discussion

Fine-tuning moved both MedGemma models from chance to moderate accuracy, and the shuffled-image control showed that their answers depended on the radiograph. They did not, however, replace a conventional classifier. ResNet-50 was more accurate on the dataset it was trained on, every model was less accurate on external data, and no model was best on all three datasets.

### Comparison with a conventional classifier

The in-domain advantage of ResNet-50 agrees with a small study of brain tumour classification, in which convolutional networks outperformed a fine-tuned vision-language model [@liu2025cnnllm], and with the report that vision-language models lag behind specialised models on panoramic tasks [@yu2026opgagent]. Two details qualify it. The advantage over MedGemma 1.5 came mainly from findings that the external datasets could not test, and it was smaller and uncertain at a fixed threshold of 0.5. The comparison also covers one task, image-level recognition of listed findings. It says nothing about report writing or question answering, which a classifier cannot do.

Several features of our set-up may have held MedGemma back: the vision encoder was not adapted, training lasted only three epochs, and images were represented by 256 or 280 visual tokens, whereas ResNet-50 was trained end to end on 896 x 896 pixel images. Small lesions may be lost at that level of detail. We did not test these explanations.

### Transfer to other datasets

On DentalOPG the order of the models was reversed, but this should not be read as evidence that MedGemma is more robust in general. On MOPG-7 ResNet-50 was slightly better than MedGemma 1.5 and not clearly different from MedGemma 2. On DentalOPG it still ranked images with root canal treated teeth well, but thresholds chosen on PanoraDent flagged almost every image. Thresholds are known to move away from their optimum when the frequency of a condition changes between development and use [@godau2023prevalence]. Frequency alone is unlikely to explain our result, because root canal treated teeth were about as common in DentalOPG (19%) as in the PanoraDent test split (25%). Differences in image appearance are another possible cause; the DentalOPG images had been stretched to a square. With a threshold of 0.5, most of the gap closed, leaving a small advantage for MedGemma 1.5 and none for MedGemma 2.

In practice, a classifier's thresholds would need checking on local images before use. MedGemma as used here has no threshold to adjust. That avoids this particular failure, but it also means that its balance between missed findings and false alarms cannot be tuned. That balance was often poor: for missing teeth, specificity was 0.27 to 0.60.

The change in ranking also matters for how studies are designed. With only PanoraDent, we would have concluded that ResNet-50 was clearly best; with only DentalOPG, that MedGemma 1.5 was. The two MedGemma generations also changed order between datasets, and on MOPG-7 the sign of their macro-F1 difference depended on the training seed.

### Differences between findings

Root canal fillings are dense and distinct, and all models recognised them well in-domain. Caries was close to chance externally for every model, including ResNet-50. This is consistent with the limits of the image type: panoramic radiographs are less accurate than bitewing radiographs for caries between teeth [@akarslan2008comparison; @kamburoglu2012proximal], and early lesions are often missed even on other dental radiographs [@schwendicke2015caries]. Caries was also the only one of eight findings for which agreement between an AI system and the reference was significantly lower than agreement between human readers in a multinational study [@wang2025multinational]. That system nevertheless reached an area under the curve of 83.0% for caries, so our result is not a ceiling. Image-level labels, the small training set and differences in how annotators defined caries may all have contributed.

### Choice of metric

Reporting every finding in every image gave a macro-F1 of up to 0.595. A fine-tuned model with a macro-F1 of 0.67 on MOPG-7 therefore looks stronger than it is. We recommend reporting the score of an image-independent rule next to F1, together with a measure that does not depend on prevalence, in line with guidance to choose metrics according to the properties of the data [@maierhein2024metrics]. Shuffling the images is a cheap additional check.

### Limitations

- **Same country.** All three datasets come from Bangladesh, and the two external datasets were released by researchers at the same university. We tested transfer between datasets and clinics, not between countries. We did not check the two external datasets for images in common.
- **DENTEX not tested.** We planned to include DENTEX [@hamamci2023dentex] as a fourth dataset but could not complete its download and processing. Its images come from three hospitals in Türkiye, so it would have been our only test of transfer to another country.
- **Labels.** Image-level labels were derived from bounding boxes, and a missing box was read as absence of the finding. Definitions and annotators differed between datasets, so part of the external loss may reflect labels rather than models.
- **Choices made after seeing results.** Balanced accuracy was chosen as the main outcome after we saw the F1 scores of the image-independent rules. The fixed 0.5 threshold and the comparison over three shared findings were also added later.
- **Few seeds.** Three seeds give only a rough estimate of variation from retraining, and the confidence intervals do not include it.
- **Few findings externally.** Only three findings had exactly matching labels in the external datasets. Tooth fracture and periapical lesion were rare in the PanoraDent test split (seven and 12 images).
- **Unequal comparison.** ResNet-50 was trained end to end for 20 epochs with augmentation; MedGemma was trained for three epochs with a frozen vision encoder. MedGemma 2 received fewer visual tokens than its developers used. We tested one prompt and one conventional architecture.
- **No probabilities from MedGemma.** Area under the curve and threshold changes could be studied only for ResNet-50.
- **Patients.** PanoraDent and DentalOPG provide no patient identifiers, so several images of one patient could not be grouped or kept within one split.
- **Image quality.** DentalOPG images were distributed after being stretched to 640 x 640 pixels.
- **Shuffled-image control.** It covered one seed and two of the three datasets.
- **No clinical comparison.** We did not compare the models with dentists, and the results do not support clinical use.

## Conclusions

Fine-tuned MedGemma recognised some dental findings on panoramic radiographs, but it did not replace a conventional classifier trained on the same images. Every model lost accuracy on external data, and the best model depended on the dataset. Studies of this kind should include a conventional baseline, an image-independent rule and more than one external dataset, ideally from different countries.

## References

::: {#refs}
:::
