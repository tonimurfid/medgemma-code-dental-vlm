# Next experiment: uncertainty and multi-label class sampling

## Existing validation evidence

All comparisons use the same V2 validation set: 983 visits, 586 patients, 66
multi-target visits. MedGemma set generation reached macro F1 0.3897, CLIP's
visual linear probe 0.4114, and shuffled-image MedGemma 0.0840. These are single
trained-model results on repeatedly inspected validation data. The corrected
binary-answer run reached 0.3200 and will not be developed further in this step.

## Stage 1: uncertainty from saved predictions (CPU)

Run paired patient-cluster bootstrap, 2,000 draws, seed 42, percentile 95% intervals.
Each draw samples 586 patients with replacement and retains every visit of each
selected patient, including repeated copies when a patient is drawn repeatedly.
Metrics are visit-weighted, not averages of patient-level F1. The same resampled
patients are used for both models. Class order is fixed at six and absent-class
F1 is zero in a draw. Invalid generations are empty predictions for F1 and wrong
for exact accuracy, consistent with the evaluator.

Compare CLIP minus existing MedGemma, and matched-image minus shuffled-image
MedGemma. Alignment requires identical visit IDs, patient assignments and true
label sets; the script fails instead of silently taking an intersection.

Intervals describe sampling uncertainty conditional on the fitted models. They
do not measure training-seed variability, prove clinical grounding, or account
for the many validation-guided design decisions already made. An interval
including zero means evidence for a difference is inconclusive, not equivalence.

## Stage 2: one controlled training pair (GPU)

Question: does train-only class-aware sampling improve minority recall and
macro F1 without unacceptable loss of precision or valid outputs?

Train two fresh adapters from the same MedGemma base model:

| Setting | Reference | Intervention |
| --- | --- | --- |
| Manifest | V2 | V2 |
| Views | Existing selected maximum two | Same |
| Output | Condition-name set | Same |
| Seed | 42 before LoRA initialization | Same |
| Learning rate / epochs | 1e-4 / 2 | Same |
| LoRA | r=16, alpha=32, dropout=0.05, language projections | Same |
| Sampling | Natural visit shuffle | Square-root inverse class-frequency weights |
| Visits drawn per epoch | N | N, with replacement |
| Checkpoint selection | Natural-distribution validation loss | Same |

The intervention assigns a positive visit the **mean** of the inverse square
roots of its positive-class training counts. An empty-target visit receives the
inverse square root of the count of empty-target training visits. Taking the
mean avoids automatically multiplying weight by the number of diagnoses. This
does not guarantee equal class marginals or balance label combinations. Expected
class, empty-target and multi-target sampling frequencies are printed and saved.
Repeated exposure to scarce positive visits can cause overfitting.

Seeding is now explicit before model/LoRA initialization. Earlier training set
the Trainer seed only after constructing the model. A new natural reference is
therefore included so the sampling comparison has consistent initialization.
The old natural model remains the historical baseline. A seed is not a guarantee
of bitwise GPU determinism.

Primary metric: validation macro F1. Secondary: micro F1, each class's precision,
recall and F1, exact-set accuracy, invalid rate, output cardinality and multi-target
exact matches. Lower validation loss alone does not establish improved recognition.
Run paired bootstrap for balanced minus natural and balanced minus CLIP afterward.
Do not select a model on test performance.

## Execution and safeguards

`bash scripts/run_sampling_study.sh analysis` runs Stage 1 only.
`bash scripts/run_sampling_study.sh` runs both stages, with preflight and a two-step
weighted-sampler smoke run before the training pair. It uses `.venv/bin/python`.
Expect roughly 5.5–6 hours of training plus evaluation on the previously used A100,
subject to contention. New outputs are under `outputs/sampling_study_v2/`.

A file lock prevents two copies of this runner from training concurrently.
Completed stages are reused only for matching experiment metadata. The trainer
refuses non-empty output directories; it does not silently restart partial
checkpoints. Logs and checkpoints remain local. The bootstrap reports contain
only aggregate results, but prediction manifests still contain patient/checkup IDs.

Local tests cover metric agreement with scikit-learn, paired alignment, patient
clustering, exact zero delta for identical models, invalid-output treatment,
sampling weights and expected sampling mass. No real COde data or CUDA is present
in the local test environment. The server smoke run remains necessary.

## Decision after completion

Inspect macro F1 with its paired interval, minority-class recall/precision and
multi-target behavior together. Do not declare superiority from a small point
difference. If balancing is promising, repeat the chosen comparison over multiple
training seeds before paper claims. If it is not, retain the negative result and
investigate input/view adequacy and label visibility before another architecture
change. Visit-note labels and unmentioned-as-absent assumptions remain limitations.
No new untouched test set is created by this workflow; the existing 600 singleton
test visits were previously inspected and cannot confirm multi-label performance.
