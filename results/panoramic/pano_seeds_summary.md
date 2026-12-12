# Panoramic QLoRA: seed variability (seeds 42, 43, 44)

Aggregate metrics only; per-image predictions stay on Drive (`ml-orchestrator/results/panoramic/`).
Fine-tuned adapters, strict scoring, exact classes. Mean ± sample SD over 3 seeds (min–max in brackets).
Seed controls LoRA initialisation, the weighted training sampler and `data_seed`; every other setting
is identical to the s42 runs (MG1.5: launcher `e0b60a3`; MG2: launcher `343dcf0`, 280 image tokens).

## Macro-F1

| Set | MedGemma 1.5 4B (QLoRA) | MedGemma 2 E4B (QLoRA, 280 image tokens) |
|---|---|---|
| panoradent:test | 0.501 ± 0.013 (0.491–0.515) | 0.454 ± 0.039 (0.410–0.487) |
| mopg7:all | 0.668 ± 0.025 (0.644–0.693) | 0.674 ± 0.026 (0.645–0.696) |
| dentalopg:all | 0.608 ± 0.030 (0.580–0.640) | 0.574 ± 0.012 (0.566–0.588) |

## Micro-F1

| Set | MedGemma 1.5 4B (QLoRA) | MedGemma 2 E4B (QLoRA, 280 image tokens) |
|---|---|---|
| panoradent:test | 0.681 ± 0.008 (0.675–0.690) | 0.643 ± 0.031 (0.607–0.662) |
| mopg7:all | 0.682 ± 0.012 (0.670–0.694) | 0.680 ± 0.010 (0.670–0.691) |
| dentalopg:all | 0.605 ± 0.027 (0.578–0.632) | 0.556 ± 0.016 (0.546–0.575) |

## Per seed (macro-F1 / micro-F1)

| Model | Seed | panoradent:test | mopg7:all | dentalopg:all |
|---|---|---|---|---|
| pano_mg15 | 42 | 0.491 / 0.678 | 0.644 / 0.670 | 0.603 / 0.606 |
| pano_mg15 | 43 | 0.497 / 0.675 | 0.693 / 0.694 | 0.640 / 0.632 |
| pano_mg15 | 44 | 0.515 / 0.690 | 0.666 / 0.683 | 0.580 / 0.578 |
| pano_mg2 | 42 | 0.463 / 0.660 | 0.683 / 0.681 | 0.566 / 0.546 |
| pano_mg2 | 43 | 0.410 / 0.607 | 0.645 / 0.670 | 0.569 / 0.547 |
| pano_mg2 | 44 | 0.487 / 0.662 | 0.696 / 0.691 | 0.588 / 0.575 |

## Training

| Model | Seed | GPU | Best eval loss | Best checkpoint | Minutes |
|---|---|---|---|---|---|
| pano_mg15 | 42 | NVIDIA L4 | 0.3162 | checkpoint-345 | 86.2 |
| pano_mg15 | 43 | NVIDIA L4 | 0.3368 | checkpoint-250 | 86.5 |
| pano_mg15 | 44 | NVIDIA A100-SXM4-40GB | 0.3097 | checkpoint-300 | 62.5 |
| pano_mg2 | 42 | NVIDIA L4 | 0.3455 | checkpoint-250 | 68.9 |
| pano_mg2 | 43 | NVIDIA L4 | 0.3447 | checkpoint-200 | 69.9 |
| pano_mg2 | 44 | NVIDIA L4 | 0.3439 | checkpoint-300 | 70.5 |
## Notes

- Seeds 43 and 44 ran on 2026-12-11/12 with `ops/pano_seeds_sequence.sh` (one Colab session at a time, L4 then A100).
  Seed 42 numbers are the existing `pano_mg15_s42` / `pano_mg2_s42` evaluations, unchanged.
- MG1.5 seeds 43/44 were run from a launcher rebuilt at `e0b60a3`, the same code that trained `pano_mg15_s42`
  (`343dcf0` changed QLoRA preparation to keep embeddings in bf16, which would confound the seed comparison).
- `pano_mg15_s44` trained on an A100 because no L4 was free; all evaluations ran on L4. Hyperparameters are unchanged,
  but GPU kernels differ, so that run is not bit-for-bit comparable on hardware.
- Two evaluations (`pano_mg15_s43`, `pano_mg2_s43`) lost the Colab connection mid-run and were rerun from the start;
  evaluation results are written only after all sets complete, so no partial results are mixed in.
- `run_config.json` of every adapter records its seed. Colab compute units: 103.95 before, 66.07 after.
- With n = 3 the SD is a rough estimate; seed-to-seed spread (up to ~0.08 macro-F1 for MG2 on PanoraDent test) is of
  the same order as the MG1.5 vs MG2 differences on mopg7 and dentalopg.
