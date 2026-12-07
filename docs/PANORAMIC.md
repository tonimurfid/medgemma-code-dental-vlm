# Panoramic multi-label findings: PanoraDent → external tests

Image-level, multi-label finding classification on dental panoramic radiographs (OPGs).
Train on **PanoraDent** (expert boxes, CC BY 4.0), then test without further tuning on the
**Multi-clinic Bangladesh MOPG-7** set (CC0, 4 centres), **DentalOPG-1550** (CC BY 4.0) and
**DENTEX** (Zenodo challenge release, CC BY 4.0). Models: `google/medgemma-1.5-4b-it` and
`google/medgemma-2-E4B-it`, both with QLoRA on an L4. This replaces the weak visit labels of
the COde pipeline with labels drawn from boxes on the image itself.

Code lives in `panoramic/`; it does not touch the COde scripts in `scripts/` and `multi/`.

## Unified label scheme

Seven findings, in answer order: `caries`, `missing_tooth`, `root_canal_treated`,
`impacted_tooth`, `periapical_lesion`, `retained_root`, `tooth_fracture` (PanoraDent's seven
target classes). An image is positive for a finding when it has at least one box of a
mapped source class. Mapping is by class **name** and fails closed: an unreviewed class name
stops preparation (`panoramic/labels.py`).

| Dataset | Source class | Unified | Strength |
| --- | --- | --- | --- |
| PanoraDent | Dental Caries / Missing Tooth / Endodontically Treated Tooth / Impacted Third Molar / Periapical Lesion / Retained Root / Tooth Fracture | one each | exact |
| PanoraDent | Attrition, Cyst, Periapical Abnormality, Periodontal Pocket | — | ignored (non-target, too few boxes) |
| MOPG-7 | Caries / Missing Teeth / Root Canal | caries / missing_tooth / root_canal_treated | exact |
| MOPG-7 | Broken Down Teeth | retained_root | approximate |
| MOPG-7 | No Target Findings | image-level negative | — |
| MOPG-7 | Dental Crown, Wisdom Teeth | — | ignored (wisdom tooth ≠ impaction) |
| DentalOPG | Caries / Missing Teeth / Root Canal Treatment | caries / missing_tooth / root_canal_treated | exact |
| DentalOPG | Distoangular + Horizontal Impaction | impacted_tooth | approximate (two subtypes only) |
| DentalOPG | Apical Abscess | periapical_lesion | approximate |
| DentalOPG | BDR | retained_root | approximate |
| DentalOPG | Bridge, Cap, Filling, Mixed Dentition, Normal Teeth, Periodontitis, Unerupted Wisdom Teeth | — | ignored |
| DENTEX | Caries, Deep Caries | caries | exact |
| DENTEX | Periapical Lesion | periapical_lesion | exact |
| DENTEX | Impacted | impacted_tooth | approximate (not limited to third molars) |

A dataset is **scored only on the classes it annotates**: a missing box means "absent" only
for those. Primary external metrics use exact mappings; approximate mappings are reported
as a secondary tier. Tooth fracture is evaluated in-domain only.

## Data preparation (Colab CPU VM → Drive)

`panoramic/prepare.py` downloads each archive on the Colab VM (bounded, resumable retries),
verifies the pinned SHA-256 (Mendeley) or Zenodo MD5, extracts it on the VM's disk, maps the
labels, re-encodes images as grayscale JPEG (long side ≤ 2048 px) and writes one zip per
dataset plus a summary to `MyDrive/ml-orchestrator/datasets/panoramic_v1/`. Only the
DENTEX `quadrant_enumeration_disease` subset (705 labelled images) is extracted from its
10.9 GB archive. Raw archives never leave the VM. Each manifest row records source split,
site (PanoraDent metadata, MOPG-7 file prefix), original SHA-256 and a 64-bit dHash;
`overlap_report.json` lists external images within Hamming distance 4 of any PanoraDent
image (all four sets are, or include, Bangladeshi data).

Splits: PanoraDent's fixed 915/191/189 split (train / validation for checkpoint selection /
in-domain test). External sets are evaluated on all labelled images by default
(`--sets mopg7:test` etc. narrows this). No set ships patient IDs; PanoraDent's splits are
image-level and MOPG-7 states one radiograph per patient, so confidence intervals resample
images.

## Training and evaluation

`panoramic/train.py`: 4-bit NF4 QLoRA (r=16, α=32) on language attention + MLP projections
(`--lora-vision` adds the vision tower as an ablation), prompt-masked loss, per-device batch 1,
gradient accumulation 8, cosine LR 1e-4, `sqrt_inverse` class sampling by default, evaluation
loss on PanoraDent validation every `--save-steps` for best-checkpoint selection. Adapter
checkpoints go to `MyDrive/ml-orchestrator/checkpoints/<run-name>` and `--resume` continues a
disconnected run. It refuses GPUs without bf16 (T4): Gemma overflows in fp16. `--image-mode`
chooses `native`, `pad_square` or `split_lr` (left/right halves as two images);
`--image-tokens` sets MedGemma 2's visual budget (70–1120).

`panoramic/evaluate.py`: greedy generation, strict parser (the trained format, anything
else is invalid) plus a lenient keyword parser reported separately for zero-shot prose.
Per dataset: macro/micro F1, exact match over scored classes, per-class precision, recall,
specificity, invalid rate and image-bootstrap 95% CIs. `--image-control shuffled` gives each
image another image's pixels (same labels) to test image reliance.

## Running through mlctl (from the VPS)

Run `mlctl` on the VPS (`ssh ubuntu@100.92.6.6`) inside tmux so the laptop can be off. The
VPS only controls the job; downloads and processing happen on the Colab VM. The repository
is private, so the Colab VM does not clone it: `colab/make_launcher.py` packs `panoramic/`
into one script that `mlctl run` uploads.

Storage: with `--no-drive` (unattended `colab run`, no Drive consent page) the launcher
mirrors `MyDrive/ml-orchestrator` locally and syncs it with rclone (`gdrive:ml-orchestrator`
by default, `PANO_RCLONE_REMOTE` to change), pulling datasets/checkpoints before the job and
pushing outputs every 10 minutes and at the end (`rclone copy`, never deletes). The VM needs
an rclone config for that remote (config file or `RCLONE_CONFIG_*` variables). When Drive is
mounted (`mlctl run` without `--no-drive`), the mount is used directly.

```bash
python colab/make_launcher.py -o pano_job.py          # build anywhere, copy to the VPS
# Free CPU runtime:
mlctl run pano_job.py --no-drive --tmux pano_prep -- prepare
mlctl run pano_job.py --no-drive --tmux pano_smoke -- smoke \
    --report /content/drive/MyDrive/ml-orchestrator/results/panoramic/smoke_cpu.json
# Paid (L4), only after approval:
mlctl run pano_job.py --no-drive --gpu L4 --tmux -- train --model medgemma15 --run-name pano_mg15_s42 --wandb
mlctl run pano_job.py --no-drive --gpu L4 --tmux -- evaluate --adapter /content/drive/MyDrive/ml-orchestrator/checkpoints/pano_mg15_s42/adapter
mlctl run pano_job.py --no-drive --gpu L4 --tmux -- evaluate --model medgemma15
mlctl gpu status; mlctl usage   # confirm the VM stopped
```

`smoke` loads each model's real (gated) processor and config, counts tokens on one real
image per dataset and image mode, trains a tiny **random** model of the same architecture
for 2 steps with checkpoints, resumes to step 3, then evaluates 3 images per set. It checks
wiring, not accuracy or VRAM; the first GPU run should still begin with `--max-steps 2`.
Both models need their Hugging Face terms accepted on the account whose `HF_TOKEN` mlctl
forwards.

## Known limits

- PanoraDent: two hospitals in one city; batch B labels started from detector drafts; no
  patient IDs; four non-target classes are ignored.
- DentalOPG images are stretch-resized to 640 × 640 by the Roboflow export, so aspect ratio
  differs from the other sets.
- Label definitions differ across sets (see table). Report exact and approximate tiers
  separately and never pool them into one external score.
- DENTEX test labels exist only in the later CC BY-NC-SA Hugging Face release; this
  pipeline uses the CC BY 4.0 Zenodo training labels as an external test set.
