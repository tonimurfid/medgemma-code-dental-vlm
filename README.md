# MedGemma on panoramic dental radiographs

Reproducible study of image-level multi-label finding classification on dental panoramic radiographs. It fine-tunes **MedGemma 1.5 4B** and **MedGemma 2 E4B** with QLoRA on PanoraDent, tests them on two external datasets without further tuning, and compares them with a plain ResNet-50 trained on the same data.

This is research software, not a clinical diagnostic device.

## Main findings

Balanced accuracy (0.5 = chance), fine-tuned models, mean of 3 seeds. Full tables, confidence intervals and paired comparisons are in [results/panoramic/paper_analysis.md](results/panoramic/paper_analysis.md).

| Test set | MedGemma 1.5 4B | MedGemma 2 E4B | ResNet-50 |
|---|---|---|---|
| PanoraDent test (internal, 7 findings) | 0.661 | 0.636 | 0.734 |
| MOPG-7 (external, 3 findings) | 0.665 | 0.683 | 0.687 |
| DentalOPG-1550 (external, 3 findings) | 0.675 | 0.621 | 0.531 |

- Fine-tuning matters: both MedGemma models score about 0.50 zero-shot.
- Neither MedGemma generation wins everywhere, and a plain CNN is competitive or better on two of three sets.
- Caries is weak for every model; root-canal-treated teeth are recognised well.
- Results are for three seeds, one training dataset, and datasets that all come from Bangladesh. DENTEX was not evaluated.

## Repository layout

| Path | Contents |
|---|---|
| `panoramic/` | Dataset preparation, label mapping, QLoRA training, evaluation, ResNet-50 baseline, CPU smoke test |
| `colab/` | Launcher builder for running jobs on Colab, plus the browser notebook for the CNN baseline |
| `ops/` | Shell scripts that sequence Colab jobs from a VPS (credential-free) |
| `scripts/` | Analysis, figures, reference and Word-file builders; also the scripts of the earlier COde study |
| `results/panoramic/` | Aggregate metrics only (no per-image predictions, no patient identifiers) |
| `paper/` | Manuscript draft, references, figures, journal notes, reviewer questions |
| `docs/PANORAMIC.md` | Label scheme, data preparation, training, evaluation, limits |
| `docs/CODE_STUDY.md` | Earlier study on the COde dental-photograph benchmark (`multi/`, `src/`) |
| `tests/` | Unit tests |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-panoramic.txt
python -m pytest tests/test_launcher.py tests/test_panoramic_data.py tests/test_panoramic_training.py \
  tests/test_analyze_panoramic.py tests/test_cnn_baseline.py
```

Training and evaluation of real weights need a GPU with bf16 (an L4 or better; a T4 is refused). Datasets are prepared on the Colab VM and stored on Google Drive. See [docs/PANORAMIC.md](docs/PANORAMIC.md) for the commands and [ops/README.md](ops/README.md) for the job sequences.

## Data, models and access

- Training and internal test: [PanoraDent](https://data.mendeley.com/datasets/2w8ppb94s4) (CC BY 4.0). External tests: [MOPG-7](https://data.mendeley.com/datasets/24wytrvtcz) (CC0) and [DentalOPG-1550](https://data.mendeley.com/datasets/rtt726b26d). DENTEX (Zenodo 7812323) is supported by the code but was not built.
- Accept the model terms for `google/medgemma-1.5-4b-it` and `google/medgemma-2-E4B-it` on Hugging Face with your own account.
- Do not commit images, patient data, predictions per image or tokens. Image identifiers from DentalOPG are hashed because the source file names contain patient names.
- This repository has no `LICENSE` file yet; add one before making it public.

## Where the numbers come from

Per-seed adapters and per-image predictions are kept on Google Drive (`ml-orchestrator/checkpoints`, `ml-orchestrator/results`), not in git. `results/panoramic/` holds the aggregates that the paper uses:

- `pano_mg15_s42_summary.md`, `pano_mg2_s42_summary.md`, `comparison_mg15_vs_mg2.md`: first seed and side-by-side comparison.
- `pano_seeds_summary.md`: seeds 42, 43 and 44.
- `paper_analysis.md`: balanced accuracy, trivial baselines, paired bootstrap, shuffled-image control, ResNet-50.

## Earlier study

The first study in this repository adapted MedGemma 1.5 to the COde oro-dental benchmark. Its notes, audits and scripts are preserved in [docs/CODE_STUDY.md](docs/CODE_STUDY.md).
