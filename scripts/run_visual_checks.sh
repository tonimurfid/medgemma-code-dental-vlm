#!/usr/bin/env bash
# Read-only validation control followed by a separate frozen-vision baseline.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_cmd="${PWD}/.venv/bin/python"
if [[ ! -x "$python_cmd" ]]; then
  echo "Missing .venv/bin/python; activate/install the project uv environment first." >&2
  exit 1
fi
mkdir -p outputs

"$python_cmd" -m unittest discover -s tests -p test_image_controls.py -v
"$python_cmd" -m unittest discover -s tests -p test_visual_baseline.py -v

"$python_cmd" multi/evaluate_multilabel.py \
  --manifest-dir data/multilabel_v2 \
  --split val --adapter outputs/multilabel_v2_2view \
  --image-control shuffled --control-seed 42 \
  --out outputs/multilabel_v2_shuffled_val.json \
  2>&1 | tee outputs/multilabel_v2_shuffled_eval.log

"$python_cmd" multi/train_visual_baseline.py --smoke \
  2>&1 | tee outputs/visual_clip_v2_smoke.log

"$python_cmd" multi/train_visual_baseline.py \
  2>&1 | tee outputs/visual_clip_v2_train.log

"$python_cmd" - <<'PY'
import json
from pathlib import Path
for name, path in [
    ("VLM matched images", "outputs/multilabel_v2_val.json"),
    ("VLM shuffled images", "outputs/multilabel_v2_shuffled_val.json"),
    ("Frozen CLIP + sigmoid heads", "outputs/visual_clip_v2/val.json"),
]:
    result = json.loads(Path(path).read_text())
    print(name)
    print(json.dumps(result["metrics"], indent=2))
PY
