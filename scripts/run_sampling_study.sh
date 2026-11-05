#!/usr/bin/env bash
# Analysis of saved validation predictions + controlled natural/sqrt training pair.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_cmd="${PWD}/.venv/bin/python"
mode="${1:-all}"
if [[ "$mode" != all && "$mode" != analysis ]]; then
  echo "Usage: bash scripts/run_sampling_study.sh [all|analysis]" >&2
  exit 1
fi
study_dir="outputs/sampling_study_v2"
mkdir -p "$study_dir"
exec 9> "$study_dir/run.lock"
flock -n 9 || { echo "This study is already running." >&2; exit 1; }

"$python_cmd" -m unittest discover -s tests -p test_research_analysis.py -v

"$python_cmd" multi/bootstrap_comparison.py \
  --reference outputs/multilabel_v2_val.json \
  --candidate outputs/visual_clip_v2/val.json \
  --out "$study_dir/clip_vs_existing_vlm.json" \
  2>&1 | tee "$study_dir/bootstrap_existing.log"

"$python_cmd" multi/bootstrap_comparison.py \
  --reference outputs/multilabel_v2_shuffled_val.json \
  --candidate outputs/multilabel_v2_val.json \
  --out "$study_dir/matched_vs_shuffled.json" \
  2>&1 | tee "$study_dir/bootstrap_grounding.log"

if [[ "$mode" == analysis ]]; then
  echo "CPU analysis completed; no training launched."
  exit 0
fi

"$python_cmd" multi/preflight_multilabel.py \
  --manifest-dir data/multilabel_v2 --answer-format set --processor

if [[ ! -f "$study_dir/smoke/research_scope.json" ]]; then
  "$python_cmd" multi/train_multilabel.py \
    --manifest-dir data/multilabel_v2 --answer-format set \
    --sampling sqrt_inverse --seed 42 --max-steps 2 --out "$study_dir/smoke" \
    2>&1 | tee "$study_dir/smoke.log"
fi

for sampling in natural sqrt_inverse; do
  adapter="$study_dir/${sampling}_s42"
  predictions="$study_dir/${sampling}_val.json"
  if [[ ! -f "$adapter/research_scope.json" ]]; then
    "$python_cmd" multi/train_multilabel.py \
      --manifest-dir data/multilabel_v2 --answer-format set \
      --sampling "$sampling" --seed 42 --epochs 2 --out "$adapter" \
      2>&1 | tee "$study_dir/${sampling}_train.log"
  fi
  "$python_cmd" - "$adapter" "$sampling" <<'PY'
import json, sys
from pathlib import Path
scope = json.loads((Path(sys.argv[1]) / "research_scope.json").read_text())
if not (scope.get("sampling", {}).get("strategy") == sys.argv[2]
        and scope.get("seed_before_initialization") is True
        and scope.get("seed") == 42 and scope.get("epochs") == 2
        and scope.get("answer_format") == "set" and scope.get("smoke_run") is False):
    raise RuntimeError("Completed adapter does not match planned sampling experiment")
PY
  if [[ ! -f "$predictions" ]]; then
    "$python_cmd" multi/evaluate_multilabel.py \
      --manifest-dir data/multilabel_v2 --split val \
      --adapter "$adapter" --out "$predictions" \
      2>&1 | tee "$study_dir/${sampling}_eval.log"
  fi
done

"$python_cmd" multi/bootstrap_comparison.py \
  --reference "$study_dir/natural_val.json" \
  --candidate "$study_dir/sqrt_inverse_val.json" \
  --out "$study_dir/balanced_vs_natural.json" \
  2>&1 | tee "$study_dir/bootstrap_sampling.log"

"$python_cmd" multi/bootstrap_comparison.py \
  --reference outputs/visual_clip_v2/val.json \
  --candidate "$study_dir/sqrt_inverse_val.json" \
  --out "$study_dir/balanced_vs_clip.json" \
  2>&1 | tee "$study_dir/bootstrap_clip.log"

echo "Study completed. Aggregate comparisons and logs: $study_dir"
