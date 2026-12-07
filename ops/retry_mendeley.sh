#!/usr/bin/env bash
# One-shot check (no loop, no cron): if the Mendeley download endpoint is up, launch the
# Mendeley-hosted panoramic datasets on a free Colab CPU runtime via run_pano_vps.sh in tmux.
set -euo pipefail
url="https://data.mendeley.com/public-files/datasets/2w8ppb94s4/files/5101eae6-e1e7-4871-9547-72743c36e70a/file_downloaded"
code="$(curl -sI -o /dev/null -w '%{http_code}' --max-time 30 "$url" || true)"
echo "[retry_mendeley] $(date -Is) status=$code"
case "$code" in
  200|302|206)
    if tmux has-session -t pano_prep_mendeley 2>/dev/null; then
      echo "[retry_mendeley] tmux session pano_prep_mendeley already exists; not launching"; exit 0
    fi
    exec "$HOME/ml-orchestrator/staging/run_pano_vps.sh" pano_prep_mendeley prepare --datasets panoradent mopg7 dentalopg ;;
  *) echo "[retry_mendeley] Mendeley still down; nothing launched. Run this script again later."; exit 2 ;;
esac
