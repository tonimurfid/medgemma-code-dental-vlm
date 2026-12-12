#!/usr/bin/env bash
# Launch staging/pano_job.py on a FREE Colab CPU runtime (no --gpu/--tpu) via mlctl --no-drive,
# forwarding the [gdrive] rclone remote as RCLONE_CONFIG_GDRIVE_* env vars (values never printed;
# mlctl redacts --env values in its logs). Usage: run_pano_vps.sh <tmux_name> <job args...>
set -euo pipefail
export PATH="$HOME/ml-orchestrator/bin:$HOME/.local/bin:$PATH"
cd "$HOME/ml-orchestrator"
tmux_name="$1"; shift
conf="$(rclone config file | tail -n 1)"
envs=()
while IFS= read -r line; do
  key="${line%%=*}"; val="${line#*=}"
  key="$(echo "$key" | xargs)"; val="$(echo "$val" | sed 's/^ *//;s/ *$//')"
  [[ -z "$key" || -z "$val" ]] && continue
  envs+=(--env "RCLONE_CONFIG_GDRIVE_$(echo "$key" | tr 'a-z' 'A-Z')=$val")
done < <(awk '/^\[/{s=$0; next} s=="[gdrive]" && /=/' "$conf")
[[ ${#envs[@]} -ge 2 ]] || { echo "gdrive remote not found in rclone config" >&2; exit 1; }
gpu_args=()
if [[ -n "${GPU:-}" ]]; then
  [[ "$GPU" == "L4" || "$GPU" == "A100" ]] || { echo "only GPU=L4 or GPU=A100 is allowed" >&2; exit 1; }
  gpu_args=(--gpu "$GPU")
fi
exec mlctl run "${PANO_JOB:-staging/pano_job.py}" --no-drive "${gpu_args[@]}" --tmux "$tmux_name" "${envs[@]}" -- "$@"
