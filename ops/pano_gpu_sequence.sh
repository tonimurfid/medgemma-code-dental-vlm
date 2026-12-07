#!/usr/bin/env bash
# MedGemma 1.5 on Colab L4 (A100 fallback when L4 is full), strictly sequential. CU floor 118.5 checked before every launch.
# Per job: wait 30 min and retry ONLY when no L4 is available (no VM created) or the initial Drive pull
# is rate-limited before the job starts; any other failure stops the sequence. Hard deadline below.
set -uo pipefail
export PATH="$HOME/ml-orchestrator/bin:$HOME/.local/bin:$PATH"
W="$HOME/ml-orchestrator/staging/run_pano_vps.sh"
STATUS="$HOME/ml-orchestrator/logs/pano_gpu_sequence_status.txt"
FLOOR=118.5
DEADLINE="$(date -d '2026-12-08 10:00 +0700' +%s)"   # user approval 2026-12-07 09:42 WIB, ~24 h
MAX_WAITS=40                                          # total "no L4 / rate limit" waits across all jobs
CK=/content/drive/MyDrive/ml-orchestrator/checkpoints/pano_mg15_s42/adapter
waits=0
balance() { mlctl usage 2>/dev/null | sed -n 's/.*Current balance: \([0-9.]*\).*/\1/p' | head -1; }
sessions() { mlctl gpu status 2>&1 | grep -c 'Status:'; }
note() { echo "$(date -Is) $*" >> "$STATUS"; }
finish() {
  local n; n="$(sessions)"
  if [[ "$n" != "0" ]]; then note "leftover sessions=$n -> mlctl gpu stop --all"; mlctl gpu stop --all >/dev/null 2>&1; fi
  note "sequence end balance=$(balance) sessions_after=$(sessions)"
}
trap finish EXIT
job() {  # job <name> <args...>   GPU order per round: L4 first, then A100 (user approval 2026-12-07 15:27 WIB)
  local base="$1"; shift
  while true; do
    local why=""
    for gpu in L4 A100; do
      [[ $(date +%s) -lt $DEADLINE ]] || { note "STOP before $base: deadline reached"; exit 1; }
      local b; b="$(balance)"
      if [[ -z "$b" ]] || awk -v b="$b" -v f="$FLOOR" 'BEGIN{exit !(b<f)}'; then
        note "STOP before $base: balance=${b:-unknown} at/below floor $FLOOR"; exit 1; fi
      [[ "$(sessions)" == "0" ]] || { note "STOP before $base: another Colab session is active"; exit 1; }
      local name="${base}_$(date +%d%H%M)" start; start="$(date -Is)"
      local out; out="$(GPU=$gpu "$W" "$name" "$@" 2>&1)"
      local log; log="$(echo "$out" | sed -n 's/^Log file: //p')"
      [[ -n "$log" ]] || { note "FAIL $base: launch failed: $(echo "$out" | tail -2 | tr '\n' ' ')"; exit 1; }
      for _ in $(seq 1 720); do tmux has-session -t "$name" 2>/dev/null || break; sleep 30; done
      local rc; rc="$(grep -o 'finished rc=[0-9]*' "$log" | tail -1 | cut -d= -f2)"
      note "$name gpu=$gpu start=$start end=$(date -Is) rc=${rc:-unknown} balance=$(balance) log=$log"
      [[ "$rc" == "0" ]] && return 0
      if ! grep -q 'Session READY' "$log" && grep -q 'ColabRequestError' "$log" \
         && grep -q "accelerator=$gpu" "$log" && grep -q 'Service Unavailable' "$log"; then
        why="no $gpu capacity (no VM)"; note "$base: $why"; continue      # try the next GPU type
      elif grep -qE 'RATE_LIMIT_EXCEEDED|rateLimitExceeded' "$log" && grep -q 'rclone copy failed' "$log" \
         && ! grep -qE '^\[(train|eval)\]' "$log"; then
        why="Drive rate limit during initial pull"; break
      else
        note "STOP: $base failed on $gpu (rc=${rc:-unknown}), not a capacity/rate-limit error"; exit 1
      fi
    done
    waits=$((waits+1))
    [[ $waits -le $MAX_WAITS ]] || { note "STOP: $base: $why; max waits ($MAX_WAITS) reached"; exit 1; }
    note "$base: L4 and A100 unavailable or $why; wait $waits/$MAX_WAITS, next try in 30 min"
    sleep 1800
  done
}
note "sequence restart (L4 then A100; remaining: zero-shot, shuffled) deadline=$(date -d @$DEADLINE -Is) balance=$(balance)"
# done 2026-12-07: job pano_mg15_train train --model medgemma15 --run-name pano_mg15_s42 --wandb
# done 2026-12-07: job pano_mg15_eval_tuned evaluate --adapter "$CK" --sets panoradent:test mopg7:all dentalopg:all
job pano_mg15_eval_zero evaluate --model medgemma15 --name mg15_zero_shot --sets panoradent:test mopg7:all dentalopg:all
job pano_mg15_eval_shuf evaluate --adapter "$CK" --image-control shuffled --sets panoradent:test mopg7:test
note "all jobs done"
