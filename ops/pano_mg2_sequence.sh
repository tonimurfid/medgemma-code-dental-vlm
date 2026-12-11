#!/usr/bin/env bash
# MedGemma 2 E4B on Colab, strictly sequential. Launcher 343dcf0 (audio tower off, expandable segments,
# frozen embeddings kept in bf16). User decisions: --image-tokens 280 (2026-12-08), budget 40 CU from 123.16
# (pano_mg2_budget.txt, re-read before every launch), deadline 2026-12-12 10:00 WIB (2026-12-10).
# GPU per round: L4, then A100 when L4 is full or runs out of memory; after one L4 out-of-memory, A100 only.
# Wait 30 min when no allowed GPU is free or the initial Drive pull is rate-limited before the job starts;
# up to 3 quick retries (2 min) when the Colab connection is lost during VM startup; anything else stops.
set -uo pipefail
export PATH="$HOME/ml-orchestrator/bin:$HOME/.local/bin:$PATH"
W="$HOME/ml-orchestrator/staging/run_pano_vps.sh"
STATUS="$HOME/ml-orchestrator/logs/pano_mg2_sequence_status.txt"
BUDGET_FILE="$HOME/ml-orchestrator/staging/pano_mg2_budget.txt"
DEADLINE="$(date -d '2026-12-12 10:00 +0700' +%s)"
MAX_WAITS=120; MAX_CONN_RETRIES=3; TOKENS=280
CK=/content/drive/MyDrive/ml-orchestrator/checkpoints/pano_mg2_s42/adapter
waits=0; conn_retries=0; no_l4=0
balance() { mlctl usage 2>/dev/null | sed -n 's/.*Current balance: \([0-9.]*\).*/\1/p' | head -1; }
sessions() { mlctl gpu status 2>&1 | grep -c 'Status:'; }
note() { echo "$(date -Is) $*" >> "$STATUS"; }
floor() { awk '{printf "%.2f", $1-$2}' "$BUDGET_FILE"; }
finish() {
  local n; n="$(sessions)"
  if [[ "$n" != "0" ]]; then note "leftover sessions=$n -> mlctl gpu stop --all"; mlctl gpu stop --all >/dev/null 2>&1; fi
  note "sequence end balance=$(balance) sessions_after=$(sessions)"
}
[[ -s "$BUDGET_FILE" ]] || { note "STOP: $BUDGET_FILE missing"; exit 1; }
if tmux has-session -t pano_gpu_seq 2>/dev/null || [[ "$(sessions)" != "0" ]]; then
  note "STOP: pano_gpu_seq or a Colab session is active; not starting"; exit 1; fi
trap finish EXIT
note "MG2 sequence restart (launcher 343dcf0, L4 once then A100, image-tokens $TOKENS, no smoke) balance=$(balance) floor=$(floor) budget=$(cat "$BUDGET_FILE") deadline=$(date -d @$DEADLINE -Is)"
job() {  # job <name> <args...>
  local base="$1"; shift
  while true; do
    local why="" gpus="L4 A100"; [[ $no_l4 -eq 1 ]] && gpus="A100"
    for gpu in $gpus; do
      while true; do   # repeats only for "connection lost during VM startup"
        [[ $(date +%s) -lt $DEADLINE ]] || { note "STOP before $base: deadline reached"; exit 1; }
        local b f; b="$(balance)"; f="$(floor)"
        if [[ -z "$b" ]] || awk -v b="$b" -v f="$f" 'BEGIN{exit !(b<=f)}'; then
          note "STOP before $base: balance=${b:-unknown} at/below floor $f"; exit 1; fi
        [[ "$(sessions)" == "0" ]] || { note "STOP before $base: another Colab session is active"; exit 1; }
        local name="${base}_$(date +%d%H%M)" start; start="$(date -Is)"
        local out; out="$(GPU=$gpu "$W" "$name" "$@" 2>&1)"
        local log; log="$(echo "$out" | sed -n 's/^Log file: //p')"
        [[ -n "$log" ]] || { note "FAIL $base: launch failed: $(echo "$out" | tail -2 | tr '\n' ' ')"; exit 1; }
        for _ in $(seq 1 960); do tmux has-session -t "$name" 2>/dev/null || break; sleep 30; done  # max 8 h
        local rc; rc="$(grep -o 'finished rc=[0-9]*' "$log" | tail -1 | cut -d= -f2)"
        note "$name gpu=$gpu start=$start end=$(date -Is) rc=${rc:-unknown} balance=$(balance) log=$log"
        [[ "$rc" == "0" ]] && return 0
        if grep -q 'Connection was lost' "$log" && ! grep -q '^\[launcher\]' "$log"; then
          conn_retries=$((conn_retries+1))
          [[ "$(sessions)" == "0" ]] || { note "$base: stopping leftover session after lost connection"; mlctl gpu stop --all >/dev/null 2>&1; }
          [[ $conn_retries -le $MAX_CONN_RETRIES ]] || { note "STOP: $base: Colab connection lost at startup; max retries ($MAX_CONN_RETRIES) reached"; exit 1; }
          note "$base: Colab connection lost during VM startup; retry $conn_retries/$MAX_CONN_RETRIES on $gpu in 2 min"
          sleep 120; continue
        fi
        break
      done
      if ! grep -q 'Session READY' "$log" && grep -q 'ColabRequestError' "$log" \
         && grep -q "accelerator=$gpu" "$log" && grep -q 'Service Unavailable' "$log"; then
        why="no $gpu capacity (no VM)"; note "$base: $why"; continue
      elif grep -qE 'OutOfMemoryError|CUDA out of memory' "$log"; then
        if [[ "$gpu" == "L4" ]]; then
          no_l4=1; note "$base: CUDA out of memory on L4; using A100 only from now on"; continue
        fi
        note "STOP: $base: CUDA out of memory on $gpu"; exit 1
      elif grep -qE 'RATE_LIMIT_EXCEEDED|rateLimitExceeded' "$log" && grep -q 'rclone copy failed' "$log" \
         && ! grep -qE '^\[(train|eval)\]' "$log"; then
        why="Drive rate limit during initial pull"; break
      else
        note "STOP: $base failed on $gpu (rc=${rc:-unknown}), not a capacity/rate-limit/out-of-memory error"; exit 1
      fi
    done
    waits=$((waits+1))
    [[ $waits -le $MAX_WAITS ]] || { note "STOP: $base: $why; max waits ($MAX_WAITS) reached"; exit 1; }
    note "$base: no allowed GPU free or $why; wait $waits/$MAX_WAITS, next try in 30 min"
    sleep 1800
  done
}
job pano_mg2_train train --model medgemma2 --run-name pano_mg2_s42 --image-tokens $TOKENS --wandb
job pano_mg2_eval_tuned evaluate --adapter "$CK" --image-tokens $TOKENS --sets panoradent:test mopg7:all dentalopg:all
job pano_mg2_eval_zero evaluate --model medgemma2 --name mg2_zero_shot --image-tokens $TOKENS --sets panoradent:test mopg7:all dentalopg:all
job pano_mg2_eval_shuf evaluate --adapter "$CK" --image-tokens $TOKENS --image-control shuffled --sets panoradent:test mopg7:test
note "all MG2 jobs done"
