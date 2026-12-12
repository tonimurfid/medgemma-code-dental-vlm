#!/usr/bin/env bash
# Extra seeds 43 and 44 for MedGemma 1.5 and MedGemma 2 E4B, strictly sequential, one Colab session at a time.
# User approval 2026-12-11 (WIB): two more seeds per model, no CU ceiling. Safeguards:
#   stop if CU balance < 30; deadline 2026-12-16 10:00 WIB; GPUs L4 then A100 only (no T4/H100/G4/TPU);
#   wait 30 min only when L4 and A100 are both full or the initial Drive pull is rate-limited;
#   max 3 retries per job for "Connection was lost" (startup or mid-job; the job reruns from the start); any other error stops the sequence.
# Launchers: MG1.5 uses e0b60a3 (same code as pano_mg15_s42); MG2 uses 343dcf0 (same code as pano_mg2_s42).
# Settings identical to the s42 runs except --seed / --run-name. No zero-shot or shuffled controls.
set -uo pipefail
export PATH="$HOME/ml-orchestrator/bin:$HOME/.local/bin:$PATH"
cd "$HOME/ml-orchestrator"
W="$HOME/ml-orchestrator/staging/run_pano_vps.sh"
STATUS="$HOME/ml-orchestrator/logs/pano_seeds_status.txt"
MG15_JOB=staging/pano_job_e0b60a3.py
MG2_JOB=staging/pano_job_343dcf0.py
DEADLINE="$(date -d '2026-12-16 10:00 +0700' +%s)"
MIN_BALANCE=30; MAX_CONN_RETRIES=3; TOKENS=280
CKROOT=/content/drive/MyDrive/ml-orchestrator/checkpoints
no_l4_mg2=0
balance() { mlctl usage 2>/dev/null | sed -n 's/.*Current balance: \([0-9.]*\).*/\1/p' | head -1; }
sessions() { mlctl gpu status 2>&1 | grep -c 'Status:'; }
note() { echo "$(date -Is) $*" >> "$STATUS"; }
finish() {
  local n; n="$(sessions)"
  if [[ "$n" != "0" ]]; then note "leftover sessions=$n -> mlctl gpu stop --all"; mlctl gpu stop --all >/dev/null 2>&1; fi
  note "sequence end balance=$(balance) sessions_after=$(sessions)"
}
for f in "$MG15_JOB" "$MG2_JOB"; do [[ -s "$f" ]] || { note "STOP: $f missing"; exit 1; }; done
if [[ "$(sessions)" != "0" ]]; then note "STOP: a Colab session is already active; not starting"; exit 1; fi
trap finish EXIT
note "seeds sequence start (mg15_s43, mg15_s44, mg2_s43, mg2_s44; L4 then A100) balance=$(balance) min=$MIN_BALANCE deadline=$(date -d @$DEADLINE -Is)"

job() {  # job <launcher> <model:mg15|mg2> <name> <args...>
  local launcher="$1" model="$2" base="$3"; shift 3
  local conn_retries=${INIT_CONN_RETRIES:-0}; INIT_CONN_RETRIES=0   # counts a retry already used before a restart
  if [[ " ${SKIP_JOBS:-} " == *" $base "* ]]; then note "skip $base (already done)"; return 0; fi
  while true; do
    local why="" gpus="L4 A100"; [[ "$model" == "mg2" && $no_l4_mg2 -eq 1 ]] && gpus="A100"
    for gpu in $gpus; do
      while true; do   # repeats only for "Connection was lost"
        [[ $(date +%s) -lt $DEADLINE ]] || { note "STOP before $base: deadline reached"; exit 1; }
        local b; b="$(balance)"
        if [[ -z "$b" ]] || awk -v b="$b" -v m="$MIN_BALANCE" 'BEGIN{exit !(b<m)}'; then
          note "STOP before $base: balance=${b:-unknown} below $MIN_BALANCE CU"; exit 1; fi
        [[ "$(sessions)" == "0" ]] || { note "STOP before $base: another Colab session is active"; exit 1; }
        local name="${base}_$(date +%d%H%M)" start; start="$(date -Is)"
        local out; out="$(PANO_JOB="$launcher" GPU=$gpu "$W" "$name" "$@" 2>&1)"
        local log; log="$(echo "$out" | sed -n 's/^Log file: //p')"
        [[ -n "$log" ]] || { note "FAIL $base: launch failed: $(echo "$out" | tail -2 | tr '\n' ' ')"; exit 1; }
        for _ in $(seq 1 960); do tmux has-session -t "$name" 2>/dev/null || break; sleep 30; done  # max 8 h
        tmux has-session -t "$name" 2>/dev/null && { note "STOP: $name still running after 8 h"; tmux kill-session -t "$name"; exit 1; }
        local rc; rc="$(grep -o 'finished rc=[0-9]*' "$log" | tail -1 | cut -d= -f2)"
        local n; n="$(sessions)"
        if [[ "$n" != "0" ]]; then note "$name: VM still up after job -> mlctl gpu stop --all"; mlctl gpu stop --all >/dev/null 2>&1; fi
        note "$name gpu=$gpu start=$start end=$(date -Is) rc=${rc:-unknown} balance=$(balance) sessions_after=$(sessions) log=$log"
        [[ "$rc" == "0" ]] && return 0
        if grep -q 'Connection was lost' "$log"; then   # at startup or mid-job: rerun the job from the start
          conn_retries=$((conn_retries+1))
          [[ $conn_retries -le $MAX_CONN_RETRIES ]] || { note "STOP: $base: Colab connection lost; max retries ($MAX_CONN_RETRIES) reached"; exit 1; }
          note "$base: Colab connection lost; retry $conn_retries/$MAX_CONN_RETRIES on $gpu in 2 min"
          sleep 120; continue
        fi
        break
      done
      if ! grep -q 'Session READY' "$log" && grep -q 'ColabRequestError' "$log" \
         && grep -q "accelerator=$gpu" "$log" && grep -q 'Service Unavailable' "$log"; then
        why="no $gpu capacity (no VM)"; note "$base: $why"; continue
      elif grep -qE 'OutOfMemoryError|CUDA out of memory' "$log"; then
        if [[ "$gpu" == "L4" && "$model" == "mg2" ]]; then
          no_l4_mg2=1; note "$base: CUDA out of memory on L4; MG2 uses A100 only from now on"; continue
        fi
        note "STOP: $base: CUDA out of memory on $gpu"; exit 1
      elif grep -qE 'RATE_LIMIT_EXCEEDED|rateLimitExceeded' "$log" && grep -q 'rclone copy failed' "$log" \
         && ! grep -qE '^\[(train|eval)\]' "$log"; then
        why="Drive rate limit during initial pull"; break
      else
        note "STOP: $base failed on $gpu (rc=${rc:-unknown}), not a capacity/rate-limit/out-of-memory error"; exit 1
      fi
    done
    note "$base: L4 and A100 full or $why; next try in 30 min"
    sleep 1800
  done
}

SETS=(--sets panoradent:test mopg7:all dentalopg:all)
for s in 43 44; do
  job "$MG15_JOB" mg15 "pano_mg15_s${s}_train" train --model medgemma15 --run-name "pano_mg15_s$s" --seed "$s" --wandb
  job "$MG15_JOB" mg15 "pano_mg15_s${s}_eval" evaluate --adapter "$CKROOT/pano_mg15_s$s/adapter" "${SETS[@]}"
done
for s in 43 44; do
  job "$MG2_JOB" mg2 "pano_mg2_s${s}_train" train --model medgemma2 --run-name "pano_mg2_s$s" --image-tokens $TOKENS --seed "$s" --wandb
  job "$MG2_JOB" mg2 "pano_mg2_s${s}_eval" evaluate --adapter "$CKROOT/pano_mg2_s$s/adapter" --image-tokens $TOKENS "${SETS[@]}"
done
note "all seed jobs done"
