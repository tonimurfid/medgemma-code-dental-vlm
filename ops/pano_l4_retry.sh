#!/usr/bin/env bash
# Bounded L4 retry (user request 2026-12-06 20:14 WIB): try the 2-step MedGemma 1.5 smoke on L4 ONLY,
# at most 20 attempts, 30 min apart (from the end of the previous attempt), until 2026-12-07 07:00 WIB.
# Retry ONLY on (a) the Colab L4 capacity error (no VM created) or (b) a Drive RATE_LIMIT_EXCEEDED during
# the initial dataset pull (before training starts). Any other failure stops the loop.
# On a passing smoke, start pano_gpu_sequence.sh once in tmux pano_gpu_seq and exit.
set -uo pipefail
export PATH="$HOME/ml-orchestrator/bin:$HOME/.local/bin:$PATH"
W="$HOME/ml-orchestrator/staging/run_pano_vps.sh"
STATUS="$HOME/ml-orchestrator/logs/pano_l4_retry_status.txt"
DEADLINE="$(date -d '2026-12-07 07:00 +0700' +%s)"
FLOOR=118.5; MAX=17   # user limit is 20 attempts in total; 3 were used on 2026-12-06 21:15-22:26
note() { echo "$(date -Is) $*" >> "$STATUS"; }
balance() { mlctl usage 2>/dev/null | sed -n 's/.*Current balance: \([0-9.]*\).*/\1/p' | head -1; }
sessions() { mlctl gpu status 2>&1 | grep -c 'Status:'; }
cleanup() {
  if [[ "$(sessions)" != "0" ]] && ! tmux has-session -t pano_gpu_seq 2>/dev/null; then
    note "end: leftover Colab session -> mlctl gpu stop --all"; mlctl gpu stop --all >/dev/null 2>&1; fi
  note "end: sessions=$(sessions) balance=$(balance)"
}
trap cleanup EXIT
note "start: deadline=$(date -d @$DEADLINE -Is) (07:00 WIB) max_attempts=$MAX balance=$(balance)"
for attempt in $(seq 1 $MAX); do
  [[ $(date +%s) -lt $DEADLINE ]] || { note "deadline reached; stopping"; exit 0; }
  b="$(balance)"
  if [[ -z "$b" ]] || awk -v b="$b" -v f="$FLOOR" 'BEGIN{exit !(b<f)}'; then note "STOP: balance=${b:-unknown} < $FLOOR"; exit 1; fi
  if tmux has-session -t pano_gpu_seq 2>/dev/null || [[ "$(sessions)" != "0" ]]; then
    note "STOP: pano_gpu_seq or a Colab session already exists (no double launch)"; exit 1; fi
  tag="$(date +%H%M)"; name="pano_gpu_smoke_${tag}"
  out="$(GPU=L4 "$W" "$name" train --model medgemma15 --run-name "pano_mg15_smoke_${tag}" \
        --max-steps 2 --save-steps 2 --limit-train 32 --limit-val 4 --grad-accum 8 2>&1)"
  log="$(echo "$out" | sed -n 's/^Log file: //p')"
  [[ -n "$log" ]] || { note "STOP attempt $attempt: launch failed: $(echo "$out" | tail -2 | tr '\n' ' ')"; exit 1; }
  for _ in $(seq 1 120); do tmux has-session -t "$name" 2>/dev/null || break; sleep 30; done
  rc="$(grep -o 'finished rc=[0-9]*' "$log" | tail -1 | cut -d= -f2)"
  if [[ "$rc" == "0" ]] && grep -q '\[train\] done' "$log"; then
    note "attempt $attempt: smoke PASSED log=$log balance=$(balance) -> starting pano_gpu_seq"
    if tmux has-session -t pano_gpu_seq 2>/dev/null; then note "STOP: pano_gpu_seq already exists"; exit 1; fi
    tmux new-session -d -s pano_gpu_seq "$HOME/ml-orchestrator/staging/pano_gpu_sequence.sh"
    trap - EXIT; note "handed over to pano_gpu_seq; retry loop exits"; exit 0
  fi
  if ! grep -q 'Session READY' "$log" && grep -q 'ColabRequestError' "$log" \
     && grep -q 'accelerator=L4' "$log" && grep -q 'Service Unavailable' "$log"; then
    note "attempt $attempt: no L4 capacity (Service Unavailable, no VM) balance=$(balance); next try in 30 min"
    sleep 1800
  elif grep -qE 'RATE_LIMIT_EXCEEDED|rateLimitExceeded' "$log" && grep -q 'rclone copy failed' "$log" \
       && ! grep -q '^\[train\]' "$log"; then
    note "attempt $attempt: Drive RATE_LIMIT_EXCEEDED during initial pull (rc=${rc:-?}) balance=$(balance); next try in 30 min"
    sleep 1800
  else
    note "STOP attempt $attempt: failure other than L4 capacity (rc=${rc:-?}) log=$log"; exit 1
  fi
done
note "max attempts ($MAX) reached; stopping"
