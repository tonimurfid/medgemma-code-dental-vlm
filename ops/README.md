# VPS operations scripts (panoramic pipeline)

Small shell scripts used on the control VPS to run `colab/make_launcher.py` output (`pano_job.py`) on Google Colab through
`mlctl`, without a Drive mount. They hold no credentials: the `gdrive` rclone remote is read from the local rclone config at
launch time and forwarded to the Colab kernel as `RCLONE_CONFIG_GDRIVE_*` environment variables (redacted by `mlctl`).

| Script | Purpose |
|---|---|
| `run_pano_vps.sh <tmux> <job args...>` | Launch one job in tmux with `mlctl run --no-drive`. CPU by default; `GPU=L4` or `GPU=A100` adds a GPU (nothing else is accepted). |
| `pano_sequence.sh` | Free CPU steps one after another: smoke test, DENTEX prepare, overlap report. |
| `retry_mendeley.sh` | One-shot check of the Mendeley download endpoint; launches the Mendeley datasets only if it is up. |
| `pano_l4_retry.sh` | Bounded retry (30 min apart, deadline, attempt cap) of the 2-step GPU smoke until an L4 is available, then hands over to `pano_gpu_sequence.sh`. |
| `pano_gpu_sequence.sh` | MedGemma 1.5: train, evaluate tuned, evaluate zero-shot, shuffled-image control. Per job: L4 first, A100 if L4 is full, wait 30 min if both are full; stops on any other error, below the compute-unit floor, or at the deadline; stops leftover Colab sessions at the end. |
| `pano_mg2_sequence.sh` | MedGemma 2 E4B (`--image-tokens 280`): train, evaluate tuned, zero-shot, shuffled control. Per round L4 first, A100 when the L4 is full or runs out of memory (A100 only after one L4 out-of-memory); compute-unit budget re-read before every launch from `staging/pano_mg2_budget.txt` (`<start balance> <budget>`); up to 3 quick retries when the Colab connection drops during VM startup. |

Deadlines, compute-unit floors and the list of finished jobs inside the sequence scripts reflect the runs of 2026-12-06/07; adjust
them before reuse. Status lines are appended to `~/ml-orchestrator/logs/pano_*_status.txt` on the VPS.
