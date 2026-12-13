---
name: check-run
description: Read the live training log of a Colab run (VM-side, via the colab CLI) and report status, trend, and any errors. Use whenever I ask how the run is doing, is it done yet, did it crash, or what the loss is doing.
argument-hint: <run_id>
---

# Check a running job

Delegate to the `colab-runner` subagent so the raw log stays out of this conversation.

Primary source: a short `colab exec -s <run_id>` snippet that tails
`/content/train_<run_id>.log` (e.g. print the last ~4000 chars) — this is the actual
application log the background training process is writing, not the CLI's own event
history. `colab status -s <run_id>` gives a fast IDLE/BUSY liveness check without
reading the log. `colab log -s <run_id> -n 100` is a secondary/diagnostic source (the
CLI's own request/execution history) — useful if something looks wrong at the CLI level
(a stuck exec, keep-alive death), not a substitute for the training log.

If the run instead used the legacy manual-paste bridge, read `train.log`/
`metrics.jsonl` from `/content/drive/MyDrive/brats_runs/<run_id>/` via the
`mcp__claude_ai_Google_Drive__*` tools (`configs/paths.yaml` → `read_channel: mcp`).

Either way, report back only:

- **Alive?** last log write time vs now; GPU name from `colab status`
- **Progress:** epoch N of M, seconds/epoch, projected finish time
- **Metrics:** best val metric so far and at which epoch; per-class val Dice for the
  last epoch; the trend across the last 5 epochs (improving / flat / diverging)
- **Anything matching** `Traceback|Error|CUDA out of memory|nan|WARN|OOM` — quoted
  verbatim
- **Verdict:** healthy / stalled / crashed / finished, and the single recommended action.
  If finished or crashed, the recommended action includes `/evaluate-run <run_dir>`.
  Suggest it; do not run it yourself (it costs CPU hours or GPU time).

Rules:
- Quote the log. Never paraphrase a number out of it.
- No new output in ~15 minutes isn't automatically dead — say "no new output in X
  minutes" and offer `colab restart-kernel -s <run_id>` (keeps VM, resets kernel) or a
  re-check, rather than declaring it crashed from one read.
- If the run crashed, give me the resume command, not a rewritten training script.
- If the run looks finished (background process exited, log shows a final-epoch
  summary), pull the definitive copy locally: `colab download -s <run_id>
  /content/train_<run_id>.log experiments/<run_id>/train.log` — CLAUDE.md rule 5
  requires this file exist and be read before any result is reported as real. Then ask
  whether to `colab stop -s <run_id>`; don't stop it unprompted if it's still training.
