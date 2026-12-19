---
name: launch-run
description: Launch a training script on a fresh Colab GPU session via the colab CLI, as a detached background process, then hand off to polling. Use whenever I say start training, run it on Colab, kick off the run, or similar.
argument-hint: <script.py> [run_id] [gpu]
---

# Launch a run on Colab

Delegate to the `colab-runner` subagent. It must:

1. Run `git status --porcelain` and `git log -1 --oneline`. If the tree is dirty,
   **stop** and list the uncommitted files — ask whether to commit first, don't decide
   unilaterally.
2. Resolve `<script.py>` (default: the newest `BratsvNN.py` at repo root if not given —
   confirm with me which one before launching). This repo is still flat scripts, not the
   `src/` layout in CLAUDE.md, so there's no `configs/<run_id>.yaml`/
   `experiments/<run_id>/hypothesis.md` gate to check yet — don't block on files that
   don't exist in this repo's current convention.
3. Resolve `<run_id>` (default: the script's own version tag, e.g. `Bratsv18.py` →
   `v18`) and `<gpu>` (default: `L4` — see the GPU-selection guidance in
   `.claude/agents/colab-runner.md`; validate against `T4|L4|G4|A100|H100` before use,
   since an unrecognized value silently provisions the most expensive tier).
4. Launch via the `colab` CLI's background-execution pattern (full detail in
   `.claude/agents/colab-runner.md`):
   - `colab new -s <run_id> --gpu <gpu>`, confirm the GPU attached via `colab status`.
   - `colab upload -s <run_id> <script.py> /content/<script.py>`.
   - `colab install -s <run_id> -r requirements.txt` if needed.
   - Cache v2 data (ADR-001): upload `src/data/preprocess.py` and `configs/splits.json` with the
     script. After the Drive mount, stage `/content/drive/MyDrive/cache_v2/{base,clahe}` to VM disk
     (23 GB whole; about 13 GB base and 18 GB with CLAHE for the 259 split cases, an estimate).
     Paths come from `configs/paths.yaml` (`colab.cache_v2_base`, `colab.cache_v2_clahe`). Do not
     point a new run at `colab.data_root` (cache A, legacy).
   - Mount Drive via a short `colab exec` snippet. **This needs one human click per
     session** — if a `drive_auth_needed` URL comes back, relay it to me verbatim and
     wait; do not attempt to click it or work around it.
   - Once mounted, launch the script as a detached background subprocess on the VM
     (`subprocess.Popen(...)` writing to `/content/train_<run_id>.log`) via a single
     `colab exec` call that returns immediately — do not block a `colab exec` call on
     the full training run.
5. Write `experiments/<run_id>/launch.json` with run ID, commit, script path, GPU, the
   VM-side log path, timestamp, and whether the Drive-mount click was needed/completed.
6. Tell me: the GPU name from `colab status`, confirmation the background process
   actually started (first log line or PID), and that epoch 1 has NOT been confirmed yet
   — that's `/check-run`'s job, not this one.

Then stop. Do not poll in a loop here. Use `/check-run` for that.
