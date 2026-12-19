---
name: new-experiment
description: Scaffold a new, properly bookkept training experiment — config file, run ID, experiment directory, and a stated hypothesis. Use this whenever I want to try a new model, loss, patch size, sampling scheme, or any training change, even if I phrase it casually like "let's try a bigger patch".
argument-hint: <short-name> "<hypothesis>"
---

# Start a new experiment

1. Derive a run ID: `YYYYMMDD-<short-name>` (lowercase, hyphenated, no spaces).
2. Copy the closest existing config in `configs/` — usually the current best run — into
   `configs/<run_id>.yaml`. State in a comment at the top which config it derived from.
3. Change **one thing**. If I asked for several changes at once, say so and ask which
   single variable to isolate, or propose a short ordered sequence of runs instead.
   Do not silently bundle changes; it destroys the ablation.
   - Cache v2 configs (ADR-001) set three data fields. Each is one variable:
     - `cache_version`: `"v2.0"`. Legacy cache A is for reproducing v18 only.
     - `grad_channels`: `[]` or `[t2f, t1c]`. The model stem computes them on the GPU.
     - `clahe_mods`: `[]` or `[t1c]`. Refuse `t2f`: A2 is dismissed, because CLAHE hurt ED.
   - `IN_CHANNELS = 4 + len(grad_channels) + len(clahe_mods)` is derived. Never write it in the config.
   - Run order: A0 (`[]`, `[]`) → A1 (`[t2f, t1c]`, `[]`) → A3 (`[t2f, t1c]`, `[t1c]`; optional, last).
4. Create `experiments/<run_id>/` containing `hypothesis.md`:
   - **Hypothesis:** what I expect to improve and by roughly how much
   - **Changed from baseline:** exactly one line describing the delta
   - **Falsification:** what result would mean this idea is wrong
   - **Cost:** estimated GPU-hours
5. Append a line to `docs/PROGRESS.md` under today's date.
6. Print the exact launch command and stop. Do not start training from this skill.

If the proposed change has no plausible mechanism for improving lesion-wise Dice or NSD,
say that before scaffolding anything.
