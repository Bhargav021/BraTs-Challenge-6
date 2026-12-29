---
name: evaluate-run
description: Post-run evaluation. Score a finished or crashed training run's best checkpoint with the official BraTS-PEDs lesion-wise metrics, then map the scorecard and the training logs to named shortcomings with code areas to inspect. Use when I say evaluate the run, score the checkpoint, what went wrong in this run, or when check-run reports a run finished or crashed.
argument-hint: <run_dir> [--device cpu|cuda]
---

# Evaluate a run

Pipeline: `src/infer.py` (predictions) → `src/metrics/evaluate.py` (official scorecard) →
`src/diagnose.py` (findings). Rules and thresholds: `docs/EVAL-PLAYBOOK.md`.
Run every command from the repo root. Never write into `<run_dir>`.

## 0. Environment (once per machine)

If `.venv-eval/` is missing:
```bash
uv venv -p 3.12 .venv-eval
uv pip install --python .venv-eval numpy scipy pytest scikit-learn tqdm
uv pip install --python .venv-eval torch --index-url https://download.pytorch.org/whl/cpu
```
Shell variables do not survive between Bash calls. Start **every** command below with
this line (fill in the two values once):
```bash
RUN=<run_dir>; DATA=<data_root>; OUT=experiments/$(basename $RUN)/eval; PY=.venv-eval/bin/python; LOGS=$RUN
```

## 1. Ingest

- Require: `$RUN/best_*.pt`, `$RUN/splits_*.json`, `$RUN/metrics*.jsonl`, `$RUN/train*.log`.
  A missing jsonl or log is not fatal (diagnose still reports), a missing checkpoint or
  splits file is: stop and say which.
- If a Colab session for this run is alive, pull the definitive log first (check-run
  pattern, `colab download`). Never write into `$RUN`: copy `$RUN/metrics*.jsonl`,
  `$RUN/train*.log` and `$RUN/status*.json` into `$OUT/run/`, put the pulled log there
  too, and use `LOGS=$OUT/run` in the prefix line from then on.
- Data: `configs/paths.yaml` → `local.data_root` (CPU) or `colab.data_root` (cuda). Those are
  cache A (legacy, v18 runs only).
- A cache v2 run reads `cache_v2_base` and `cache_v2_clahe` from the same file (`local` or `colab`),
  and its split is `configs/splits.json`. Never score a v2 checkpoint on cache A, or a v18
  checkpoint on cache v2.
- `src/infer.py` (in `Evals/src/`) guards by shape and rejects cache v2 files until it gets the v2
  reader. If it fails with "not the training layout" on a v2 run, stop and say so. The v2 reader
  guards on `meta.version == "v2.0"` and `meta.layout == "RAS"`, takes spacing from `meta`, and
  writes predictions with `to_native` and `write_nifti` (`.claude/agents/eval-postproc.md`).

## 2. Timing probe

```bash
$PY -m src.infer --ckpt $RUN/best_*.pt --splits $RUN/splits_*.json --data-dir $DATA \
    --out-dir $OUT/preds --device cpu --limit 1
```
Read `sec_per_case` from `$OUT/preds/meta.json`. Projected total = sec_per_case ×
n_val × 2 (gated + ungated). Report it. If over 3 h, stop and ask whether to use Colab
(`--device cuda`, needs the user's `! colab drivemount -s <session>` first, D-007).

## 3. Predict (gated, then ungated)

```bash
$PY -m src.infer --ckpt ... --splits ... --data-dir $DATA --out-dir $OUT/preds
$PY -m src.infer --ckpt ... --splits ... --data-dir $DATA --out-dir $OUT/preds_nogate --no-gate
```
Exit code 1 means every case failed: stop and quote the `failed` errors from meta.json.
If a run is killed, rerun the same command: it overwrites per case. The scorecard marks
a dir with fewer cases than the split as INCOMPLETE.

## 4. Label audit (all cases, no model)

```bash
$PY -m src.infer --labels-only --split all --splits ... --data-dir $DATA --out-dir $OUT/labels
```

## 5. Score

```bash
$PY -m src.metrics.evaluate --pred-dir $OUT/preds --out-dir $OUT
$PY -m src.metrics.evaluate --pred-dir $OUT/preds_nogate --out-dir $OUT/nogate
cp $OUT/preds/meta.json $OUT/meta.json
```

`evaluate.py` writes two scorecards (D-016, `src/models/CONTEXT.md` §1): `scorecard.{json,md}` = strict (BraTS 2026
PED, the development objective, has its own "Where it fails" section) and `scorecard_brats2025.{json,md}` = BraTS
2025 PED (leaderboard comparison only). Label every quoted number with its scorecard.

Cache v2 scoring note: scores use the cleaned cache label. The 32 mm3 air block in 00116 is counted by both
scorecards (2025 drops only GT lesions <= 10 mm3; strict drops none), so 00116 cache-space and raw-GT scores can
differ.

## 6. Diagnose

```bash
$PY -m src.diagnose --run-dir $LOGS --out-dir $OUT \
    --scorecard $OUT/scorecard_brats2025.json --scorecard-nogate $OUT/nogate/scorecard_brats2025.json
```

## 7. Critic

Dispatch the `critic` agent on `$OUT/scorecard.md` and `$OUT/diagnosis.md`. A CRITICAL
finding blocks the report: fix or explain it first.

## 8. Report back

- Verdict line from `diagnosis.md`.
- The scorecard table (copy from `scorecard.md`, do not retype numbers).
- Top 3 findings: id, evidence, search symbols, next step.
- `n_failed`, `ckpt_epoch`, gated vs ungated delta per region.
- Paths to `$OUT/*`. Offer to have `scribe` update `docs/PROGRESS.md`.

Rules: quote no number that is not in `scorecard.json`, `scorecard_brats2025.json`, `findings.json`, or the logs.
Commit only the small outputs (scorecard, diagnosis, findings, meta, label_audit);
`preds*/` are gitignored.

## Remote Kaggle dual-T4 runner caveat

- Never stream parallel logs with `( tail -n +1 -F ... | sed -u ... ) &` + `kill $T1` when piped through `tee`: `T1` is the subshell PID, leaving `tail -F` orphaned with stdout open so the script hangs after `EVAL_DONE` and Kaggle never commits `/kaggle/working/` outputs (`COMPLETE` is required for `kaggle kernels output` / `logs`).
- Use the `.rc*` marker + synchronous Python log-drainer pattern in `Evals/v18-12/dataset/run_eval.sh` instead.
