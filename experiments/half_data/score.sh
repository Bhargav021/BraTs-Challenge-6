#!/usr/bin/env bash
# Score HF0..HF4 (experiments/half_data/runs) and give the verdict. All five or nothing (CARD.md rule 2).
set -euo pipefail
cd "$(dirname "$0")/../.."
R=experiments/half_data/runs
export PYTHONPATH=$PWD:$PWD/Evals EVAL_WORKERS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for k in 0 1 2 3 4; do grep -q '"status": "completed"' "$R/HF$k/run.json" 2>/dev/null || { echo "HF$k is not complete: nothing is scored before all five are" >&2; exit 1; }; done
for k in 0 1 2 3 4; do
  d=$R/HF$k
  sha256sum -c --status "$d/scored.sha256" 2>/dev/null && continue
  nice -n 19 .venv-eval/bin/python -m src.metrics.evaluate --pred-dir "$d/preds" --out-dir "$d" > "$d/score.log" 2>&1 || { tail "$d/score.log"; exit 1; }
  sha256sum "$d/run.json" > "$d/scored.sha256"
done
.venv-eval/bin/python experiments/half_data/stats.py
