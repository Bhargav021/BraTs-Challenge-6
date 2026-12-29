#!/usr/bin/env bash
# Score runs R1-R6 and compute the verdicts of docs/PROBE-PROTOCOL-2.md. usage: score_probes2.sh [runs dir]
set -euo pipefail
cd "$(dirname "$0")/.."
R=$(realpath "${1:-experiments/probes2/runs}"); OUT=$(dirname "$R")/results; mkdir -p "$OUT"
export PYTHONPATH=$PWD:$PWD/Evals EVAL_WORKERS=3 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in "$R"/R?; do
  [ -f "$d/scorecard_brats2025.json" ] || nice -n 19 .venv-eval/bin/python -m src.metrics.evaluate --pred-dir "$d/preds" --out-dir "$d"
done
nice -n 19 .venv-eval/bin/python -m src.probe2_stats --runs "$R" --out "$OUT/R.json" | tee "$OUT/R.txt"
