#!/usr/bin/env bash
# Score T-check arm/fold dirs with evaluate.py exactly as scripts/score_probes3.sh does. usage: score.sh <arm>/F<k> ...
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export PYTHONPATH=$PWD:$PWD/Evals EVAL_WORKERS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
S=experiments/probes3/t_check/scored
for d in "$@"; do
  nice -n 19 .venv-eval/bin/python -m src.metrics.evaluate --pred-dir "$S/$d/preds" --out-dir "$S/$d" > "$S/$d/score.log" 2>&1 \
    || { tail "$S/$d/score.log"; exit 1; }
  echo "scored $d $(date +%T)"
done
