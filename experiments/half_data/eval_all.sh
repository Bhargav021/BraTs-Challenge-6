#!/usr/bin/env bash
# The whole half-data evaluation in one go, once HF0..HF4 are in experiments/half_data/runs/. Stops at the first problem.
#   1 validity of all five folds (no scores)   2 frozen scoring and verdict (CARD.md)   3 frozen offset check (experiments/offset_check/CARD.md)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD:$PWD/Evals PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=experiments/offset_check
.venv-eval/bin/python experiments/half_data/check.py
sha256sum -c --quiet experiments/half_data/FROZEN.sha256 $O/DEPS.sha256
(cd $O && sha256sum -c --quiet CARD.sha256)
[ ! -e $O/half.log ] || { echo "$O/half.log exists: this check runs once" >&2; exit 1; }
time bash experiments/half_data/score.sh | tee experiments/half_data/score_all.log
[ -s experiments/half_data/results.json ]
if grep -q '"H BETTER' experiments/half_data/results.json; then echo "verdict asks to look for an error first: offset check not run" >&2; exit 1; fi
time nice -n 19 .venv-eval/bin/python $O/offset_check.py half | tee $O/half.part   # half.log appears only after a full run, so a crash can be resumed
mv $O/half.part $O/half.log
