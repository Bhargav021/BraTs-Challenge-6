#!/usr/bin/env bash
# Score the runs of docs/PROBE-PROTOCOL-3.md. usage: score_probes3.sh [runs dir]
# Arm E is scored only when all five E runs are complete (section 4); until then P0 is described without a verdict.
set -euo pipefail
cd "$(dirname "$0")/.."
R=$(realpath "${1:-experiments/probes3/runs}"); OUT=$(dirname "$R")/results; mkdir -p "$OUT"
export PYTHONPATH=$PWD:$PWD/Evals EVAL_WORKERS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
arms=P0 name=P0 flag=--p0-only
n=$( (grep -l '"status": "completed"' "$R"/EF[0-4]/run.json 2>/dev/null || true) | wc -l)
if [ "$n" = 5 ]; then arms="P0 E" name=E flag=; fi
for a in $arms; do
  for d in "$R/$a"F[0-4]; do
    [ -f "$d/run.json" ] || continue
    sha256sum -c --status "$d/scored.sha256" 2>/dev/null && continue      # a repeated run has another run.json: score again
    nice -n 19 .venv-eval/bin/python -m src.metrics.evaluate --pred-dir "$d/preds" --out-dir "$d" > "$d/score.log" 2>&1 || { tail "$d/score.log"; exit 1; }
    sha256sum "$d/run.json" > "$d/scored.sha256"
  done
done
nice -n 19 .venv-eval/bin/python -m src.probe3_stats --runs "$R" --out "$OUT/$name.json" $flag | tee "$OUT/$name.txt"
