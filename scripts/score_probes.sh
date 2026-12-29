#!/usr/bin/env bash
# Score downloaded probe runs and compute the verdicts of docs/PROBE-PROTOCOL.md. CPU, one heavy job at a time.
#   score_probes.sh [runs dir, default experiments/probes/runs]     runs/{F1..F8,G1,G3,G4,G5}
set -euo pipefail
cd "$(dirname "$0")/.."
R=$(realpath "${1:-experiments/probes/runs}"); OUT=$(dirname "$R")/results; mkdir -p "$OUT"
export PYTHONPATH=$PWD:$PWD/Evals EVAL_WORKERS=3 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="nice -n 19 .venv-eval/bin/python"
# G0 = ep095 on val with the D-019 rule as pred_post: the reference of G1, G3 and G4
[ -d "$R/G0/preds" ] || $py - "$R/G0/preds" <<'P'
import sys
from pathlib import Path
import numpy as np
from src.pp_tune import CURRENT, apply_rule
out = Path(sys.argv[1]); out.mkdir(parents=True)
for f in sorted(Path("experiments/b0/selection_d018/pp_d019/val_ep095/preds").glob("*.npz")):
    z = dict(np.load(f)); post = apply_rule(z["pred_raw"], CURRENT)
    assert np.array_equal(post, z.pop("pred_tuned")), f"{f}: not the D-019 rule"
    np.savez_compressed(out / f.name, **{**z, "pred_post": post})
P
for k in full ctx0 ctx8 ctx32; do   # context runs: the same box for all, see probe_single.BOX
  s="$R/G3/$k/preds"; [ $k = full ] && s="$R/G0/preds"
  [ -d "$R/G3box/$k/preds" ] || $py -c 'import sys; from src.probe_single import write_boxed as w; w(*sys.argv[1:])' "$s" "$R/G3box/$k/preds"
done
for d in "$R"/G0 "$R"/F? "$R"/G3/t* "$R"/G3box/* "$R"/G4 "$R"/G5; do
  [ -d "$d/preds" ] && [ ! -f "$d/scorecard_brats2025.json" ] && $py -m src.metrics.evaluate --pred-dir "$d/preds" --out-dir "$d"
done
rc=0
$py -m src.probe_stats --runs "$R" --out "$OUT/F.json" | tee "$OUT/F.txt" || rc=1
for f in F5 F6 F7 F8; do $py -m src.probe_linear gate --preds "$R/$f/preds" --out "$OUT/gate_$f.json" | tee "$OUT/gate_$f.txt" || rc=1; done
$py -m src.probe_linear g1 --features "$R/G1" --preds "$R/G0/preds" --out "$OUT/G1.json" | tee "$OUT/G1.txt" || rc=1
$py -m src.probe_linear g2 --features "$R/G1" --out "$OUT/G2.json" | tee "$OUT/G2.txt" || rc=1
$py -m src.probe_single --base "$R/G0/scorecard.json" --runs "$R" --out "$OUT/G345.json" | tee "$OUT/G345.txt" || rc=1
exit $rc
