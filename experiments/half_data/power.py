"""What can 3 or 5 folds show? Fold differences of real probe runs (as experiments/probes3/audits/c2_real_data_calibration.py), plus extra
run noise of scratch training. Estimates. SHOWN: 95% t interval above 0. FLAT: interval inside -0.04 to +0.04 and not above 0."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R), str(R / "Evals")]
from src.probe2_stats import rare  # noqa: E402

rng = np.random.default_rng(0)
C = [json.loads((R / f"experiments/probes/runs/F{i}/scorecard.json").read_text())["cases"] for i in range(1, 9)]
ids = sorted(C[0])
C = [[c[i] for i in ids] for c in C]
aud = json.loads((R / "experiments/b0/eval_kaggle/eval/labels/label_audit.json").read_text())
key = np.array([2 * (aud[i]["voxels"][2] > 10) + (aud[i]["voxels"][3] > 10) for i in ids])
groups = [np.flatnonzero(key == k) for k in np.unique(key)]
D = []
for _ in range(4000):
    ix = np.concatenate([rng.choice(g, round(52 * len(g) / 39)) for g in groups])
    a, b = rng.choice(8, 2, replace=False)
    D.append(rare([C[a][i] for i in ix]) - rare([C[b][i] for i in ix]))
D = np.array(D + [-v for v in D])
out = {"fold_difference_sd": round(float(D.std()), 4)}
for n in (3, 5):
    for extra in (0.0, 0.015, 0.03):
        d = rng.choice(D, (40000, n)) + 2 ** .5 * extra * rng.normal(size=(40000, n))
        h = stats.t.ppf(.975, n - 1) * d.std(1, ddof=1) / n ** .5
        for true in (0.0, 0.02, 0.04, 0.06, 0.08):
            m = d.mean(1) + true
            shown = m - h > 0
            out[f"folds={n} extra={extra} true={true}"] = {"SHOWN": round(float(shown.mean()), 3), "FLAT": round(float((~shown & (m - h > -.04) & (m + h < .04)).mean()), 3),
                                                             "median_half_width": round(float(np.median(h)), 3)}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, v)
