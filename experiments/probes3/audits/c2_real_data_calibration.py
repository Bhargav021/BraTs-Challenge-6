"""C2, before the freeze: the C1 question on real per-case scores instead of normal noise.

One simulated study: per fold draw 52 cases with replacement from the 39 val cases, stratified by CC/ED present, and two different
real runs (F1-F8) as "E" and "P0" in random order. Random order makes the null true by construction (symmetric d_k).
extra = added normal run noise per arm (scratch training noisier than the fine-tunes); rho = share of it common to all folds of an arm.
draft = SE from cases and the fixed run variance 8.5e-5; t = paired t-test on 5 folds. Rates are one-sided: target 0.025."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy import stats
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(R / "Evals")]
from src.probe2_stats import rare
rng = np.random.default_rng(0); t0 = time.time()
C = [json.loads((R / f"experiments/probes/runs/F{i}/scorecard.json").read_text())["cases"] for i in range(1, 9)]
ids = sorted(C[0]); C = [[c[i] for i in ids] for c in C]
aud = json.loads((R / "experiments/b0/eval_kaggle/eval/labels/label_audit.json").read_text())
aud = {r["case_id"]: r for r in aud} if isinstance(aud, list) and "case_id" in aud[0] else aud.get("cases", aud) if isinstance(aud, dict) else {r["id"]: r for r in aud}
vox = lambda i: aud[i]["voxels"]
key = np.array([2 * (vox(i)[2] > 10) + (vox(i)[3] > 10) for i in ids]); groups = [np.flatnonzero(key == k) for k in np.unique(key)]
sizes = [round(52 * len(g) / 39) for g in groups]; print("strata in val", [len(g) for g in groups], "drawn per fold", sizes)
D = []                                                    # fold differences from real cases and runs
while len(D) < 20000 and time.time() - t0 < 75:
    ix = np.concatenate([rng.choice(g, n) for g, n in zip(groups, sizes)]); a, b = rng.choice(8, 2, replace=False)
    D.append(rare([C[a][i] for i in ix]) - rare([C[b][i] for i in ix]))
D = np.array(D); D = np.concatenate([D, -D]); assert np.isfinite(D).all()
print(f"{len(D)//2} real fold differences, SD {D.std():.4f}, excess kurtosis {stats.kurtosis(D):.2f}")
case_sd = .0181 * np.sqrt(39 / 52); N, crit = 100000, stats.t.ppf(.975, 4); out = {}
for extra in (0.0, 0.015, 0.03):
    for rho in (0.0, 0.2) if extra else (0.0,):
        d = rng.choice(D, (N, 5)) + 2 ** .5 * extra * (np.sqrt(1 - rho) * rng.normal(size=(N, 5)) + np.sqrt(rho) * rng.normal(size=(N, 1)))
        for delta in (0.0, 0.025, 0.035, 0.05, 0.075):
            m = d.mean(1) + delta; r = {"draft": float((m / np.sqrt(case_sd ** 2 / 5 + 2 * 8.5e-5 / 5) > 1.96).mean()),
                                        "t": float((m / (d.std(1, ddof=1) / 5 ** .5) > crit).mean())}
            out[f"extra={extra} rho={rho} delta={delta}"] = r
            print(f"extra run SD {extra:.3f} shared {rho:.1f} true gain {delta:.3f}  draft {r['draft']:.3f}  t {r['t']:.3f}")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
