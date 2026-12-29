"""C1, before the freeze: false-positive rate and power of candidate tests for protocol 3.

Part 1: per-case noise of a rare_score difference, from real pairs of same-recipe runs (39 val cases): F1-F8, and R1/R4.
Part 2: 5 folds x 52 patients. Fold effect = delta + case noise + (run noise E - run noise P0). Tests:
 fixed  = protocol draft: SE from cases + run variance 8.5e-5, normal
 max    = run variance is the larger of 8.5e-5 and the moment estimate from the spread of the 5 fold effects, normal
 maxt   = same SE, t with 4 df;   fold_t = plain t-test on the 5 fold effects (4 df)"""
import itertools, json, sys
from pathlib import Path
import numpy as np
from scipy import stats
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(R / "Evals")]
from src.probe2_stats import rare
rng = np.random.default_rng(0); L = lambda p: json.loads((R / p / "scorecard.json").read_text())["cases"]
C = {f"F{i}": L(f"experiments/probes/runs/F{i}") for i in range(1, 9)} | {r: L(f"experiments/probes2/runs/{r}") for r in ("R1", "R4")}
ids = sorted(C["R1"]); sd = []
for a, b in [("R1", "R4"), *itertools.combinations([f"F{i}" for i in range(1, 9)], 2)][:12]:
    A, B = [C[a][i] for i in ids], [C[b][i] for i in ids]
    sd.append(np.std([rare([A[i] for i in ix]) - rare([B[i] for i in ix]) for ix in rng.integers(0, 39, (200, 39))]))
print("case SD of a difference on 39 cases: R1-R4 %.4f, other pairs %.4f-%.4f" % (sd[0], min(sd[1:]), max(sd[1:])))
N, K = 40000, 5; out = {}
for case39 in (float(np.median(sd)), 0.0179):          # same-recipe pairs; different recipes (protocol 2 B-C0)
    sc = case39 * np.sqrt(39 / 52)
    for run in (0.0092, 0.015, 0.02, 0.03):
        for delta in (0.0, 0.025, 0.035):
            d = delta + rng.normal(0, sc, (N, K)) + rng.normal(0, run * 2 ** .5, (N, K)); e = d.mean(1); v = d.var(1, ddof=1)
            se = lambda s2: np.sqrt(sc ** 2 / K + 2 * s2 / K)
            s2 = np.maximum(8.5e-5, (v - sc ** 2) / 2)
            q = {"fixed": e / se(8.5e-5) > 1.96, "max": e / se(s2) > 1.96, "maxt": e / se(s2) > stats.t.ppf(.975, 4), "fold_t": e / np.sqrt(v / K) > stats.t.ppf(.975, 4)}
            out[f"{case39:.4f} {run} {delta}"] = r = {k: round(float(x.mean()), 3) for k, x in q.items()}
            print(f"case SD {case39:.4f}  run SD {run:.4f}  true effect {delta:.3f}  P(declared better)", r)
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
