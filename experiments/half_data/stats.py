"""Verdict of CARD.md: P0 (experiments/probes3/runs) against H (half the training patients). D = P0 - H; positive = more patients help.

usage: PYTHONPATH=$PWD:$PWD/Evals python experiments/half_data/stats.py     (score.sh runs it after scoring)
"""
import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "Evals")]
from src import probe3_stats as S  # noqa: E402

MARGIN = 0.04
S.ARMS["H"] = {"arch": "plain", "lr": 0.01, "encoder_sha256": None}
S.RUNS.update({f"HF{k}": ("H", k) for k in range(5)})
P0, H = ([f"{a}F{k}" for k in range(5)] for a in ("P0", "H"))


def problems(meta):
    with mock.patch.object(S, "fold_file", lambda k: REPO / f"configs/half_data/fold{k}.json"):
        bad = S.invalid({r: m for r, m in meta.items() if r in H}, H)
    bad += S.invalid({r: m for r, m in meta.items() if r in P0}, P0)
    return bad + [f"{q} differs between P0 and H" for q in ("script_sha256", "code_sha256") if len({m[q] for m in meta.values()}) > 1]


def verdict(lo, hi):
    if lo > 0:
        return "MORE PATIENTS HELP" + (f" (small: whole interval below {MARGIN})" if hi < MARGIN else "")
    if hi < 0:
        return "H BETTER: look for an error"
    return "FLAT" if -MARGIN < lo and hi < MARGIN else "INCONCLUSIVE"


def analyse(cards, n_boot=2000):
    p, h = S.pool(cards, "P0"), S.pool(cards, "H")
    ids = sorted(p)
    if len(ids) != 259 or sorted(h) != ids:
        raise SystemExit("[half_data] the arms do not cover the same 259 cases")
    d = np.array([S.rare(cards[a]["cases"].values()) - S.rare(cards[b]["cases"].values()) for a, b in zip(P0, H)])
    lo, hi = (float(x) for x in stats.ttest_1samp(d, 0).confidence_interval(0.95))
    boot = [S.rare([p[ids[j]] for j in ix]) - S.rare([h[ids[j]] for j in ix]) for ix in np.random.default_rng(0).integers(0, 259, (n_boot, 259))]
    having = {}
    for r in S.RARE:
        s = [i for i in ids if sum(x["vox"] for x in p[i][r]["lesions"]) > S.SPECK_VOX]
        having[r] = {"n": len(s), "P0": S.means([p[i] for i in s])[r]["global_dice"], "H": S.means([h[i] for i in s])[r]["global_dice"]}
    return {"D": float(d.mean()), "ci95": [lo, hi], "per_fold": d.tolist(), "verdict": verdict(lo, hi),
            "secondary": {"pooled_ci95_case_noise_only": np.percentile(boot, [2.5, 97.5]).tolist(), "dice_in_patients_with_tissue": having},
            "P0": S.describe(p), "H": S.describe(h)}


def main(runs=HERE / "runs", p0_runs=REPO / "experiments/probes3/runs", out=HERE / "results.json"):
    where = {r: Path(p0_runs if r in P0 else runs) / r for r in P0 + H}
    meta = {r: json.loads((d / "run.json").read_text()) for r, d in where.items() if (d / "run.json").exists()}
    if bad := problems(meta):
        raise SystemExit("[half_data] no verdict: " + "; ".join(bad))
    for line in (HERE / "FROZEN.sha256").read_text().splitlines():
        sha, f = line.split(maxsplit=1)
        if S.sha256(REPO / f) != sha:
            raise SystemExit(f"[half_data] no verdict: {f} changed after the freeze")
    res = analyse({r: json.loads((d / "scorecard.json").read_text()) for r, d in where.items()})
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"D = P0 - H rare_score {res['D']:+.4f} [{res['ci95'][0]:+.4f}, {res['ci95'][1]:+.4f}]  {res['verdict']}   per fold "
          + " ".join(f"{v:+.3f}" for v in res["per_fold"]))
    for a in ("P0", "H"):
        print(a, end="  ")
        S.print_arm(res[a])
    print("secondary", json.dumps(res["secondary"]))


if __name__ == "__main__":
    main()
