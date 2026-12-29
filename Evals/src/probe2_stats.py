"""Round 2 analysis, exactly as PROBE-PROTOCOL-2.md section 5 fixes it: C0 control, B naming loss, T naming loss + transplant.

usage: python -m src.probe2_stats --runs <dir with R1..R6/{scorecard.json,run.json}> --out <json>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from src.metrics.evaluate import CKPT_METRICS, rare_score
from src.metrics.paired import REGIONS, _ckpt
from sklearn.metrics import roc_auc_score

from src.probe_linear import case_weights
from src.probe_stats import REPO, check_protocol, holm, mechanism, region_dice

PROTOCOL = REPO.parent / "BraTS/docs/PROBE-PROTOCOL-2.md"
FROZEN = REPO / "experiments/probes2/PROTOCOL.sha256"
RUNS = {"R1": ("C0", 201), "R2": ("B", 202), "R3": ("T", 203), "R4": ("C0", 204), "R5": ("B", 205), "R6": ("T", 206)}
EPOCHS, STEPS = 12, 440
INIT_SHA = "c7f3977ebb73e9253e3d2264034cc2bbd95056cf21b511134ad0990625f7a639"    # ep095.pt
PRIOR_VAR, PRIOR_DF = 8.5e-5, 4    # run-to-run variance of rare_score from the four interaction contrasts of round 1
PRIMARY = ("B-C0", "T-C0")


def rare(cases):
    m = {}
    for r in REGIONS:
        v = {k: [c[r][k] for c in cases if c[r][k] is not None] for k in CKPT_METRICS}
        m[r] = {k: float(np.mean(x)) if x else None for k, x in v.items()}
    return rare_score(m)


def invalid(runs):
    if miss := [r for r in RUNS if r not in runs]:
        return [f"missing runs {miss}"]
    bad = []
    for r, (arm, seed) in RUNS.items():
        m = runs[r]
        ok = {"status": m["status"] == "completed", "cases": m["n_ok"] == m["n_total"] == 39, "epochs": m["epochs"] == EPOCHS,
              "updates": m["updates"] >= 0.95 * EPOCHS * STEPS, "non-finite": m["nonfinite"] <= 0.05 * EPOCHS * STEPS,
              "arm": (m["naming"], m["cc_bank"]) == (arm != "C0", arm == "T"), "seed": m["seed"] == seed,
              "start weights": m["init_sha256"] == INIT_SHA, "lr": m["lr"] == 0.005, "round 1 switches off": not any(m["flags"]),
              "load errors": m["load_errors"] == 0}
        bad += [f"{r}: {k}" for k, v in ok.items() if not v]
    return bad + ["script_sha256 differs across runs"] * (len({m["script_sha256"] for m in runs.values()}) > 1)


def naming_readout(d):
    """Naming inside the tumour, without threshold effects. Per tissue against NET, voxels weighted so every case counts the same:
    auc of the margin logit(k) - logit(NET); recall = share of k voxels with margin > 0; net_kept = share of NET voxels with
    margin <= 0. A moved cut changes recall and net_kept against each other and leaves auc alone; better features raise auc."""
    z = [np.load(f) for f in sorted(Path(d).glob("*.npz"))]
    if not z:
        raise SystemExit(f"[probe2_stats] no feature files in {d}")
    lab, lg = np.concatenate([a["vox_label"] for a in z]), np.concatenate([a["vox_logit"] for a in z]).astype(float)
    case, out = np.concatenate([np.full(len(a["vox_label"]), i) for i, a in enumerate(z)]), {}
    for name, k in (("ET", 1), ("CC", 3), ("ED", 4)):
        m = np.isin(lab, (2, k))
        y, s, w = lab[m] == k, lg[m, k] - lg[m, 2], case_weights(lab[m], case[m])
        out[name] = {"auc": float(roc_auc_score(y, s, sample_weight=w)), "recall": float(np.average(s[y] > 0, weights=w[y])),
                     "net_kept": float(np.average(s[~y] <= 0, weights=w[~y])), "cases": int(len(np.unique(case[m][y])))}
    return out


def cc_false_alarms(card):
    return sum(not c["CC"]["lesions"] and c["CC"]["pred_any"] for c in card["cases"].values())


def analyse(cards, n_boot=2000):
    ids = sorted(next(iter(cards.values()))["cases"])
    if any(sorted(c["cases"]) != ids for c in cards.values()):
        raise SystemExit("[probe2_stats] runs cover different cases")
    arms = {a: [r for r in RUNS if RUNS[r][0] == a] for a in ("C0", "B", "T")}
    n = len(arms["C0"])
    cases = {r: [cards[r]["cases"][i] for i in ids] for r in RUNS}
    y = {r: rare(cases[r]) for r in RUNS}
    within = sum(np.var([y[r] for r in rs], ddof=1) * (n - 1) for rs in arms.values())
    df = PRIOR_DF + 3 * (n - 1)
    var = (within + PRIOR_DF * PRIOR_VAR) / df
    boot = {r: [] for r in RUNS}
    for ix in np.random.default_rng(0).integers(0, len(ids), (n_boot, len(ids))):
        for r in RUNS:
            boot[r].append(rare([cases[r][i] for i in ix]))
    mean = lambda f, a: np.mean([f(r) for r in arms[a]], 0)  # noqa: E731
    out = {"rare_score": y, "checkpoint_score": {r: _ckpt(cases[r]) for r in RUNS}, "run_sd": float(np.sqrt(var)), "df": df}
    dice = {r: region_dice(cards[r]) for r in RUNS}
    mech = {r: mechanism(cards[r]) for r in RUNS}
    for a, b in (("B", "C0"), ("T", "C0"), ("T", "B")):
        sc = np.std(mean(lambda r: np.array(boot[r], float), a) - mean(lambda r: np.array(boot[r], float), b), ddof=1)
        se = float(np.hypot(sc, np.sqrt(2 * var / n)))
        e, q = float(mean(y.get, a) - mean(y.get, b)), float(stats.t.ppf(0.975, df)) * se
        d = {k: float(mean(lambda r: dice[r][k], a) - mean(lambda r: dice[r][k], b)) for k in REGIONS}
        fa = float(mean(lambda r: cc_false_alarms(cards[r]), a) - mean(lambda r: cc_false_alarms(cards[r]), b))
        guard = {"WT, TC >= -0.010": min(d["WT"], d["TC"]) >= -0.010, "ED >= -0.050": d["ED"] >= -0.050, "CC false alarms <= +2": fa <= 2}
        out[f"{a}-{b}"] = {"effect": e, "se": se, "ci95": [e - q, e + q], "p": float(2 * stats.t.sf(abs(e) / se, df)), "global_dice": d,
                           "cc_false_alarm_cases": fa, "guardrails": guard,
                           "mechanism": {k: float(mean(lambda r: mech[r][k], a) - mean(lambda r: mech[r][k], b)) for k in ("hallucinated", "missed", "lesions_found")}}
    for k, p in holm({k: out[k]["p"] for k in PRIMARY}).items():
        o = out[k]
        o["p_holm"] = p
        o["verdict"] = "PASS" if p < 0.05 and o["effect"] > 0 and all(o["guardrails"].values()) else "FAIL"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    check_protocol(PROTOCOL, FROZEN)
    d = Path(a.runs)
    meta = {r: json.loads((d / r / "run.json").read_text()) for r in RUNS if (d / r / "run.json").exists()}
    if bad := invalid(meta):
        raise SystemExit("[probe2_stats] no verdict: " + "; ".join(bad))
    res = analyse({r: json.loads((d / r / "scorecard.json").read_text()) for r in RUNS})
    for k in ("B-C0", "T-C0", "T-B"):
        o = res[k]
        print(f"{k:5} rare {o['effect']:+.4f} [{o['ci95'][0]:+.4f}, {o['ci95'][1]:+.4f}] {o.get('verdict', 'secondary')}  CC FA {o['cc_false_alarm_cases']:+.1f}  "
              + " ".join(f"{r} {v:+.3f}" for r, v in o["global_dice"].items()) + f"  {o['mechanism']}")
    res["naming"] = {r: {s: naming_readout(d / r / "features" / s) for s in ("train", "val")} for r in RUNS}
    for arm in ("C0", "B", "T"):
        v = lambda s, k, q: np.mean([res["naming"][r][s][k][q] for r in RUNS if RUNS[r][0] == arm])  # noqa: E731,B023
        print(f"naming {arm:2} (train/val) " + "  ".join(f"{k} " + " ".join(f"{q} {v('train', k, q):.3f}/{v('val', k, q):.3f}" for q in ("auc", "recall", "net_kept")) for k in ("ET", "CC", "ED")))
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
