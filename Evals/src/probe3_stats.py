"""Round 3 analysis, exactly as PROBE-PROTOCOL-3.md section 5 fixes it: P0 (B0) against E (pretrained encoder), five folds.

usage: python -m src.probe3_stats --runs <dir with P0F0..P0F4,EF0..EF4/{scorecard.json,run.json}> --out <json> [--p0-only]
--p0-only describes the P0 folds that are present, without a verdict.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from src.metrics.evaluate import CKPT_METRICS, SPECK_VOX, checkpoint_score, rare_score
from src.metrics.paired import REGIONS
from src.probe2_stats import cc_false_alarms
from src.probe_stats import REPO, check_protocol

PROTOCOL = REPO.parent / "BraTS/docs/PROBE-PROTOCOL-3.md"
FROZEN = REPO / "experiments/probes3/PROTOCOL.sha256"
ARMS = {"P0": {"arch": "plain", "lr": 0.01, "encoder_sha256": None},
        "E": {"arch": "resencl", "lr": 0.001, "encoder_sha256": "7a847af785635335c00e711d16ff4d225d86ecd5992b14c059df2b520e3ee933"}}
RUNS = {f"{a}F{k}": (a, k) for a in ARMS for k in range(5)}
EPOCHS, STEPS = 72, 416   # 207-208 train cases: ceil(n / 2 ranks) = 104 cases x 4 patches
RARE = ("ET", "CC", "ED")


def fold_file(k):
    return REPO / f"configs/cv5/fold{k}.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def invalid(runs, need=RUNS):
    bad = [f"{r}: missing" for r in need if r not in runs]
    for r, m in runs.items():
        arm, k = RUNS[r]
        n = json.loads(fold_file(k).read_text())["n_val"]
        ok = {"status": m["status"] == "completed", "epochs": m["epochs"] == EPOCHS, "updates": m["updates"] >= 0.95 * EPOCHS * STEPS,
              "non-finite": m["nonfinite"] <= 0.05 * EPOCHS * STEPS, "load errors": m["load_errors"] == 0,
              "cases": m["n_ok"] == m["n_total"] == n, "seed": m["seed"] == 301 + k, "run name": m["run"] == r,
              "no extra loss or data": not m["naming"] and not m["cc_bank"],
              "fold file": m["splits_sha256"] == sha256(fold_file(k)), **{q: m[q] == v for q, v in ARMS[arm].items()}}
        bad += [f"{r}: {q}" for q, v in ok.items() if not v]
    return bad + [f"{k} differs across runs" for k in ("script_sha256", "code_sha256") if len({m[k] for m in runs.values()}) > 1]


def pool(cards, arm):
    """{case: scores} over the arm's folds. Each run must hold exactly its fold's val cases, so every patient counts once."""
    out = {}
    for r, card in cards.items():
        if RUNS[r][0] != arm:
            continue
        if sorted(card["cases"]) != sorted(json.loads(fold_file(RUNS[r][1]).read_text())["val_ids"]):
            raise SystemExit(f"[probe3_stats] {r}: scored cases are not the val cases of its fold")
        if card["meta"].get("rules") != "strict":
            raise SystemExit(f"[probe3_stats] {r}: strict scorecards only (D-016)")
        out |= card["cases"]
    return out


def means(cases):
    v = {r: {k: [c[r][k] for c in cases if c[r][k] is not None] for k in CKPT_METRICS} for r in REGIONS}
    return {r: {k: float(np.mean(x)) if x else None for k, x in m.items()} for r, m in v.items()}


def rare(cases):
    """rare_score, but a tissue without a finite score stops: evaluate.rare_score would average the other tissues instead."""
    m = means(cases)
    if bad := [r for r in RARE if not all(v is not None and np.isfinite(v) for v in m[r].values())]:
        raise SystemExit(f"[probe3_stats] rare_score undefined, no finite score for {bad}")
    return rare_score(m)


def full_rare(cases):
    """rare_score with every patient counted: a tissue that is absent and not predicted scores 1 instead of being skipped."""
    return float(np.mean([[1.0 if c[r][k] is None else c[r][k] for r in RARE for k in CKPT_METRICS] for c in cases]))


def describe(cases):
    m = means(cases.values())
    return {"n": len(cases), "regions": m, "rare_score": rare(cases.values()), "checkpoint_score": checkpoint_score(m),
            "cc_false_alarm_cases": cc_false_alarms({"cases": cases})}


def analyse(cards, n_boot=2000):
    p0, e = pool(cards, "P0"), pool(cards, "E")
    ids = sorted(p0)
    if len(ids) != 259 or sorted(e) != ids:
        raise SystemExit("[probe3_stats] the arms do not cover the same 259 cases")
    # primary: paired t-test over the folds, 4 df
    fold = {a: [rare(cards[f"{a}F{k}"]["cases"].values()) for k in range(5)] for a in ARMS}
    d = np.subtract(fold["E"], fold["P0"])
    t = stats.ttest_1samp(d, 0)
    effect, p, ci = float(d.mean()), float(t.pvalue), [float(x) for x in t.confidence_interval(0.95)]
    # guardrails: pooled out-of-fold cases
    dp, de = describe(p0), describe(e)
    dice = {r: de["regions"][r]["global_dice"] - dp["regions"][r]["global_dice"] for r in REGIONS}
    fa = {"P0": dp["cc_false_alarm_cases"], "E": de["cc_false_alarm_cases"]}
    guard = {"WT, TC >= -0.010": min(dice["WT"], dice["TC"]) >= -0.010, "ED >= -0.050": dice["ED"] >= -0.050,
             "CC false alarms <= +15": fa["E"] - fa["P0"] <= 15}
    # secondary, never decides
    boot = [rare([e[ids[j]] for j in ix]) - rare([p0[ids[j]] for j in ix])
            for ix in np.random.default_rng(0).integers(0, len(ids), (n_boot, len(ids)))]
    positive = {}
    for r in ("CC", "ED"):
        s = [i for i in ids if sum(x["vox"] for x in p0[i][r]["lesions"]) > SPECK_VOX]
        positive[r] = {"n": len(s), "P0": means([p0[i] for i in s])[r], "E": means([e[i] for i in s])[r]}
    return {"effect": effect, "ci95": ci, "p": p, "df": int(t.df), "per_fold": d.tolist(), "rare_score_per_fold": fold,
            "global_dice": dice, "cc_false_alarm_cases": fa, "guardrails": guard,
            "verdict": "PASS" if p < 0.05 and effect > 0 and all(guard.values()) else "FAIL",
            "secondary": {"every_patient_effect_per_fold": [full_rare(cards[f"EF{k}"]["cases"].values()) - full_rare(cards[f"P0F{k}"]["cases"].values()) for k in range(5)],
                          "pooled_rare_effect": de["rare_score"] - dp["rare_score"],
                          "pooled_ci95_case_noise_only": np.percentile(boot, [2.5, 97.5]).tolist(),
                          "checkpoint_effect": de["checkpoint_score"] - dp["checkpoint_score"], "positive_cases": positive}, "P0": dp, "E": de}


def print_arm(o):
    print(f"n {o['n']}  rare {o['rare_score']:.4f}  checkpoint {o['checkpoint_score']:.4f}  CC false-alarm cases {o['cc_false_alarm_cases']}")
    for r, m in o["regions"].items():
        print(f"  {r:4}" + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p0-only", action="store_true", help="describe the P0 folds present, no verdict")
    a = ap.parse_args(argv)
    d, need = Path(a.runs), [r for r in RUNS if not a.p0_only or RUNS[r][0] == "P0"]
    if not a.p0_only:
        check_protocol(PROTOCOL, FROZEN)
    meta = {r: json.loads((d / r / "run.json").read_text()) for r in need if (d / r / "run.json").exists()}
    bad = invalid(meta, need)
    if (bad and not a.p0_only) or not meta:
        raise SystemExit("[probe3_stats] no verdict: " + "; ".join(bad))
    cards = {r: json.loads((d / r / "scorecard.json").read_text()) for r in meta}
    if a.p0_only:
        res = {"runs": list(meta), "problems": bad, **describe(pool(cards, "P0"))}
        print(f"P0 out-of-fold, descriptive only. Folds present: {' '.join(meta)}. Problems: {'; '.join(bad) or 'none'}")
        print_arm(res)
    else:
        res = analyse(cards)
        for arm in ARMS:
            print(arm, end="  ")
            print_arm(res[arm])
        s = res["secondary"]
        print(f"PRIMARY E-P0 rare, mean of 5 folds {res['effect']:+.4f} [{res['ci95'][0]:+.4f}, {res['ci95'][1]:+.4f}] p {res['p']:.4f} "
              f"(t, 4 df)  {res['verdict']}   per fold " + " ".join(f"{v:+.3f}" for v in res["per_fold"]))
        print("guardrails (pooled)", res["guardrails"], {r: round(v, 4) for r, v in res["global_dice"].items()}, res["cc_false_alarm_cases"])
        print("secondary, never decides: pooled rare {:+.4f} [{:+.4f}, {:+.4f}] (case noise only)  checkpoint {:+.4f}".format(
            s["pooled_rare_effect"], *s["pooled_ci95_case_noise_only"], s["checkpoint_effect"]))
        print(f"secondary, every patient counted: {np.mean(s['every_patient_effect_per_fold']):+.4f}")
        for r, v in s["positive_cases"].items():
            print(f"  {r}-positive n {v['n']}  " + "  ".join(f"{k} {v['P0'][k]:.3f} -> {v['E'][k]:.3f}" for k in CKPT_METRICS))
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
