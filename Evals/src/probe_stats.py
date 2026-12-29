"""F probes: analysis of the 2x2x2 factorial exactly as PROBE-PROTOCOL.md section 5 fixes it (S, L, P; runs F1-F8).

usage: python -m src.probe_stats --runs <dir with F1..F8/{scorecard.json,scorecard_brats2025.json,run.json}> --out <json>
Refuses to run when the protocol text differs from its frozen hash (the amendment log may grow) or a run is invalid.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from src.metrics.evaluate import SPECK_VOX
from src.metrics.paired import REGIONS, _ckpt

REPO = Path(__file__).resolve().parents[2]
PROTOCOL = REPO.parent / "BraTS/docs/PROBE-PROTOCOL.md"
FROZEN = REPO / "experiments/probes/PROTOCOL.sha256"
FACTORS = "SLP"
DESIGN = {"F1": (0, 0, 0), "F2": (1, 0, 0), "F3": (0, 1, 0), "F4": (1, 1, 0),
          "F5": (0, 0, 1), "F6": (1, 0, 1), "F7": (0, 1, 1), "F8": (1, 1, 1)}
SEEDS = {r: 101 + i for i, r in enumerate(DESIGN)}
BLOCKS = {"A": ("F1", "F4", "F6", "F7"), "B": ("F2", "F3", "F5", "F8")}
CLASSES = ("ET", "CC", "ED")
EPOCHS, STEPS = 12, 440
_X = 2 * np.array([DESIGN[r] for r in DESIGN]) - 1                       # -1/+1 coding, runs in DESIGN order
MAIN = {f: _X[:, i] / 4 for i, f in enumerate(FACTORS)}                  # mean of 4 on - mean of 4 off
INTER = [_X[:, 0] * _X[:, 1] / 4, _X[:, 0] * _X[:, 2] / 4, _X[:, 1] * _X[:, 2] / 4, _X.prod(1) / 4]


def protocol_hash(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").split("## 8. Amendments")[0].encode()).hexdigest()


def check_protocol(doc=PROTOCOL, frozen=FROZEN):
    if protocol_hash(doc) != Path(frozen).read_text().strip():
        raise SystemExit(f"[probe_stats] {doc} changed after it was frozen: no verdict (protocol section 4)")


def invalid(runs):
    """Reasons the factorial cannot be judged (protocol section 3)."""
    bad = [f"{r}: missing" for r in DESIGN if r not in runs]
    for r, m in runs.items():
        checks = {"status": m["status"] == "completed", "predictions": m["n_ok"] == m["n_total"] == 39,
                  "epochs": m["epochs"] == EPOCHS, "nonfinite": m["nonfinite"] <= 0.05 * EPOCHS * STEPS,
                  "updates": m["updates"] >= 0.95 * EPOCHS * STEPS, "flags": tuple(m["flags"]) == DESIGN[r],
                  "seed": m["seed"] == SEEDS[r]}
        bad += [f"{r}: {k}" for k, ok in checks.items() if not ok]
    for k in ("script_sha256", "init_sha256"):
        if len({m[k] for m in runs.values()}) > 1:
            bad.append(f"{k} differs across runs")
    return bad


def holm(p):
    out, top = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        top = max(top, min(1.0, v * (len(p) - i)))
        out[k] = top
    return out


def effects(cards, n_boot=2000):
    """Main effects on the checkpoint score. SE^2 = case-bootstrap variance + mean squared interaction contrast (4 df)."""
    ids = sorted(cards["F1"]["cases"])
    if any(sorted(cards[r]["cases"]) != ids for r in DESIGN):
        raise SystemExit("[probe_stats] runs cover different cases")
    cases = [[cards[r]["cases"][i] for i in ids] for r in DESIGN]
    y = np.array([_ckpt(c) for c in cases])
    rng, boot = np.random.default_rng(0), []
    for ix in rng.integers(0, len(ids), (n_boot, len(ids))):
        boot.append([_ckpt([c[i] for i in ix]) for c in cases])
    boot = np.array(boot, float)
    se_train = float(np.sqrt(np.mean([(w @ y) ** 2 for w in INTER])))
    out = {"scores": dict(zip(DESIGN, y.tolist())), "se_train": se_train, "interactions": [float(w @ y) for w in INTER]}
    for f, w in MAIN.items():
        e, sc = float(w @ y), float(np.std(boot @ w, ddof=1))
        se = float(np.hypot(sc, se_train))
        q = stats.t.ppf(0.975, 4) * se
        out[f] = {"effect": e, "se_case": sc, "se": se, "ci95": [e - q, e + q], "p": float(2 * stats.t.sf(abs(e) / se, 4))}
    for f, p in holm({f: out[f]["p"] for f in FACTORS}).items():
        out[f]["p_holm"] = p
    return out


def mechanism(card):
    """ET + CC + ED counts. A class is present when GT has a lesion > 10 voxels; speck-only cases are left out."""
    m = dict.fromkeys(("hallucinated", "missed", "lesions_found", "lesions_total"), 0)
    for c in card["cases"].values():
        for k in CLASSES:
            les = [l for l in c[k]["lesions"] if l["vox"] > SPECK_VOX]
            m["hallucinated"] += not c[k]["lesions"] and c[k]["pred_any"]
            m["missed"] += bool(les) and not c[k]["pred_any"]
            m["lesions_found"] += sum(l["detected"] for l in les)
            m["lesions_total"] += len(les)
    return m


def region_dice(card):
    out = {r: card["regions"][r]["global_dice_mean"] for r in REGIONS}
    if none := [r for r, v in out.items() if v is None]:
        raise SystemExit(f"[probe_stats] no scored case for {none}")
    return out


def verdict(effect, p_holm, d_halluc, d_missed, d_found, n_lesions, d_wt, d_tc, both=False):
    """Protocol section 5. both: the expected mechanism needs fewer misses too (factor P)."""
    if min(d_wt, d_tc) < -0.010 or d_found < -0.05 * n_lesions or d_halluc + d_missed >= 0:
        return "DROP"
    if effect > 0 and p_holm < 0.05 and d_halluc < 0 and (d_missed < 0 or not both):
        return "CONFIRMED"
    return "PROMISING" if effect >= 0.010 else "DROP"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    check_protocol()
    d = Path(a.runs)
    meta = {r: json.loads((d / r / "run.json").read_text()) for r in DESIGN if (d / r / "run.json").exists()}
    if bad := invalid(meta):
        raise SystemExit("[probe_stats] no verdict, invalid factorial: " + "; ".join(bad))
    cards = {r: json.loads((d / r / "scorecard.json").read_text()) for r in DESIGN}
    if any(c["meta"].get("rules") != "strict" for c in cards.values()):
        raise SystemExit("[probe_stats] strict scorecards only (D-016)")
    res = effects(cards)
    mech = {r: mechanism(cards[r]) for r in DESIGN}
    reg = {r: region_dice(cards[r]) for r in DESIGN}
    c25 = [json.loads((d / r / "scorecard_brats2025.json").read_text())["summary"]["mean_dice"] for r in DESIGN]
    con = lambda f, tab, k: float(MAIN[f] @ np.array([tab[r][k] for r in DESIGN], float))  # noqa: E731
    print("factor  effect   95% CI             p_holm  halluc  missed  found   dWT     dTC     d2025   verdict")
    for f in FACTORS:
        e = res[f]
        e.update({"mechanism": {k: con(f, mech, k) for k in mech["F1"]}, "global_dice": {k: con(f, reg, k) for k in REGIONS},
                  "brats2025_mean_dice": float(MAIN[f] @ np.array(c25))})
        m, g = e["mechanism"], e["global_dice"]
        e["verdict"] = verdict(e["effect"], e["p_holm"], m["hallucinated"], m["missed"], m["lesions_found"],
                               mech["F1"]["lesions_total"], g["WT"], g["TC"], both=f == "P")
        print(f"{f}      {e['effect']:+.4f}  [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}]  {e['p_holm']:.3f}   {m['hallucinated']:+.2f}   "
              f"{m['missed']:+.2f}   {m['lesions_found']:+.2f}   {g['WT']:+.4f} {g['TC']:+.4f} {e['brats2025_mean_dice']:+.4f}  {e['verdict']}")
    res.update({"mechanism_per_run": mech, "global_dice_per_run": reg, "protocol_sha256": Path(FROZEN).read_text().strip()})
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
