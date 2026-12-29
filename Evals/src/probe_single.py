"""G3, G4 and G5 verdicts of PROBE-PROTOCOL.md section 5, from strict scorecards (case bootstrap, 2,000 draws, seed 0).

usage: python -m src.probe_single --base <ep095 val D-019 scorecard.json> --runs <dir with G3/<modality>, G3box/<context>, G4, G5> --out <json>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.metrics.evaluate import SPECK_VOX
from src.metrics.paired import _ckpt
from src.probe_stats import check_protocol, mechanism

CLASSES = ("ET", "NET", "CC", "ED")
ABLATIONS = ("t1c", "t1n", "t2f", "t2w")
BOX = 8   # context runs are compared inside the GT box grown by this much: the network paints tumour into blanked areas


def inside_box(pred, gt, k):
    """pred with everything outside the GT tumour box grown by k voxels set to background."""
    out, w = np.zeros_like(pred), np.argwhere(gt > 0)
    box = tuple(slice(max(a - k, 0), b + k + 1) for a, b in zip(w.min(0), w.max(0)))
    out[box] = pred[box]
    return out


def write_boxed(src, dst):
    Path(dst).mkdir(parents=True)
    for f in sorted(Path(src).glob("*.npz")):
        z = dict(np.load(f))
        np.savez_compressed(Path(dst) / f.name, **{**z, "pred_post": inside_box(z["pred_post"], z["gt"], BOX)})


def _boot_ci(stat, n, draws=2000):
    v = [stat(ix) for ix in np.random.default_rng(0).integers(0, n, (draws, n))]
    return np.percentile(v, (2.5, 97.5)).tolist()


def _same_cases(*cards):
    ids = sorted(cards[0]["cases"])
    if any(sorted(c["cases"]) != ids for c in cards):
        raise SystemExit("[probe_single] scorecards cover different cases")
    return ids


def _dice(card, ids, r):
    return np.array([card["cases"][i][r]["global_dice"] for i in ids])


def _with_class(card, r):
    return [i for i in sorted(card["cases"]) if any(l["vox"] > SPECK_VOX for l in card["cases"][i][r]["lesions"])]


def dice_change(base, other, r):
    """Global Dice other - base on the cases whose GT has more than a speck of region r."""
    _same_cases(base, other)
    ids = _with_class(base, r)
    d = _dice(other, ids, r) - _dice(base, ids, r)
    return {"n": len(ids), "diff": float(d.mean()), "ci95": _boot_ci(lambda ix: d[ix].mean(), len(d))}


def n2_supported(base, ctx8, ctx32):
    """ED falls when only 8 voxels of context are left, and falls more than with 32."""
    near = dice_change(base, ctx8, "ED")
    extra = dice_change(ctx32, ctx8, "ED")
    return {"fall_at_8": near, "ctx8_minus_ctx32": extra, "supported": near["ci95"][1] < 0 and extra["ci95"][1] < 0}


def adopt(base, new):
    ids = _same_cases(base, new)
    a, b = ([c["cases"][i] for i in ids] for c in (base, new))
    ci = _boot_ci(lambda ix: _ckpt([b[i] for i in ix]) - _ckpt([a[i] for i in ix]), len(ids))
    wt_tc = {r: new["regions"][r]["global_dice_mean"] - base["regions"][r]["global_dice_mean"] for r in ("WT", "TC")}
    ma, mb = mechanism(base), mechanism(new)
    guard = min(wt_tc.values()) >= -0.010 and mb["lesions_found"] - ma["lesions_found"] >= -0.05 * ma["lesions_total"]
    return {"diff": _ckpt(b) - _ckpt(a), "ci95": ci, "global_dice": wt_tc, "mechanism": [ma, mb], "guardrails": guard,
            "adopt": ci[0] > 0 and guard}


def memorised(card):
    return min(card["regions"][r]["global_dice_mean"] for r in ("CC", "ED")) >= 0.90


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("base", "runs", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    check_protocol()
    d, load = Path(a.runs), lambda p: json.loads(Path(p).read_text())
    base, g3 = load(a.base), {k: load(d / "G3" / k / "scorecard.json") for k in ABLATIONS}
    box = {k: load(d / "G3box" / k / "scorecard.json") for k in ("full", "ctx0", "ctx8", "ctx32")}
    g5 = load(d / "G5/scorecard.json")
    res = {"G3": {k: {r: dice_change(base, c, r) for r in CLASSES} for k, c in g3.items()}
           | {k: {r: dice_change(box["full"], box[k], r) for r in CLASSES} for k in ("ctx0", "ctx8", "ctx32")},
           "N2": n2_supported(box["full"], box["ctx8"], box["ctx32"]), "G4": adopt(base, load(d / "G4/scorecard.json")),
           "G5": {"global_dice": {r: v["global_dice_mean"] for r, v in g5["regions"].items()}, "pass": memorised(g5)}}
    print("G3 change in global Dice (cases with the class)")
    for k, v in res["G3"].items():
        print(f"  {k:6}" + "  ".join(f"{r} {x['diff']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]" for r, x in v.items()))
    print("N2 supported:", res["N2"]["supported"])
    print(f"G4 TTA {res['G4']['diff']:+.4f} [{res['G4']['ci95'][0]:+.4f}, {res['G4']['ci95'][1]:+.4f}] adopt: {res['G4']['adopt']}")
    print("G5", {r: round(v, 3) for r, v in res["G5"]["global_dice"].items()}, "pass:", res["G5"]["pass"])
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
