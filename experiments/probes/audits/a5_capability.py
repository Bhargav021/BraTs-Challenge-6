"""What ep095 (D-019 rule) can represent today: strict scores on train and val, voxel confusion, detection by lesion size,
and oracles that repair one kind of error each. Descriptive only, not a probe verdict. Scores from evaluate.instance_scores."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import ndimage
from src.metrics.evaluate import CKPT_METRICS, REGIONS, _union_slices, instance_scores
from src.metrics.paired import _ckpt
from src.probe_linear import relabel
from src.pp_tune import CURRENT, apply_rule

S = Path("experiments/b0/selection_d018/sel")
CL = {1: "ET", 2: "NET", 3: "CC", 4: "ED"}

def score(gt, p, sp):
    b = ndimage.find_objects(((gt > 0) | (p > 0)).astype(np.uint8))
    if b: b = _union_slices(b, gt.shape, 2); gt, p = gt[b], p[b]
    out = {}
    for r, labs in REGIONS.items():
        v = instance_scores(np.isin(gt, labs), np.isin(p, labs), sp)
        out[r] = {k: v[k] for k in CKPT_METRICS}
    return out

def case(f):
    z = np.load(f); gt, sp = z["gt"], tuple(z["spacing"]); p = apply_rule(z["pred_raw"], CURRENT)
    both = (gt > 0) & (p > 0)
    variants = {"model": p, "presence": relabel(p, [k for k in (1, 3, 4) if not (gt == k).any()]),
                "labels": np.where(both, gt, p), "outline": np.where(gt > 0, np.where(p > 0, p, 2), 0).astype(np.uint8)}
    conf = np.bincount((gt.astype(int) * 5 + p).ravel(), minlength=25).reshape(5, 5)
    det = []
    for k in CL:
        lab, n = ndimage.label(gt == k, np.ones((3, 3, 3)))
        size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        hit = np.bincount(lab[p == k], minlength=n + 1)[1:]; tum = np.bincount(lab[p > 0], minlength=n + 1)[1:]
        det += [(k, int(a), float(h / a), float(t / a)) for a, h, t in zip(size, hit, tum)]
    return {n: score(gt, v, sp) for n, v in variants.items()}, conf, det

if __name__ == "__main__":
    res = {}
    with Pool(3) as pool:
        for split, d in (("val", "ep095"), ("train", "train")):
            r = pool.map(case, sorted((S / d / "preds").glob("*.npz")), chunksize=2)
            conf = np.array([x[1] for x in r]); C = conf.sum(0)
            o = {"n": len(r), "ckpt": {v: _ckpt([x[0][v] for x in r]) for v in r[0][0]}}
            o["dice"] = {v: {k: float(np.mean([x[0][v][k]["global_dice"] for x in r if x[0][v][k]["global_dice"] is not None])) for k in REGIONS} for v in r[0][0]}
            pres = {}
            for k, n in CL.items():   # Dice on cases with > 10 voxels: segmentation ability without false-alarm zeros
                q = conf[:, k, :].sum(1) > 10; dc = 2 * conf[q, k, k] / (conf[q, k, :].sum(1) + conf[q, :, k].sum(1))
                pres[n] = {"cases": int(q.sum()), "mean": float(dc.mean()), "median": float(np.median(dc)), "zero": int((dc == 0).sum()), "ge0.5": int((dc >= .5).sum())}
            o["dice_present"] = pres
            o["true_row_pct"] = {n: (100 * C[k] / C[k].sum()).round(1).tolist() for k, n in CL.items()}
            D = [y for x in r for y in x[2]]; o["found_by_size"] = {}
            for n, ks in {"ET": 1, "NET": 2, "CC": 3, "ED": 4}.items():
                o["found_by_size"][n] = {f"{a}-{b}": [sum(h >= .1 for _, _, h, _ in s), sum(t >= .5 for *_, t in s), len(s)] for a, b in ((11, 100), (101, 1000), (1001, 10**9)) for s in [[y for y in D if y[0] == ks and a <= y[1] <= b]]}
            res[split] = o
    Path("experiments/probes/audits/a5.json").write_text(json.dumps(res, indent=1))
    for s, o in res.items():
        print("=====", s, o["n"]); print("ckpt", {k: round(v, 4) for k, v in o["ckpt"].items()})
        for v, d in o["dice"].items(): print("dice", v, {k: round(x, 3) for k, x in d.items()})
        for k in ("dice_present", "true_row_pct", "found_by_size"):
            for n, v in o[k].items(): print(k, n, v)
