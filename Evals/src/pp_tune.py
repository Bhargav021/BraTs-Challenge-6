"""Tune the b0 label post-processing on TRAIN predictions; check it on VAL (D-019).

Rule = WT filter (whole-tumour components under `wt` voxels deleted) then `Bratsv18.postprocess_labels`
(per-class small components take their touching tumour label; per-class volume threshold relabels a whole class).
The same functions run in `postprocess`; a tuned rule takes effect in infer.py and the trainer only once its values
are copied into `PP_WT_MIN` / `PP_COMP_MIN` / `PP_VOL_MIN` in Bratsv18.py. CURRENT = those constants.
Objective = the strict checkpoint score (D-018): `evaluate.instance_scores` per region, `evaluate.checkpoint_score`.

Search: coordinate descent from the current rule, one parameter at a time over its grid, until a full pass changes
nothing. A candidate replaces the current value only if it beats it by more than `--min-gain` (noise floor).
Honesty checks written to the JSON: the curve of every parameter around the final rule on train AND val, and a
5-fold cross-validation on val (tune on 4 folds with the same search, score the held-out fold).

usage: python -m src.pp_tune --train <preds> --val <preds> --out <json> [--write-val <dir>]
       (PYTHONPATH=<repo>:<repo>/Evals). --write-val copies each val npz with the tuned map as `pred_tuned`, for
       evaluate.py --pred-key pred_tuned and paired.py against pred_post.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker: torch/numpy x workers oversubscribed the laptop (load 59/8)
import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "codebase"))
import Bratsv18 as B  # noqa: E402
from src.metrics.evaluate import CKPT_METRICS, REGIONS, checkpoint_score, instance_scores  # noqa: E402

GRID = {"wt": (0, 10, 25, 50, 100, 200, 400, 800),               # extended after run 1 hit the 200 edge
        "comp": (0, 11, 25, 50, 100, 200, 400, 800, 1600, 3200),  # extended after run 1 hit the 400 edge (ED)
        "vol": (0, 50, 100, 200, 400, 800, 1600, 3200)}
CLASSES = {"comp": (2, 1, 3, 4), "vol": (1, 3, 4)}
CURRENT = {"wt": B.PP_WT_MIN, "comp": dict(B.PP_COMP_MIN), "vol": dict(B.PP_VOL_MIN)}
_CASES = {}
_CACHE = {}  # (case, region, mask hash) -> metrics; lives as long as the worker, so later sweeps reuse it


def _load(f):
    """Crop to the tumour bounding box (+2 voxels): no metric or rule depends on the empty space around it."""
    z = np.load(f)
    gt, raw = z["gt"].astype(np.uint8), z["pred_raw"].astype(np.uint8)
    nz = np.argwhere((gt > 0) | (raw > 0))
    if len(nz):
        lo, hi = np.maximum(nz.min(0) - 2, 0), np.minimum(nz.max(0) + 3, gt.shape)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        gt, raw = gt[box], raw[box]
    return f.stem, (gt, raw, tuple(float(s) for s in z["spacing"]))


def _init(files):
    _CASES.update(dict(map(_load, files)))


def apply_rule(raw, rule):
    p = raw.astype(np.int64)
    if rule["wt"] > 0 and (p > 0).any():
        keep = B.remove_small(p > 0, rule["wt"], conn=3)
        p[(p > 0) & ~keep] = 0
    return B.postprocess_labels(p, rule["comp"], rule["vol"])


def _case_scores(args):
    """Region metrics of one case under each rule; identical region masks are scored once."""
    cid, rules = args
    gt, raw, sp = _CASES[cid]
    cache, out = _CACHE, []
    for rule in rules:
        p, res = apply_rule(raw, rule), {}
        for r, labs in REGIONS.items():
            pm = np.isin(p, labs)
            key = (cid, r, hashlib.blake2b(np.packbits(pm).tobytes(), digest_size=16).digest())
            if key not in cache:
                s = instance_scores(np.isin(gt, labs), pm, sp)
                cache[key] = {k: s[k] for k in CKPT_METRICS}
            res[r] = cache[key]
        out.append(res)
    return out


def score_rules(pool, cids, rules):
    """Checkpoint score of each rule over the cases `cids` (case means skip not-scored cases, as evaluate.py)."""
    per = pool.map(_case_scores, [(c, rules) for c in cids])
    scores = []
    for i in range(len(rules)):
        means = {}
        for r in REGIONS:
            means[r] = {}
            for k in CKPT_METRICS:
                v = [c[i][r][k] for c in per if c[i][r][k] is not None]
                means[r][k] = float(np.mean(v)) if v else None
        scores.append(checkpoint_score(means))
    return scores


def _with(rule, kind, cls, v):
    r = copy.deepcopy(rule)
    if kind == "wt":
        r["wt"] = v
    else:
        r[kind][cls] = v
    return r


def _params():
    return [("wt", None)] + [(k, c) for k in ("comp", "vol") for c in CLASSES[k]]


def tune(pool, cids, start, min_gain, log=None):
    rule, best = copy.deepcopy(start), score_rules(pool, cids, [start])[0]
    changed = True
    for sweep in range(5):
        changed = False
        for kind, cls in _params():
            cands = [_with(rule, kind, cls, v) for v in GRID[kind]]
            sc = score_rules(pool, cids, cands)
            i = int(np.argmax(sc))
            if sc[i] > best + min_gain:
                rule, best, changed = cands[i], sc[i], True
            if log is not None:
                log.append({"sweep": sweep, "param": f"{kind}{'' if cls is None else cls}", "grid": GRID[kind],
                            "scores": sc, "chosen": rule["wt"] if kind == "wt" else rule[kind][cls], "best": best})
        if not changed:
            break
    if log is not None:
        log.append({"converged": not changed})  # False: still improving after 5 sweeps, not a local optimum
    return rule, best


def curves(pool, cids, rule):
    """Score of each grid value of each parameter, the others held at `rule` (plateau check)."""
    return {f"{k}{'' if c is None else c}": dict(zip(map(str, GRID[k]), score_rules(pool, cids, [_with(rule, k, c, v)
                                                                                              for v in GRID[k]])))
            for k, c in _params()}


def _jsonable(rule):
    return {"wt": rule["wt"], "comp": {str(k): v for k, v in rule["comp"].items()},
            "vol": {str(k): v for k, v in rule["vol"].items()}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-gain", type=float, default=0.001)
    ap.add_argument("--write-val")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    B.apply_recipe("b0")
    ls = lambda d: sorted(p for p in Path(d).glob("*.npz") if not p.name.startswith("."))  # noqa: E731
    tr, va = ls(a.train), ls(a.val)
    with Pool(a.workers, initializer=_init, initargs=(tr + va,)) as pool:
        tid, vid = [f.stem for f in tr], [f.stem for f in va]
        if set(tid) & set(vid):
            raise SystemExit(f"[pp_tune] case ids in both train and val: {sorted(set(tid) & set(vid))[:5]}")
        log = []
        rule, tr_best = tune(pool, tid, CURRENT, a.min_gain, log)
        cur_tr, cur_va, new_va = (score_rules(pool, tid, [CURRENT])[0], *score_rules(pool, vid, [CURRENT, rule]))
        print(f"[pp_tune] train: current {cur_tr:.4f} -> tuned {tr_best:.4f}; val: current {cur_va:.4f} -> "
              f"tuned {new_va:.4f}; rule {_jsonable(rule)}", flush=True)
        rng = np.random.default_rng(0)
        folds = np.array_split(rng.permutation(vid), 5)
        cv = []
        for k, held in enumerate(folds):
            fit = [c for c in vid if c not in set(held)]
            r_k, _ = tune(pool, fit, CURRENT, a.min_gain)
            s_cur, s_new = score_rules(pool, list(held), [CURRENT, r_k])
            cv.append({"fold": k, "n": len(held), "rule": _jsonable(r_k), "current": s_cur, "tuned": s_new})
            print(f"[pp_tune] val CV fold {k}: current {s_cur:.4f} -> tuned {s_new:.4f}  {_jsonable(r_k)}", flush=True)
        res = {"objective": "strict checkpoint score D-018 (mean over regions of mean(f1_ckpt, global Dice, global NSD))",
               "grid": GRID, "min_gain": a.min_gain, "current_rule": _jsonable(CURRENT), "tuned_rule": _jsonable(rule),
               "train": {"n": len(tid), "current": cur_tr, "tuned": tr_best},
               "val": {"n": len(vid), "current": cur_va, "tuned": new_va},
               "val_cv": cv, "search_log": log,
               "curves_train": curves(pool, tid, rule), "curves_val": curves(pool, vid, rule)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    if a.write_val:
        Path(a.write_val).mkdir(parents=True, exist_ok=True)
        for f in va:
            z = dict(np.load(f))
            z["pred_tuned"] = apply_rule(z["pred_raw"], rule).astype(z["pred_raw"].dtype)
            np.savez_compressed(Path(a.write_val) / f.name, **z)
        meta = Path(a.val) / "meta.json"
        if meta.exists():
            (Path(a.write_val) / "meta.json").write_text(meta.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
