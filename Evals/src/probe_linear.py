"""Linear probes G1 and G2 and the N1 presence gate of PROBE-PROTOCOL.md section 5 (frozen).

    python -m src.probe_linear g1   --features F --preds V --out O.json
    python -m src.probe_linear g2   --features F --out O.json
    python -m src.probe_linear gate --preds V --out O.json
    (PYTHONPATH=<repo>:<repo>/Evals)

g1:   is class presence in the pooled bottleneck features? AUC against the predicted volume, then the N1 gate driven by
      that score. gate: the N1 gate driven by a P-run's own `presence`. g2: CC-vs-NET and ED-vs-NET voxel AUC per stage.
F = <F>/{train,val}/<case>.npz feature files, V = val prediction npz (gt, pred_post, spacing[, presence]).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker, see pp_tune.py
import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "codebase"))
from Bratsv18 import PP_FALLBACK  # noqa: E402
from src.metrics.evaluate import CKPT_METRICS, REGIONS, SPECK_VOX, _union_slices, instance_scores  # noqa: E402
from src.metrics.paired import _ckpt  # noqa: E402

GATED = {1: "ET", 3: "CC", 4: "ED"}  # label -> region name, in the order of `present` and `presence`
N_BOOT = 2000
WORKERS = 3  # laptop limit
FEATS = ("raw", "dec0", "dec1", "dec2", "dec3", "dec4")
PAIRS = {"CC_vs_NET": 3, "ED_vs_NET": 4}  # positive label; the negative is NET (2)
N_BOOT_G2 = 500
TRAIN_CAP = 8000  # G2 train voxels per pair: seeded random subset, the same for every feature set (laptop speed)
PROTOCOL = "BraTS/docs/PROBE-PROTOCOL.md section 5"


def auc(y, s):
    """ROC AUC (ties count half); NaN when only one label is there."""
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def ci95(boot):
    """Percentile interval of the finite resamples, or None."""
    boot = np.asarray(boot, float)
    boot = boot[np.isfinite(boot)]
    return [float(v) for v in np.percentile(boot, (2.5, 97.5))] if len(boot) else None


def fit_linear(x, y, w=None):
    """Standardise + LogisticRegression with C = 1 (sklearn 1.10 spells it alpha = 1/C)."""
    m = make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, max_iter=5000))
    return m.fit(x, y, logisticregression__sample_weight=w)


def g1_auc(tr, va):
    """(result, val decision scores (n, 3)): presence AUC of the pooled features against log1p(predicted volume).
    Cases with 1..10 GT voxels of a class are left out of that class's fit and AUC."""
    cls, cols = {}, []
    for k, name in GATED.items():
        (ytr, utr), (yva, uva) = (((g := d["gt_vox"][:, k]) > SPECK_VOX, (g == 0) | (g > SPECK_VOX)) for d in (tr, va))
        s = fit_linear(tr["pooled"][utr], ytr[utr]).decision_function(va["pooled"])
        v = np.log1p(va["pred_vox"][:, k])
        cols.append((yva, uva, s, v))
        cls[name] = {"auc": auc(yva[uva], s[uva]), "auc_volume": auc(yva[uva], v[uva]), "n_train": int(utr.sum()),
                     "n_train_present": int(ytr.sum()), "n_val": int(uva.sum()), "n_val_present": int(yva.sum())}

    def diff(idx):  # NaN (resample skipped) when a class has one label only
        return np.mean([auc(y[i], s[i]) - auc(y[i], v[i]) for y, u, s, v in cols for i in [idx[u[idx]]]])

    n = len(va["pooled"])
    boot = np.array([diff(i) for i in np.random.default_rng(0).integers(0, n, (N_BOOT, n))])
    ci = ci95(boot)
    return {"classes": cls, "mean_auc": float(np.mean([c["auc"] for c in cls.values()])),
            "mean_auc_volume": float(np.mean([c["auc_volume"] for c in cls.values()])), "diff": float(diff(np.arange(n))),
            "ci95": ci, "n_boot_used": int(np.isfinite(boot).sum()), "pass": bool(ci and ci[0] > 0)
            }, np.stack([c[2] for c in cols], 1)


# ── N1 gate ──────────────────────────────────────────────────────────────────────────────────────────────────────

def threshold(m, d):
    """Emit iff P > m/(m+d): emitting adds P*d to the score sum and 1 to the count, not emitting adds 0 and P."""
    return m / (m + d)


def fit_gate(score, present, emitted, s):
    """Cross-fitted N1 rule. All inputs are (n cases, 3 classes) in sorted-id order: presence score, GT > 10 voxels,
    class predicted, strict class score (NaN = not scored). Returns keep (n, 3) and one record per fold; P, m and d of
    a fold come from the other 4 folds only. A class that cannot be fitted in a fold stays ungated there."""
    n, keep, folds = len(score), np.ones(score.shape, bool), []
    for held in np.array_split(np.random.default_rng(0).permutation(n), 5):
        fit, rec = np.setdiff1d(np.arange(n), held), {}
        for j, name in enumerate(GATED.values()):
            y, sc = present[fit, j], s[fit, j]
            m = sc[np.isfinite(sc)]
            d = sc[y & emitted[fit, j] & np.isfinite(sc)]
            if y.all() or not y.any():
                rec[name] = {"ungated": "one label only"}
            elif not len(d) or m.mean() + d.mean() == 0:
                rec[name] = {"ungated": "no scored detection"}
            else:
                platt = LogisticRegression(alpha=1e-6, max_iter=5000).fit(score[fit, j:j + 1], y)
                p, t = platt.predict_proba(score[held, j:j + 1])[:, 1], threshold(m.mean(), d.mean())
                keep[held, j] = p > t
                rec[name] = {"m": float(m.mean()), "d": float(d.mean()), "threshold": float(t), "p": p.tolist(),
                             "platt": [float(platt.coef_[0, 0]), float(platt.intercept_[0])]}
        folds.append({"held_out": held.tolist(), "classes": rec})
    return keep, folds


def relabel(labels, drop):
    """Every voxel of the classes in `drop` takes the post-processing fallback label (ET, CC -> NET, ED -> 0)."""
    lut = np.arange(5, dtype=np.uint8)
    for k in drop:
        lut[k] = PP_FALLBACK[k]
    return lut[labels]


def _score(job):
    """CKPT_METRICS of the 6 regions for (prediction file, classes to drop), cropped to the tumour box + 2 voxels."""
    f, drop = job
    z = np.load(f)
    gt, pred = z["gt"], z["pred_post"]
    box = ndimage.find_objects(((gt > 0) | (pred > 0)).astype(np.uint8))
    if box:
        box = _union_slices(box, gt.shape, 2)
        gt, pred = gt[box], pred[box]
    pred, out = relabel(pred, drop), {}
    for r, labs in REGIONS.items():
        v = instance_scores(np.isin(gt, labs), np.isin(pred, labs), tuple(z["spacing"]))
        out[r] = {k: v[k] for k in CKPT_METRICS}
    return out


def _files(d):
    return sorted(p for p in Path(d).glob("*.npz") if not p.name.startswith("."))


def run_gate(preds, scores):
    """Score pred_post with and without the N1 gate. scores = {case id: (3,) real-valued presence score}."""
    files = _files(preds)
    if not files or {f.stem for f in files} != set(scores):
        raise SystemExit(f"[probe_linear] cases of {preds} and of the presence scores differ or are empty")
    vox = np.array([[np.bincount(z[k].ravel(), minlength=5)[list(GATED)] for k in ("gt", "pred_post")]
                    for z in map(np.load, files)])
    gt, pred = vox[:, 0], vox[:, 1]
    with Pool(WORKERS) as pool:
        base = pool.map(_score, [(f, []) for f in files], chunksize=1)
        s = np.array([[np.nan if None in c[r].values() else np.mean(list(c[r].values())) for r in GATED.values()]
                      for c in base])
        keep, folds = fit_gate(np.array([scores[f.stem] for f in files], float), gt > SPECK_VOX, pred > 0, s)
        drop = [[k for j, k in enumerate(GATED) if not keep[i, j] and pred[i, j]] for i in range(len(files))]
        todo = [i for i, d in enumerate(drop) if d]
        gated = list(base)
        for i, c in zip(todo, pool.map(_score, [(files[i], drop[i]) for i in todo], chunksize=1)):
            gated[i] = c
    a, b, n = _ckpt(base), _ckpt(gated), len(files)
    boot = []
    for idx in np.random.default_rng(0).integers(0, n, (N_BOOT, n)):
        cs = _ckpt([base[i] for i in idx]), _ckpt([gated[i] for i in idx])
        if None not in cs:
            boot.append(cs[1] - cs[0])
    ci = ci95(boot)

    def counts(emit):  # speck-only GT cases (1..10 voxels) are in neither count
        return [{"fp": int((emit[:, j] & (gt[:, j] == 0)).sum()),
                 "fn": int((~emit[:, j] & (gt[:, j] > SPECK_VOX)).sum())} for j in range(3)]

    pres = {c: {"before": x, "after": y} for c, x, y in zip(GATED.values(), counts(pred > 0), counts((pred > 0) & keep))}
    return {"n": n, "score_ungated": a, "score_gated": b, "diff": b - a, "ci95": ci, "n_boot_used": len(boot),
            "pass": bool(ci and ci[0] > 0), "presence": pres, "cases": [f.stem for f in files],
            "dropped": {files[i].stem: [GATED[k] for k in drop[i]] for i in todo}, "folds": folds}


# ── G2 ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def case_weights(lab, case):
    """Voxel weights: every case counts the same within its class; each class keeps its voxel count as total."""
    w = np.empty(len(lab))
    for c in np.unique(lab):
        i = np.flatnonzero(lab == c)
        _, inv, n = np.unique(case[i], return_inverse=True, return_counts=True)
        w[i] = len(i) / (len(n) * n[inv])
    return w


def verdict(a):
    return "separable" if a >= 0.85 else "not separable" if a < 0.75 else "undecided"


def _load(features, split, keys):
    """{key: list of per-case arrays} in sorted-id order, plus the ids."""
    files = _files(Path(features) / split)
    if not files:
        raise SystemExit(f"[probe_linear] no feature files in {features}/{split}")
    zs = list(map(np.load, files))
    return [f.stem for f in files], {k: [z[k] for z in zs] for k in keys}


def g2(features):
    """Voxel AUC per feature set and tissue pair, train -> val, with a case bootstrap; verdict on the best stage.
    The best stage is picked on the same val cases, so its AUC is slightly optimistic."""
    out = {p: {"features": {}} for p in PAIRS}
    for feat in FEATS:
        sets = []
        for split in ("train", "val"):
            _, d = _load(features, split, ("vox_label", f"vox_{feat}"))
            sets.append((np.concatenate(d[f"vox_{feat}"]).astype(np.float32), np.concatenate(d["vox_label"]),
                         np.repeat(np.arange(len(d["vox_label"])), [len(v) for v in d["vox_label"]])))
        (xt, lt, ct), (xv, lv, cv) = sets
        for pair, pos in PAIRS.items():
            tr, va = np.flatnonzero(np.isin(lt, (2, pos))), np.flatnonzero(np.isin(lv, (2, pos)))
            if len(tr) > TRAIN_CAP:
                tr = np.sort(np.random.default_rng(0).choice(tr, TRAIN_CAP, replace=False))
            m = fit_linear(xt[tr], lt[tr] == pos, case_weights(lt[tr], ct[tr]))
            y, s = lv[va] == pos, m.decision_function(xv[va])
            n = cv.max() + 1  # resample all val cases, also those without either tissue
            rows = [np.flatnonzero(cv[va] == c) for c in range(n)]
            boot = [auc(y[i], s[i]) for r in np.random.default_rng(0).integers(0, n, (N_BOOT_G2, n))
                    for i in [np.concatenate([rows[c] for c in r])]]
            out[pair]["features"][feat] = {"auc": auc(y, s), "ci95": ci95(boot),
                                           "n_boot_used": int(np.isfinite(boot).sum())}
            out[pair].update(n_train_vox=len(tr), n_val_vox=len(va), n_train_cases=len(np.unique(ct[tr])),
                             n_val_cases=len(np.unique(cv[va])), n_train_pos=int((lt[tr] == pos).sum()),
                             n_val_pos=int(y.sum()))
    for v in out.values():
        v["best_stage"] = max(FEATS[1:], key=lambda f: v["features"][f]["auc"])
        v["verdict"] = verdict(v["features"][v["best_stage"]]["auc"])
    return out


# ── CLI ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def _ci(c):
    return "n/a" if c is None else f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def _print_gate(g):
    print(f"N1 gate  n {g['n']}  score {g['score_ungated']:.4f} -> {g['score_gated']:.4f}  diff {g['diff']:+.4f} "
          f"{_ci(g['ci95'])}  pass {g['pass']}")
    for c, v in g["presence"].items():
        b, a = v["before"], v["after"]
        print(f"  {c}  presence FP {b['fp']} -> {a['fp']}  FN {b['fn']} -> {a['fn']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("g1", "g2", "gate"))
    ap.add_argument("--features")
    ap.add_argument("--preds")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if (a.cmd != "gate" and not a.features) or (a.cmd != "g2" and not a.preds):
        ap.error("g1 needs --features and --preds, g2 --features, gate --preds")
    res = {"protocol": f"{PROTOCOL}, {'G2' if a.cmd == 'g2' else 'G1'}", "cmd": a.cmd}
    if a.cmd == "g1":
        keys = ("pooled", "gt_vox", "pred_vox")
        (tid, tr), (vid, va) = (_load(a.features, s, keys) for s in ("train", "val"))
        if set(tid) & set(vid):
            raise SystemExit("[probe_linear] case ids in both train and val")
        g, score = g1_auc(*({k: np.stack(v) for k, v in d.items()} for d in (tr, va)))
        res.update(n_train=len(tid), n_val=len(vid), g1=g, gate=run_gate(a.preds, dict(zip(vid, score))))
        for c, v in g["classes"].items():
            print(f"{c}  AUC features {v['auc']:.3f}  volume {v['auc_volume']:.3f}  n_val {v['n_val']} "
                  f"({v['n_val_present']} present)")
        print(f"mean AUC {g['mean_auc']:.3f} vs {g['mean_auc_volume']:.3f}  diff {g['diff']:+.3f} {_ci(g['ci95'])}  "
              f"pass {g['pass']}")
        _print_gate(res["gate"])
    elif a.cmd == "gate":
        p = {f.stem: np.clip(np.load(f)["presence"].astype(float), 1e-6, 1 - 1e-6) for f in _files(a.preds)}
        res["gate"] = run_gate(a.preds, {c: np.log(v / (1 - v)) for c, v in p.items()})
        _print_gate(res["gate"])
    else:
        res["pairs"] = g2(a.features)
        for pair, v in res["pairs"].items():
            print(f"{pair}  best {v['best_stage']}: {v['verdict']}  " + "  ".join(
                f"{f} {x['auc']:.3f} {_ci(x['ci95'])}" for f, x in v["features"].items()))
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
