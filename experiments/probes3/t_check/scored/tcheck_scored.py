"""T check, scored proxy (PROTOCOL-T-CHECK.md, "Reading": Scored proxy). Stage-2 relabel inside the predicted tumour T.

usage (repo root, PYTHONPATH=$PWD:$PWD/Evals): python tcheck_scored.py extract|fit|write|stats
  extract  per case: self-checks + features of the T voxels -> $SCRATCH/feat/<case>.npz, checks.json
  fit      per arm and fold: multinomial LR fit on the 4 other folds, predict fold k -> $SCRATCH/pred/<arm>/<case>.npy
  write    per arm: evaluate.py input npz in scored/<arm>/F<k>/preds (+ identity arm for fold 0)
  stats    pooled scorecards + paired patient bootstrap -> scored/stats.json
T = raw > 0 (argmax of the float32 OOF softmax, = argmax of the renormalised p; the f16 copy is checked against it).
Features on T: net = log p (renormalised, floored 1e-6), 5; raw = normalize() z, 4 (t1c t1n t2f t2w);
rel = log(max(xc, e) / max(median_T xc, e)), xc = clamp(where(mask, x, lo), lo, hi) as in normalize, e = 1e-3 * hi, t1c t2f t2w.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
RUNS = REPO / "experiments/probes3/runs"
OUT = Path(__file__).resolve().parent
BASE = Path("/home/bhargav/BraTS2025/cache_v2/base")
SCRATCH = Path(os.environ.get("TCHECK_SCRATCH", "/tmp/claude-1000/s/257672095438/scratchpad/tcheck"))
ARMS = {"S-net": list(range(5)), "S-net+raw": list(range(9)), "S-net+raw+rel": list(range(12))}
NCAP, SEED, EPS_P, EPS_REL = 3000, 0, 1e-6, 1e-3
FOLDS = {k: json.loads((REPO / f"configs/cv5/fold{k}.json").read_text())["val_ids"] for k in range(5)}
FOLD_OF = {c: k for k, ids in FOLDS.items() for c in ids}
CASES = sorted(FOLD_OF)


def post_rule(raw):
    """D-019 b0 rule (pp_tune.apply_rule with Bratsv18 constants) on the tumour box + 2: the rule only sees components."""
    from src.pp_tune import CURRENT, apply_rule
    out = np.zeros_like(raw, np.uint8)
    nz = np.argwhere(raw > 0)
    if len(nz):
        box = tuple(slice(max(a - 2, 0), b + 3) for a, b in zip(nz.min(0), nz.max(0)))
        out[box] = apply_rule(raw[box], CURRENT).astype(np.uint8)
    return out


def scatter(ix, vals, shape):
    a = np.zeros(int(np.prod(shape)), np.uint8)
    a[ix] = vals
    return a.reshape(shape)


def extract(cid):
    from src.data.preprocess import load_case, normalize
    k = FOLD_OF[cid]
    z = np.load(RUNS / f"P0F{k}/maps/{cid}.npz")
    ix, shape = z["ix"].astype(np.int64), tuple(int(s) for s in z["shape"])
    p = z["p"].astype(np.float32)
    p /= p.sum(0, keepdims=True)
    raw, gt, post = z["raw"], z["gt"], z["post"]
    c = load_case(BASE / f"{cid}.pt")
    assert c["meta"]["version"] == "v2.0" and c["meta"]["layout"] == "RAS", cid
    img, lab, mask, st = c["image"].numpy(), c["label"].numpy(), c["mask"].numpy(), c["stats"]
    full = scatter(ix, raw, shape)
    pp = post_rule(full)
    q = np.load(RUNS / f"P0F{k}/preds/{cid}.npz")
    T = raw > 0
    chk = {"shape": tuple(img.shape[1:]) == shape,
           "gt_eq_cache": bool(np.array_equal(lab.reshape(-1)[ix], gt) and (lab > 0).sum() == (gt > 0).sum()),
           "post_eq_maps": bool(np.array_equal(pp.reshape(-1)[ix], post) and (pp > 0).sum() == (post > 0).sum()),
           "preds_gt_eq_cache": bool(np.array_equal(q["gt"], lab)),
           "preds_raw_eq_maps": bool(np.array_equal(q["pred_raw"], full)),
           "preds_post_eq_rule": bool(np.array_equal(q["pred_post"], pp)),
           "t_f16_argmax_mismatch": int(((p.argmax(0) > 0) != T).sum()), "n_T": int(T.sum())}
    idx = ix[T]
    x = img.reshape(4, -1)[:, idx].astype(np.float32)
    m = mask.reshape(-1)[idx]
    zz = normalize(x, st, m)
    lo, hi = (np.asarray(st[s], np.float32)[:, None] for s in ("lo", "hi"))
    xc = np.clip(np.where(m, x, lo), lo, hi)
    rel, floor = [], 0
    for ci in (0, 2, 3):  # t1c, t2f, t2w
        e = EPS_REL * float(hi[ci, 0])
        floor += int((xc[ci] < e).sum())
        rel.append(np.log(np.maximum(xc[ci], e) / max(float(np.median(xc[ci])), e)))
    chk["rel_floor_voxels"] = floor
    F = np.concatenate([np.log(np.maximum(p[:, T], EPS_P)), zz, np.stack(rel)]).T.astype(np.float32)
    assert np.isfinite(F).all(), cid
    np.savez(SCRATCH / f"feat/{cid}.npz", F=F, y=gt[T], idx=idx.astype(np.int32), shape=np.array(shape))
    return cid, chk


def sample_rows():
    """Up to NCAP voxels per patient and GT tissue inside T, one rng(SEED) over sorted cases and tissues 1..4."""
    rng, rows = np.random.default_rng(SEED), {}
    for cid in CASES:
        y = np.load(SCRATCH / f"feat/{cid}.npz")["y"]
        r = []
        for t in (1, 2, 3, 4):
            w = np.flatnonzero(y == t)
            r.append(rng.choice(w, NCAP, replace=False) if len(w) > NCAP else w)
        rows[cid] = np.sort(np.concatenate(r))
    return rows


def fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows = sample_rows()
    S = {}
    for cid in CASES:
        f = np.load(SCRATCH / f"feat/{cid}.npz")
        S[cid] = (f["F"][rows[cid]], f["y"][rows[cid]])
    info = {}
    for arm, cols in ARMS.items():
        (SCRATCH / f"pred/{arm}").mkdir(parents=True, exist_ok=True)
        for k in range(5):
            tr = [c for c in CASES if FOLD_OF[c] != k and len(S[c][1])]
            X = np.concatenate([S[c][0][:, cols] for c in tr])
            y = np.concatenate([S[c][1] for c in tr])
            w = np.concatenate([np.full(len(S[c][1]), 1.0 / len(S[c][1])) for c in tr])
            w *= len(w) / w.sum()   # patient-equal, mean weight 1
            sc = StandardScaler().fit(X, sample_weight=w)
            lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X), y, sample_weight=w)
            assert list(lr.classes_) == [1, 2, 3, 4], lr.classes_
            info[f"{arm}/F{k}"] = {"n_train_cases": len(tr), "n_rows": int(len(y)), "n_iter": int(lr.n_iter_.max()),
                                   "class_weighted_share": [float(w[y == t].sum() / w.sum()) for t in (1, 2, 3, 4)]}
            for cid in FOLDS[k]:
                F = np.load(SCRATCH / f"feat/{cid}.npz")["F"]
                np.save(SCRATCH / f"pred/{arm}/{cid}.npy",
                        lr.predict(sc.transform(F[:, cols])).astype(np.uint8) if len(F) else np.zeros(0, np.uint8))
            print(arm, k, info[f"{arm}/F{k}"], flush=True)
    (OUT / "fit_info.json").write_text(json.dumps(info, indent=1))


def write_case(args):
    arm, cid = args
    k = FOLD_OF[cid]
    q = dict(np.load(RUNS / f"P0F{k}/preds/{cid}.npz"))
    f = np.load(SCRATCH / f"feat/{cid}.npz")
    shape = tuple(int(s) for s in f["shape"])
    lab = q["pred_raw"].reshape(-1)[f["idx"]] if arm == "identity" else np.load(SCRATCH / f"pred/{arm}/{cid}.npy")
    q["pred_raw"] = scatter(f["idx"].astype(np.int64), lab, shape)
    q["pred_post"] = post_rule(q["pred_raw"])
    d = OUT / f"{arm}/F{k}/preds"
    tmp = d / f".{cid}.tmp.npz"
    np.savez_compressed(tmp, **q)
    os.replace(tmp, d / f"{cid}.npz")
    return arm, cid


def write():
    jobs = [("identity", c) for c in FOLDS[0]] + [(a, c) for a in ARMS for c in CASES]
    for a in ["identity", *ARMS]:
        for k in ([0] if a == "identity" else range(5)):
            d = OUT / f"{a}/F{k}/preds"
            d.mkdir(parents=True, exist_ok=True)
            m = json.loads((RUNS / f"P0F{k}/preds/meta.json").read_text())
            if a != "identity":   # identity keeps P0's meta byte for byte
                m["t_check"] = {"arm": a, "features": ARMS[a], "relabel": "inside T = raw > 0, 4-class multinomial LR, cv5 cross-fit",
                                "script": "experiments/probes3/t_check/scored/tcheck_scored.py"}
            (d / "meta.json").write_text(json.dumps(m, indent=1, default=float))
    with Pool(2) as pool:
        for i, _ in enumerate(pool.imap_unordered(write_case, jobs, chunksize=4), 1):
            if i % 100 == 0:
                print(f"[write] {i}/{len(jobs)}", flush=True)


def stats(n_boot=2000):
    from src.metrics.evaluate import checkpoint_score
    from src.probe3_stats import describe, means, rare
    arms = {"P0": RUNS / "P0F{k}", **{a: OUT / (a + "/F{k}") for a in ARMS}}
    pooled = {}
    for a, pat in arms.items():
        cases = {}
        for k in range(5):
            card = json.loads((Path(str(pat).format(k=k)) / "scorecard.json").read_text())
            assert card["meta"]["rules"] == "strict" and sorted(card["cases"]) == sorted(FOLDS[k]), (a, k)
            cases |= card["cases"]
        assert sorted(cases) == CASES and len(CASES) == 259
        pooled[a] = cases
    res = {"arms": {}, "contrasts": {}}
    for a, cs in pooled.items():
        d = describe(cs)
        res["arms"][a] = {"rare_score": d["rare_score"], "checkpoint_score": d["checkpoint_score"],
                          "cc_false_alarm_cases": d["cc_false_alarm_cases"], "regions": d["regions"]}
    boot = np.random.default_rng(0).integers(0, len(CASES), (n_boot, len(CASES)))
    for A, B in (("S-net+raw+rel", "S-net"), ("S-net+raw", "S-net"), ("S-net+raw+rel", "S-net+raw"), ("S-net", "P0")):
        a, b = [pooled[A][c] for c in CASES], [pooled[B][c] for c in CASES]
        out = {}
        for name, fn in (("rare_score", rare), ("checkpoint_score", lambda cs: checkpoint_score(means(cs)))):
            pt = fn(a) - fn(b)
            bs = [fn([a[j] for j in ix]) - fn([b[j] for j in ix]) for ix in boot]
            out[name] = {"diff": pt, "ci95": np.percentile(bs, [2.5, 97.5]).tolist()}
        res["contrasts"][f"{A} - {B}"] = out
        print(A, "-", B, {n: f"{v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for n, v in out.items()}, flush=True)
    (OUT / "stats.json").write_text(json.dumps(res, indent=1))
    for a, v in res["arms"].items():
        r = v["regions"]
        print(f"{a:14} rare {v['rare_score']:.4f} ckpt {v['checkpoint_score']:.4f} CC-FA {v['cc_false_alarm_cases']} | " +
              " ".join(f"{g} D{r[g]['global_dice']:.3f}/N{r[g]['global_nsd']:.3f}" for g in r))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "extract":
        (SCRATCH / "feat").mkdir(parents=True, exist_ok=True)
        with Pool(2) as pool:
            chk = dict(pool.imap_unordered(extract, CASES, chunksize=2))
        bad = {c: v for c, v in chk.items() if not all(v[q] for q in ("shape", "gt_eq_cache", "post_eq_maps",
                                                                    "preds_gt_eq_cache", "preds_raw_eq_maps", "preds_post_eq_rule"))}
        summary = {"n": len(chk), "n_failed": len(bad), "failed": bad,
                   "t_f16_argmax_mismatch_voxels": sum(v["t_f16_argmax_mismatch"] for v in chk.values()),
                   "rel_floor_voxels": sum(v["rel_floor_voxels"] for v in chk.values()),
                   "n_T_voxels": sum(v["n_T"] for v in chk.values())}
        (OUT / "checks.json").write_text(json.dumps({"summary": summary, "cases": dict(sorted(chk.items()))}, indent=1))
        print(json.dumps(summary, indent=1))
        sys.exit(1 if bad else 0)
    {"fit": fit, "write": write, "stats": stats}[stage]()
