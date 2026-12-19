"""CLAHE/aug proxy (ADR-001): class_auc on synthetic cache files, aug_invariance on a synthetic raw case."""
import csv
import json

import numpy as np
import pytest
import torch

import src.data.preprocess as pp
import src.data.proxy as px
from test_preprocess import CFG, CID, MODS, make_case

SH = (30, 30, 30)


def _label(ed=(6, 6, 6)):
    lab = np.zeros(SH, np.uint8)
    lab[2:8, 2:8, 2:8] = 1  # ET, NET, CC: 6^3 = 216 voxels each
    lab[2:8, 12:18, 2:8] = 2
    lab[2:8, 22:28, 2:8] = 3
    lab[14:14 + ed[0], 12:12 + ed[1], 14:14 + ed[2]] = 4
    return lab


def _signal(rng, lab, sep):
    """(4,*SH) noise in [0,1). sep: +5 on each task's positive class (t1c: ET, t2f: ED, t2w: CC), so any task
    that reads the wrong modality or class pair lands near 0.5."""
    x = rng.random((4, *SH))
    if sep:
        for mod, c in (("t1c", 1), ("t2f", 4), ("t2w", 3)):
            x[MODS.index(mod)] += 5 * (lab == c)
    return x


def _write(root, cid, x, lab, clahe=None):
    """Base file (and sidecar, channels [t2f, t1c]) in the cache v2 layout, whole box inside the mask."""
    mask, bbox = np.ones(SH, bool), tuple((0, s) for s in SH)
    meta = dict(version="v2.0", layout="RAS", bbox=bbox, modalities=MODS, norm_stats=pp.norm_stats(x, mask),
                cfg_hash=pp.cfg_hash(CFG))
    for sub in ("base", "clahe"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    torch.save(dict(image=torch.from_numpy(x.astype(np.float16)), label=torch.from_numpy(lab),
                    mask=torch.from_numpy(mask), meta=meta), root / "base" / f"{cid}.pt")
    if clahe is not None:
        torch.save(dict(clahe=torch.from_numpy(clahe.astype(np.float16)), mods=["t2f", "t1c"], bbox=bbox,
                        version="v2.0", layout="RAS", stats=pp.norm_stats(clahe, mask),
                        params={}, cfg_hash=pp.clahe_cfg_hash({**CFG, "clahe": {}})), root / "clahe" / f"{cid}.pt")


def _cases(root, n, sep, seed=0, **kw):
    rng = np.random.default_rng(seed)
    for k in range(n):
        lab = _label(**kw)
        _write(root, f"c{k}", _signal(rng, lab, sep), lab)
    return [f"c{k}" for k in range(n)]


@pytest.mark.parametrize("task", ["ED_vs_ring", "ET_vs_NETCC", "CC_vs_NET"])
def test_separable_is_one(tmp_path, task):
    r = px.class_auc(_cases(tmp_path, 2, True), "z", tmp_path, task)
    assert r["n"] == 2 and r["median"] == pytest.approx(1.0) and r["pooled"] == pytest.approx(1.0)


@pytest.mark.parametrize("task", ["ED_vs_ring", "ET_vs_NETCC", "CC_vs_NET"])
def test_shuffled_is_half(tmp_path, task):
    r = px.class_auc(_cases(tmp_path, 8, False), "z", tmp_path, task)
    assert abs(r["median"] - 0.5) < 0.07 and abs(r["pooled"] - 0.5) < 0.07


def test_each_class_needs_50_voxels(tmp_path):
    rng = np.random.default_rng(0)
    for cid, ed in (("a", (5, 10, 1)), ("b", (7, 7, 1)), ("c", (6, 6, 6))):  # 50, 49, 216 ED voxels
        lab = _label(ed)
        _write(tmp_path, cid, _signal(rng, lab, True), lab)
    r = px.class_auc(["a", "b", "c"], "z", tmp_path, "ED_vs_ring")
    assert r["n"] == 2 and r["skipped"] == ["b"] and set(r["per_case"]) == {"a", "c"}


def test_clahe_variant_reads_the_sidecar_channel(tmp_path):
    rng = np.random.default_rng(1)
    for k in range(4):
        lab = _label()
        cl = rng.random((2, *SH))
        cl[0] += 5 * (lab == 4)  # sidecar t2f separates ED; base t2f and sidecar t1c are noise
        _write(tmp_path, f"c{k}", _signal(rng, lab, False), lab, cl)
    ids = [f"c{k}" for k in range(4)]
    assert px.class_auc(ids, "clahe", tmp_path, "ED_vs_ring")["median"] == pytest.approx(1.0)
    assert abs(px.class_auc(ids, "z", tmp_path, "ED_vs_ring")["median"] - 0.5) < 0.1
    assert abs(px.class_auc(ids, "clahe", tmp_path, "ET_vs_NETCC")["median"] - 0.5) < 0.1
    with pytest.raises(ValueError):  # t2w has no sidecar channel
        px.class_auc(ids, "clahe", tmp_path, "CC_vs_NET")


def test_pool_matches_single_process(tmp_path):
    ids = _cases(tmp_path, 3, False)
    a = px.class_auc(ids, "z", tmp_path, "ED_vs_ring", max_vox=100)  # 100 < the class sizes: sampling is exercised
    b = px.class_auc(ids, "z", tmp_path, "ED_vs_ring", max_vox=100, workers=2)
    assert a["pooled"] == b["pooled"] and a["per_case"] == b["per_case"]


def test_gate_rule():
    rows = [dict(task=t, variant=v, median=m, pooled=p) for t, v, m, p in (
        ("ED_vs_ring", "z", .80, .80), ("ED_vs_ring", "clahe", .83, .80),  # median +0.03: pass
        ("ET_vs_NETCC", "z", .70, .70), ("ET_vs_NETCC", "clahe", .71, .715))]  # +0.01, +0.015: dismiss
    g = px.gate(rows)
    assert g["A2"][0] == "pass (median-only)" and g["A3"][0] == "dismiss"
    assert g["A2"][1:] == pytest.approx((0.03, 0.0)) and g["A3"][1:] == pytest.approx((0.01, 0.015))


@pytest.mark.parametrize("dm,dp,want", [(0.03, 0.03, "pass"), (-0.008, 0.042, "pass (pooled-only)"),
                                        (0.03, 0.0, "pass (median-only)"), (0.01, 0.015, "dismiss"),
                                        (0.02, -1, "pass (median-only)"), (-1, 0.02, "pass (pooled-only)")])  # thr is inclusive
def test_gate_verdict_label(dm, dp, want):
    assert px.gate_verdict(dm, dp) == want


def test_max_vox_none_pools_every_voxel(tmp_path):
    ids = _cases(tmp_path, 1, False)  # one case: pooling every voxel is exactly its per-case AUC
    cap, full = (px.class_auc(ids, "z", tmp_path, "ED_vs_ring", max_vox=m) for m in (100, None))
    assert full["pooled"] == full["pooled_all"] == full["per_case"][ids[0]]
    assert cap["pooled_all"] == full["pooled_all"] and cap["pooled"] != full["pooled"]  # the cap only moves `pooled`
    assert full["mean"] == pytest.approx(np.mean(list(full["per_case"].values())))


def test_proxy_rows_frac_clahe_better(tmp_path):
    rng = np.random.default_rng(2)
    for k in range(4):  # case 3: only the base t2f separates ED; cases 0-2: only the sidecar t2f does
        lab = _label()
        cl = rng.random((2, *SH))
        x = _signal(rng, lab, False)
        if k == 3:
            x[MODS.index("t2f")] += 5 * (lab == 4)
        else:
            cl[0] += 5 * (lab == 4)
        _write(tmp_path, f"c{k}", x, lab, cl)
    rows = {(r["task"], r["variant"]): r for r in px.proxy_rows([f"c{k}" for k in range(4)], tmp_path, workers=1)}
    assert rows["ED_vs_ring", "clahe"]["frac_clahe_better"] == 0.75
    assert np.isnan(rows["ED_vs_ring", "z"]["frac_clahe_better"])
    assert {"mean", "pooled", "pooled_all"} <= set(rows["ED_vs_ring", "z"])


def test_ed_cases_first_five_sorted_with_more_than_1000_ed(tmp_path):
    ids = ["c9", "c1", "c2", "c3", "c4", "c5", "c6", "c7"]
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "label_counts"])
        for cid, ed in zip(ids, (5000, 1000, 1001, 0, 2000, 3000, 4000, 9000)):
            w.writerow([cid, json.dumps([0, 0, 0, 0, ed])])
    assert px.ed_cases(ids, tmp_path) == ["c2", "c4", "c5", "c6", "c7"]


def test_aug_formulas():
    x = np.zeros((1, 3, 1, 1))
    x[0, :, 0, 0] = [0, 50, 100]
    assert np.allclose(px.AUGS["gamma1.5"](x)[0, :, 0, 0], [0, 100 * .5 ** 1.5, 100])
    assert np.allclose(px.AUGS["bias"](np.ones((1, 3, 1, 1)))[0, :, 0, 0], [0.8, 1.0, 1.2])


def test_identity_aug_has_corr_one(tmp_path):
    (tmp_path / "raw").mkdir()
    d, _ = make_case(tmp_path / "raw")
    (tmp_path / "base").mkdir()
    torch.save(pp.build_case(d, CFG), tmp_path / "base" / f"{CID}.pt")
    r = px.aug_invariance(CID, tmp_path, tmp_path / "raw", CFG, augs={"identity": lambda x: x})
    assert r == {"identity": {"t2f": pytest.approx(1.0), "t1c": pytest.approx(1.0)}}
    r = px.aug_invariance(CID, tmp_path, tmp_path / "raw", CFG)  # the real augs: same keys, valid correlations
    assert set(r) == {"gamma0.7", "gamma1.5", "bias"} and all(-1 <= c <= 1 for d in r.values() for c in d.values())
