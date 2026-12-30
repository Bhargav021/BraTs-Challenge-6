"""Cache v2 build + native inverse (ADR-001). Synthetic LPS NIfTI volumes; one real-case check."""
import os
import csv
import fcntl
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
import yaml
from nibabel import orientations as ori
from scipy import ndimage as ndi

import src.data.preprocess as pp

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/cache_v2.yaml").read_text())
MODS = ["t1c", "t1n", "t2f", "t2w"]
SHAPE = (40, 44, 36)
CID = "BraTS-PED-00001-000"
LPS = ("L", "P", "S")


def _head(shape=SHAPE):
    """Ellipsoid head, native LPS array order."""
    g = np.indices(shape).astype(float)
    c = np.array([20, 22, 18.]).reshape(3, 1, 1, 1)
    r = np.array([14, 16, 12.]).reshape(3, 1, 1, 1)
    return (((g - c) / r) ** 2).sum(0) <= 1


def _lps_affine(zooms=(1, 1, 1)):
    a = np.diag([-zooms[0], -zooms[1], zooms[2], 1.0])
    a[1, 3] = (SHAPE[1] - 1) * zooms[1]
    return a


def _save(arr, aff, path, axcodes, zero_sform=False):
    """Write arr (LPS array order, affine aff) reoriented to axcodes; return the array as stored."""
    img = nib.Nifti1Image(arr, aff)
    img = img.as_reoriented(ori.ornt_transform(ori.io_orientation(aff), ori.axcodes2ornt(axcodes)))
    if zero_sform:  # like 159/261 real seg files: valid data, all-zero sform
        hdr = img.header.copy()
        hdr.set_sform(np.zeros((4, 4)), code=1)
        img = nib.Nifti1Image(np.asarray(img.dataobj), None, hdr)
    nib.save(img, path)
    return np.asarray(img.dataobj)


def make_case(tmp_path, *, seg_dtype=np.uint16, zero_sform=False, with_seg=True, edit=None,
              axcodes=LPS, noisy="t2w", zooms=(1, 1, 1), gain=1.0, cid=CID):
    """Synthetic BraTS case dir. Returns (case_dir, seg as stored on disk or None)."""
    rng = np.random.default_rng(0)
    head = _head()
    g = np.indices(SHAPE).astype(float)
    blob = ((g - np.array([24, 24, 20.]).reshape(3, 1, 1, 1)) ** 2).sum(0) <= 16
    aff = _lps_affine(zooms)
    d = tmp_path / cid
    d.mkdir()
    for m, k in zip(MODS, (1.0, 0.8, 1.2, 1.5)):
        v = head * (400 + 100 * rng.random(SHAPE)) + blob * 300.0
        if m == noisy:
            v = np.where(head, v, rng.uniform(1, 5, SHAPE))  # nonzero air, like 00014 / 00084
        _save(v * k * gain, aff, d / f"{cid}-{m}.nii.gz", axcodes)
    seg = None
    if with_seg:
        s = (blob * rng.integers(1, 5, SHAPE)).astype(np.int64)
        if edit:
            s[edit[0]] = edit[1]
        seg = _save(s.astype(seg_dtype), aff, d / f"{cid}-seg.nii.gz", axcodes, zero_sform)
    return d, seg


def _build(tmp_path, **kw):
    d, seg = make_case(tmp_path, **kw)
    return d, seg, pp.build_case(d, CFG)


# ---------------------------------------------------------------- orientation / inverse
@pytest.mark.parametrize("axcodes", [LPS, ("P", "S", "R")])
def test_roundtrip_exact(tmp_path, axcodes):
    d, seg, c = _build(tmp_path, axcodes=axcodes)
    assert seg.any()
    assert c["label"].dtype == torch.uint8 and c["image"].dtype == torch.float16
    assert c["mask"].dtype == torch.bool and c["image"].shape[0] == 4
    back = pp.to_native(c["label"].numpy(), c["meta"])
    assert back.dtype == np.uint8 and back.shape == seg.shape == c["meta"]["orig_shape"]
    assert np.array_equal(back, seg)


def test_layout_is_ras_cropped_to_bbox(tmp_path):
    d, seg, c = _build(tmp_path)  # independent oracle: nibabel's own canonical reorientation
    sl = tuple(slice(*b) for b in c["meta"]["bbox"])
    t1c = nib.as_closest_canonical(nib.load(d / f"{CID}-t1c.nii.gz"))
    assert nib.aff2axcodes(t1c.affine) == ("R", "A", "S")
    assert np.array_equal(c["image"][0].numpy(), np.asarray(t1c.dataobj)[sl].astype(np.float16))
    lab = nib.as_closest_canonical(nib.Nifti1Image(seg, nib.load(d / f"{CID}-t1c.nii.gz").affine))
    assert np.array_equal(c["label"].numpy(), np.asarray(lab.dataobj)[sl])


def test_affine_from_t1c_when_seg_sform_zero(tmp_path):
    d, seg, c = _build(tmp_path, zero_sform=True)
    assert not nib.load(d / f"{CID}-seg.nii.gz").affine[:3, :3].any()  # fixture really is degenerate
    m = c["meta"]
    assert np.array_equal(m["affine_native"], nib.load(d / f"{CID}-t1c.nii.gz").affine)
    assert tuple(m["native_axcodes"]) == LPS
    assert np.array_equal(pp.to_native(c["label"].numpy(), m), seg)


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.uint8])
def test_seg_dtypes_cast_uint8(tmp_path, dtype):
    d, seg, c = _build(tmp_path, seg_dtype=dtype)
    assert seg.dtype == dtype and c["label"].dtype == torch.uint8
    assert set(np.unique(c["label"].numpy())) <= {0, 1, 2, 3, 4}
    assert np.array_equal(pp.to_native(c["label"].numpy(), c["meta"]), seg.astype(np.uint8))


# 257 / 256 wrap to 1 / 0 in uint8, so only a check BEFORE the cast catches them
@pytest.mark.parametrize("dtype,bad", [(np.uint16, 300), (np.int16, 300), (np.int16, -1), (np.uint16, 257), (np.int16, 256)])
def test_seg_value_out_of_range_raises(tmp_path, dtype, bad):
    d, _ = make_case(tmp_path, seg_dtype=dtype, edit=((20, 22, 18), bad))  # 300 would wrap to 44 in uint8
    with pytest.raises(ValueError, match=r"\{0\.\.4\}"):
        pp.build_case(d, CFG)


def test_write_nifti_roundtrip(tmp_path):
    d, seg, c = _build(tmp_path)
    out = tmp_path / "pred.nii.gz"
    pp.write_nifti(pp.to_native(c["label"].numpy(), c["meta"]), c["meta"], out)
    r = nib.load(out)
    assert r.get_data_dtype() == np.uint8
    assert np.array_equal(r.affine, c["meta"]["affine_native"])
    assert np.array_equal(np.asarray(r.dataobj), seg)


# ---------------------------------------------------------------- head mask / crop
def test_noisy_background_mask_is_head(tmp_path):
    d, _, c = _build(tmp_path, noisy="t2w")
    img, _, _ = pp.load_raw(d)
    ell = _head()[::-1, ::-1, :]  # LPS native -> RAS
    assert (img[3][~ell] > 0).all()  # fixture: t2w air is nonzero noise
    m = pp.head_mask(img)
    ref = ndi.binary_dilation(ell, iterations=2)
    assert 2 * (m & ref).sum() / (m.sum() + ref.sum()) >= 0.95
    assert not (ell & ~m).any()  # head fully covered
    assert ndi.distance_transform_edt(~ell)[m].max() <= 2
    # bbox < volume, and the cache mask is the bbox crop of this mask
    assert all(hi - lo < n for (lo, hi), n in zip(c["meta"]["bbox"], SHAPE))
    sl = tuple(slice(*b) for b in c["meta"]["bbox"])
    assert np.array_equal(c["mask"].numpy(), m[sl]) and m[sl].sum() == m.sum()


NEAR = (3, 22, 18)  # native LPS voxel 1 voxel outside the head mask: could be real tumour the mask truncated
AIR = (slice(0, 6), slice(6, 8), slice(6, 8))  # LPS bbox corner, >= 2 voxels from the mask; straddles the crop edge (i < 4 is outside it)


def test_label_outside_mask_raises(tmp_path):
    d, _ = make_case(tmp_path, edit=(NEAR, 1))  # tumour label touching the mask
    img, seg, _ = pp.load_raw(d)
    m = pp.head_mask(img, CFG["head_mask"]["dilate"])
    assert ndi.distance_transform_edt(~m)[(seg > 0) & ~m].tolist() == [1.0]  # fixture: distance 1
    with pytest.raises(ValueError, match="outside"):
        pp.build_case(d, CFG)


@pytest.mark.parametrize("axcodes", [LPS, ("P", "S", "R")])
def test_air_labels_cleared_and_restorable(tmp_path, axcodes):
    d, seg, c = _build(tmp_path, axcodes=axcodes, edit=(AIR, 2))  # t2w air is nonzero noise: signal does not matter, distance does
    m, lab = c["meta"], c["label"].numpy()
    blob = np.zeros(SHAPE, np.uint8)
    blob[AIR] = 2
    ras = np.asarray(nib.as_closest_canonical(nib.Nifti1Image(blob, _lps_affine())).dataobj)  # independent oracle
    want = np.c_[np.argwhere(ras), ras[ras > 0]]
    assert len(want) == 24 and m["air_labels"].dtype == np.int16 and np.array_equal(m["air_labels"], want)
    lo, hi = np.array(m["bbox"]).T
    inside = ((want[:, :3] >= lo) & (want[:, :3] < hi)).all(1)
    assert inside.any() and not inside.all()  # fixture: some air labels inside the crop, some beyond it
    assert not lab[tuple((want[inside, :3] - lo).T)].any()  # cleared in the cache label
    assert m["label_counts"] == np.bincount(lab.ravel(), minlength=5).tolist()  # counts of the cleared label
    assert m["label_counts"][2] == np.bincount(seg.ravel(), minlength=5)[2] - 24
    plain, back = pp.to_native(lab, m), pp.to_native(lab, m, restore_air=True)
    assert np.array_equal(back, seg)  # exact, also for the voxels beyond the crop
    assert (back != plain).sum() == 24 and (seg[back != plain] == 2).all()  # default keeps the cleared label
    assert np.array_equal(pp.to_native(lab, {k: v for k, v in m.items() if k != "air_labels"}, restore_air=True), plain)  # old cache file


def test_val_case_without_seg(tmp_path):
    d, seg, c = _build(tmp_path, with_seg=False)
    assert seg is None and c["label"] is None and c["meta"]["label_counts"] is None
    assert c["meta"]["air_labels"].shape == (0, 4) and c["meta"]["air_labels"].dtype == np.int16
    full = pp.to_native(np.zeros(tuple(hi - lo for lo, hi in c["meta"]["bbox"]), np.uint8), c["meta"])
    assert full.shape == c["meta"]["orig_shape"] == SHAPE and not full.any()


def test_spacing_must_be_1mm(tmp_path):
    d, _ = make_case(tmp_path, zooms=(1, 1, 2))
    with pytest.raises(ValueError, match="spacing"):
        pp.build_case(d, CFG)


def test_image_max_must_be_below_60000(tmp_path):
    d, _ = make_case(tmp_path, gain=100)
    with pytest.raises(ValueError, match="60000"):
        pp.build_case(d, CFG)


# ---------------------------------------------------------------- meta
def test_meta_contents(tmp_path):
    d, seg, c = _build(tmp_path)
    m = c["meta"]
    assert (m["version"], m["layout"], m["case_id"]) == ("v2.0", "RAS", CID)
    assert list(m["modalities"]) == MODS and tuple(m["spacing"]) == (1.0, 1.0, 1.0)
    assert m["label_counts"][1:] == np.bincount(seg.ravel(), minlength=5)[1:].tolist()  # labels all inside the bbox
    assert sum(m["label_counts"]) == c["label"].numel()  # counts describe the stored (cropped) label
    assert m["air_labels"].shape == (0, 4) and m["air_summary"] == ""
    assert set(m["src_md5"]) == set(MODS) | {"seg"}
    assert m["src_md5"]["t1c"] == hashlib.md5((d / f"{CID}-t1c.nii.gz").read_bytes()).hexdigest()
    assert m["cfg_hash"] == pp.cfg_hash(CFG)
    assert set(m["norm_stats"]) == {"lo", "hi", "mean", "std"}
    assert all(np.asarray(v).shape == (4,) and np.asarray(v).dtype == np.float64 for v in m["norm_stats"].values())


def test_build_norm_stats_from_f64_raw_inside_mask(tmp_path):
    d, _, c = _build(tmp_path)
    img, _, _ = pp.load_raw(d)
    sl = (slice(None), *(slice(*b) for b in c["meta"]["bbox"]))
    want = pp.norm_stats(img[sl], c["mask"].numpy())
    got = c["meta"]["norm_stats"]
    assert all(np.array_equal(got[k], want[k]) for k in want)
    # not the f16-rounded image, and not the air: both would give different numbers
    f16 = pp.norm_stats(c["image"].numpy().astype(np.float64), c["mask"].numpy())
    assert any(not np.array_equal(got[k], f16[k]) for k in want)
    assert any(not np.allclose(got[k], pp.norm_stats(img[sl], np.ones_like(c["mask"].numpy()))[k]) for k in want)


def test_cfg_hash_ignores_paths_and_clahe_only():
    h = pp.cfg_hash(CFG)
    assert h == pp.cfg_hash({**CFG, "paths": {"out_root": "/elsewhere"}})
    assert h == pp.cfg_hash({**CFG, "clahe": {**CFG["clahe"], "clip_limit": 0.02}})  # no base rebuild for CLAHE
    assert h != pp.cfg_hash({**CFG, "head_mask": {"dilate": 3}})
    assert h != pp.cfg_hash({**CFG, "norm": {"percentiles": [1, 99]}})


def test_clahe_cfg_hash_tracks_clahe_and_base():
    h = pp.clahe_cfg_hash(CFG)
    assert h != pp.cfg_hash(CFG)
    assert h == pp.clahe_cfg_hash({**CFG, "paths": {"out_root": "/elsewhere"}})
    assert h != pp.clahe_cfg_hash({**CFG, "clahe": {**CFG["clahe"], "clip_limit": 0.02}})
    assert h != pp.clahe_cfg_hash({**CFG, "head_mask": {"dilate": 3}})  # a new base invalidates its sidecars


# ---------------------------------------------------------------- z-score
def _volume():
    """Gamma-distributed 'tissue' inside an ellipsoid mask, nonzero noise outside (must not enter the stats)."""
    rng = np.random.default_rng(1)
    shp = (20, 22, 18)
    mask = (((np.indices(shp) - np.array([10, 11, 9]).reshape(3, 1, 1, 1)) / np.array([8, 9, 7]).reshape(3, 1, 1, 1)) ** 2).sum(0) <= 1
    x = np.where(mask, rng.gamma(2.0, 300.0, (4, *shp)), rng.uniform(1, 5, (4, *shp)))
    x[:, 0, 0, 0] = 1e4  # inside no mask: huge air outlier must not move lo/hi
    return x, mask


def test_norm_stats_inside_mask_from_percentiles():
    x, mask = _volume()
    st = pp.norm_stats(x, mask)
    for c in range(4):
        v = x[c][mask]
        lo, hi = np.percentile(v, [0.5, 99.5])
        cl = np.clip(v, lo, hi)
        assert np.allclose([st["lo"][c], st["hi"][c], st["mean"][c], st["std"][c]], [lo, hi, cl.mean(), cl.std()])


def test_normalize_zero_mean_unit_std_in_mask_air_outside():
    x, mask = _volume()
    st = pp.norm_stats(x, mask)
    z16 = pp.normalize(x.astype(np.float16), st, mask)
    z32 = pp.normalize(x.astype(np.float32), st, mask)
    assert z16.dtype == z32.dtype == np.float32
    assert np.allclose(z32[:, mask].mean(1), 0, atol=1e-3) and np.allclose(z32[:, mask].std(1), 1, atol=1e-3)
    assert np.abs(z16 - z32).max() < 0.01
    lo, hi, mu, sd = (st[k].reshape(4, 1, 1, 1) for k in ("lo", "hi", "mean", "std"))
    zlo = ((lo - mu) / sd).astype(np.float32)  # outside the head = this channel's air value, not 0 (= the head's mean)
    for z in (z16, z32):
        assert np.abs(z[:, ~mask] - np.broadcast_to(zlo, z.shape)[:, ~mask]).max() < 1e-6 and (zlo < 0).all()
    ref = np.where(mask, (np.clip(x.astype(np.float32).astype(np.float64), lo, hi) - mu) / sd, (lo - mu) / sd)
    assert np.abs(z32 - ref).max() < 1e-4  # f32 in -> no hidden f16 rounding
    t = pp.normalize(torch.from_numpy(x.astype(np.float16)), st, torch.from_numpy(mask))  # torch in -> torch out
    assert t.dtype == torch.float32 and np.array_equal(t.numpy(), z16)


def test_normalize_background_continuous():
    x, mask = _volume()
    x[:, 10, 11, 9:14] = 0  # raw 0 inside the mask, <= lo -> clamps to lo
    st = pp.norm_stats(x, mask)
    z = pp.normalize(x, st, mask)
    lo, mu, sd = (st[k].astype(np.float32) for k in ("lo", "mean", "std"))
    zlo = (lo - mu) / sd  # f32 like normalize -> bitwise equal
    assert mask[10, 11, 9:14].all() and (st["lo"] > 0).all()
    for c in range(4):
        assert (z[c, 10, 11, 9:14] == zlo[c]).all() and (z[c, ~mask] == zlo[c]).all()


def test_normalize_padding_consistent():
    x, mask = _volume()
    st = pp.norm_stats(x, mask)
    pad = [(0, 0)] + [(5, 5)] * 3  # patch extends past the crop: raw 0, mask False
    z = pp.normalize(np.pad(x, pad), st, np.pad(mask, pad[1:]))
    lo, mu, sd = (st[k].astype(np.float32) for k in ("lo", "mean", "std"))
    zlo = (lo - mu) / sd  # f32 like normalize -> bitwise equal
    ring = np.ones(z.shape[1:], bool)
    ring[5:-5, 5:-5, 5:-5] = False
    for c in range(4):
        assert (z[c][ring] == zlo[c]).all()
        assert np.array_equal(z[c, 5:-5, 5:-5, 5:-5], pp.normalize(x, st, mask)[c])  # crop interior unchanged


def test_normalize_batched_matches_unbatched():
    x, mask = _volume()
    st = pp.norm_stats(x, mask)
    z = pp.normalize(x[None], st, mask)  # (B,C,X,Y,Z): the stats must follow C, not broadcast over B
    assert z.shape == (1, 4, *mask.shape)
    assert np.array_equal(z, pp.normalize(x, st, mask)[None])


# ---------------------------------------------------------------- loader
def _write_base(tmp_path):
    d, seg, c = _build(tmp_path)
    torch.save(c, tmp_path / "base.pt")
    return c


def _sidecar(c, **over):
    sh = tuple(c["image"].shape[1:])
    s = dict(clahe=torch.rand(2, *sh).half(), mods=["t2f", "t1c"], params={}, cfg_hash=pp.clahe_cfg_hash({**CFG, "clahe": {}}), bbox=c["meta"]["bbox"],
             version=c["meta"]["version"], layout=pp.LAYOUT, stats={k: np.array([1.0, 2.0]) for k in ("lo", "hi", "mean", "std")})
    return {**s, **over}


def test_load_case_base_only(tmp_path):
    c = _write_base(tmp_path)
    r = pp.load_case(tmp_path / "base.pt")
    assert r["image"].dtype == torch.float16 and torch.equal(r["image"], c["image"])
    assert torch.equal(r["label"], c["label"]) and torch.equal(r["mask"], c["mask"])
    assert np.array_equal(r["stats"]["std"], c["meta"]["norm_stats"]["std"]) and r["meta"]["case_id"] == CID


def test_load_case_with_sidecar_appends_channels_and_stats(tmp_path):
    c = _write_base(tmp_path)
    s = _sidecar(c)
    torch.save(s, tmp_path / "clahe.pt")
    r = pp.load_case(tmp_path / "base.pt", tmp_path / "clahe.pt")
    assert r["image"].shape[0] == 6 and torch.equal(r["image"][4:], s["clahe"]) and torch.equal(r["image"][:4], c["image"])
    assert r["stats"]["mean"].shape == (6,) and r["stats"]["lo"][4:].tolist() == [1.0, 2.0]
    assert np.array_equal(r["stats"]["hi"][:4], c["meta"]["norm_stats"]["hi"])


@pytest.mark.parametrize("over,msg", [
    (dict(version="v9.9"), "version"),
    (dict(layout="LPS"), "version"),
    (dict(bbox=((0, 1), (0, 1), (0, 1))), "bbox"),
    (dict(clahe=torch.zeros(2, 3, 3, 3).half()), "shape"),
])
def test_load_case_sidecar_mismatch_raises(tmp_path, over, msg):
    c = _write_base(tmp_path)
    torch.save(_sidecar(c, **over), tmp_path / "clahe.pt")
    with pytest.raises(ValueError, match=msg):
        pp.load_case(tmp_path / "base.pt", tmp_path / "clahe.pt")


def test_load_case_rejects_sidecar_from_other_base_cfg(tmp_path):
    c = _write_base(tmp_path)
    torch.save(_sidecar(c), tmp_path / "clahe.pt")
    pp.load_case(tmp_path / "base.pt", tmp_path / "clahe.pt")  # consistent pair loads
    torch.save({**c, "meta": {**c["meta"], "cfg_hash": "0" * 40}}, tmp_path / "base.pt")  # base rebuilt under another cfg
    with pytest.raises(ValueError, match="sidecar"):
        pp.load_case(tmp_path / "base.pt", tmp_path / "clahe.pt")


def test_load_case_selects_clahe_mods(tmp_path):
    c = _write_base(tmp_path)
    s = _sidecar(c)  # mods ["t2f", "t1c"]; stats are 1.0 for t2f and 2.0 for t1c
    torch.save(s, tmp_path / "clahe.pt")
    b, cp = tmp_path / "base.pt", tmp_path / "clahe.pt"
    full = pp.load_case(b, cp)
    one = pp.load_case(b, cp, clahe_mods=["t1c"])
    i = s["mods"].index("t1c")
    assert one["image"].shape[0] == 5
    assert torch.equal(one["image"][:4], full["image"][:4])
    assert torch.equal(one["image"][4], s["clahe"][i])
    for k in ("lo", "hi", "mean", "std"):
        assert one["stats"][k].shape == (5,) and one["stats"][k][4] == s["stats"][k][i]
    assert torch.equal(pp.load_case(b, cp, clahe_mods=None)["image"], full["image"])


def test_load_case_unknown_clahe_mod_raises(tmp_path):
    c = _write_base(tmp_path)
    torch.save(_sidecar(c), tmp_path / "clahe.pt")
    with pytest.raises(ValueError, match="t2w"):
        pp.load_case(tmp_path / "base.pt", tmp_path / "clahe.pt", clahe_mods=["t2w"])


# ---------------------------------------------------------------- CLAHE sidecar
def test_clahe_shape_range_bbox(tmp_path):
    c = _build(tmp_path)[2]
    s = pp.clahe_channels(c, CFG)
    y, m = s["clahe"], c["mask"]
    assert y.dtype == torch.float16 and tuple(y.shape) == (2, *c["image"].shape[1:])
    yf = y.float()
    assert yf.min() >= 0 and yf.max() <= 1 and yf[:, m].std() > 0.05  # in [0,1] and not flat
    assert not y[:, ~m].any()  # zero outside the mask
    assert s["bbox"] == c["meta"]["bbox"] and s["version"] == c["meta"]["version"]
    assert s["mods"] == CFG["clahe"]["mods"] == ["t2f", "t1c"] and s["params"] == CFG["clahe"]
    assert s["cfg_hash"] == pp.clahe_cfg_hash(CFG)
    want = pp.norm_stats(y.numpy().astype(np.float64), m.numpy(), CFG["norm"]["percentiles"])  # f16 vs f64 CLAHE: ~1e-3
    assert all(s["stats"][k].dtype == np.float64 and np.allclose(s["stats"][k], want[k], atol=2e-3) for k in want)


def test_clahe_output_is_re_masked(tmp_path, monkeypatch):
    c = _build(tmp_path)[2]
    monkeypatch.setattr(pp, "equalize_adapthist", lambda x, **kw: np.ones_like(x))  # CLAHE that lifts the background
    y = pp.clahe_channels(c, CFG)["clahe"]
    assert y[:, c["mask"]].eq(1).all() and not y[:, ~c["mask"]].any()


def test_clahe_ignores_voxels_outside_mask(tmp_path):
    c = _build(tmp_path)[2]
    a = pp.clahe_channels(c, CFG)["clahe"]
    c["image"][:, ~c["mask"]] = 3000  # bright air above hi: must not reach the tile histograms
    assert torch.equal(a, pp.clahe_channels(c, CFG)["clahe"])


def test_clahe_channel_order_follows_cfg(tmp_path):
    c = _build(tmp_path)[2]
    rev = {**CFG, "clahe": {**CFG["clahe"], "mods": ["t1c", "t2f"]}}
    a, b = pp.clahe_channels(c, CFG), pp.clahe_channels(c, rev)
    assert torch.equal(a["clahe"][0], b["clahe"][1]) and torch.equal(a["clahe"][1], b["clahe"][0])
    assert not torch.equal(a["clahe"][0], a["clahe"][1])  # the two modalities really differ


def test_clahe_sidecar_carries_layout_and_load_case_requires_it(tmp_path):
    c = _write_base(tmp_path)
    s = pp.clahe_channels(c, CFG)
    assert s["layout"] == c["meta"]["layout"] == "RAS"
    torch.save({k: v for k, v in s.items() if k != "layout"}, tmp_path / "nolayout.pt")
    with pytest.raises(KeyError):  # a sidecar that does not state its layout is not accepted
        pp.load_case(tmp_path / "base.pt", tmp_path / "nolayout.pt")


def test_clahe_uses_f64_raw_when_given(tmp_path, monkeypatch):
    c = _build(tmp_path)[2]
    seen = []
    monkeypatch.setattr(pp, "equalize_adapthist", lambda x, **kw: seen.append(x) or x)
    raw = c["image"].numpy().astype(np.float64) + 0.3  # finer than f16 resolution around 400-600
    pp.clahe_channels(c, CFG)
    pp.clahe_channels(c, CFG, raw=raw)
    st, m = c["meta"]["norm_stats"], c["mask"].numpy()
    for k, src in ((0, c["image"].numpy().astype(np.float64)), (2, raw)):  # seen = [f16 path t2f, t1c, raw path t2f, t1c]
        i = c["meta"]["modalities"].index(CFG["clahe"]["mods"][k % 2])
        want = (np.clip(src[i], st["lo"][i], st["hi"][i]) - st["lo"][i]) / (st["hi"][i] - st["lo"][i]) * m
        assert np.array_equal(seen[k], want)
    assert not np.array_equal(seen[0], seen[2])


def test_clahe_sidecar_loads_and_shifted_bbox_raises(tmp_path):
    c = _write_base(tmp_path)
    s = pp.clahe_channels(c, CFG)
    torch.save(s, tmp_path / "clahe.pt")
    r = pp.load_case(tmp_path / "base.pt", tmp_path / "clahe.pt")  # real sidecar format satisfies load_case
    assert r["image"].shape[0] == 6 and torch.equal(r["image"][4:], s["clahe"]) and r["stats"]["lo"].shape == (6,)
    torch.save({**s, "bbox": tuple((lo + 1, hi + 1) for lo, hi in s["bbox"])}, tmp_path / "shifted.pt")
    with pytest.raises(ValueError, match="bbox"):
        pp.load_case(tmp_path / "base.pt", tmp_path / "shifted.pt")


# ---------------------------------------------------------------- grad_mag
@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_grad_mag_linear_ramp(sigma):
    s, r = 0.7, int(np.ceil(3 * sigma))
    x = torch.zeros(2, 2, 24, 26, 28)
    x[:, 0] = s * torch.arange(24.).view(1, 24, 1, 1)  # slope s along D
    x[:, 1] = 2 * s * torch.arange(26.).view(1, 1, 26, 1)  # slope 2s along H: channels stay independent
    g = pp.grad_mag(x, sigma)
    assert g.shape == x.shape and torch.isfinite(g).all()
    inner = (slice(None), slice(r, -r), slice(r, -r), slice(r, -r))
    assert torch.allclose(g[:, 0][inner], torch.tensor(s), atol=1e-5)
    assert torch.allclose(g[:, 1][inner], torch.tensor(2 * s), atol=1e-5)
    assert (g[:, 0] <= s + 1e-5).all() and (g[:, 0] > 0).all()  # replicate padding flattens the ramp at the border


def test_grad_mag_constant_is_zero():
    g = pp.grad_mag(torch.full((1, 3, 12, 14, 16), 5.0))
    assert torch.isfinite(g).all() and g.abs().max() < 1e-6  # replicate padding: no fake edge at the border


def test_grad_mag_is_float32_even_for_f16_input_and_under_autocast():
    x = (torch.rand(1, 2, 12, 12, 12) * 10).half()
    assert pp.grad_mag(x).dtype == torch.float32
    with torch.autocast("cpu", dtype=torch.bfloat16):  # conv3d would drop to bf16 here without the guard
        g = pp.grad_mag(x)
    assert g.dtype == torch.float32 and torch.allclose(g, pp.grad_mag(x.float()))


# ---------------------------------------------------------------- build CLI (run_case / main)
BRIEF_COLS = ("case_id split crop_shape bbox mask_frac label_counts seg_dtype roundtrip_ok src_md5 out_md5 out_md5_clahe "
              "version cfg_hash lib_versions git_hash sec_base sec_clahe peak_rss_mb status").split() + \
    [f"{k}_{m}" for k in ("max", "bgzero") for m in MODS]


def _raw(tmp_path):
    (tmp_path / "raw").mkdir()
    return tmp_path / "raw", tmp_path / "out"


def _writes(monkeypatch, fn):
    """Names of the cache dirs torch.save wrote into while fn() ran (the .tmp of each atomic write)."""
    got, orig = [], torch.save
    monkeypatch.setattr(torch, "save", lambda o, p, *a, **k: (got.append(Path(p).parent.name), orig(o, p, *a, **k))[1])
    return fn(), got


@pytest.mark.parametrize("axcodes", [LPS, ("P", "S", "R")])
def test_run_case_builds_row_and_files(tmp_path, axcodes):
    raw, out = _raw(tmp_path)
    d, seg = make_case(raw, axcodes=axcodes)
    r = pp.run_case(d, "train", CFG, out, True, {"git_hash": "abc1234", "lib_versions": "numpy=x"})
    base, side = out / "base" / f"{CID}.pt", out / "clahe" / f"{CID}.pt"
    assert r["status"] == "ok" and r["roundtrip_ok"] is True and r["git_hash"] == "abc1234"
    assert pp.load_case(base, side)["image"].shape[0] == 6
    lc, want = json.loads(r["label_counts"]), np.bincount(seg.ravel().astype(np.int64), minlength=5)
    assert lc[1:] == want[1:].tolist() and lc[0] < want[0]  # classes 1-4 identical; class 0 loses the cropped-away air
    assert r["seg_dtype"] == "uint16" and r["split"] == "train" and r["version"] == CFG["version"]
    assert r["label_air_dropped"] == 0 and r["air_labels_summary"] == ""
    assert r["out_md5"] == hashlib.md5(base.read_bytes()).hexdigest() and r["out_md5_clahe"] == hashlib.md5(side.read_bytes()).hexdigest()
    assert r["cfg_hash"] == pp.cfg_hash(CFG) and r["peak_rss_mb"] > 0 and r["sec_base"] > 0 and r["sec_clahe"] > 0
    assert json.loads(r["crop_shape"]) == [hi - lo for lo, hi in json.loads(r["bbox"])] and 0 < r["mask_frac"] <= 1
    assert all(f"max_{m}" in r and 0 <= r[f"bgzero_{m}"] <= 1 for m in MODS)
    assert r["bgzero_t2w"] < 0.01 < r["bgzero_t1c"]  # t2w has nonzero air in the synthetic head, t1c an exact-zero background
    assert not list(out.rglob("*.tmp")) and set(json.loads(r["src_md5"])) == {*MODS, "seg"}


def test_run_case_skips_fresh_and_rebuilds_only_stale(tmp_path, monkeypatch):
    raw, out = _raw(tmp_path)
    d, _ = make_case(raw)
    run = lambda cfg=CFG, clahe=True: _writes(monkeypatch, lambda: pp.run_case(d, "train", cfg, out, clahe, {}))
    assert run()[1] == ["base", "clahe"]
    r, w = run()
    assert w == [] and "status" not in r  # same version + cfg_hash on both files: nothing read raw, nothing written
    assert run({**CFG, "clahe": {**CFG["clahe"], "clip_limit": 0.02}})[1] == ["clahe"]  # tuning CLAHE keeps the base
    assert run(CFG, clahe=False)[1] == []  # --no-clahe: a fresh base needs nothing, the other sidecar is ignored
    assert run({**CFG, "head_mask": {"dilate": 3}})[1] == ["base", "clahe"]  # base cfg change invalidates both
    assert run({**CFG, "version": "v9.9"})[1] == ["base", "clahe"]
    side = out / "clahe" / f"{CID}.pt"
    stale = torch.load(side, weights_only=False)
    assert stale["cfg_hash"] == pp.clahe_cfg_hash({**CFG, "version": "v9.9"})


def test_cli_rebuilds_sidecar_when_base_rebuilt(tmp_path, monkeypatch):
    raw, out = _raw(tmp_path)
    d, _ = make_case(raw)
    run = lambda: _writes(monkeypatch, lambda: pp.run_case(d, "train", CFG, out, True, {}))[1]
    assert run() == ["base", "clahe"]
    (out / "base" / f"{CID}.pt").unlink()  # base lost: the sidecar must be rebuilt from the same raw, not kept
    assert run() == ["base", "clahe"]


def test_run_case_no_clahe_builds_base_only(tmp_path, monkeypatch):
    raw, out = _raw(tmp_path)
    d, _ = make_case(raw)
    r, w = _writes(monkeypatch, lambda: pp.run_case(d, "train", CFG, out, False, {}))
    assert w == ["base"] and r["status"] == "ok" and "out_md5_clahe" not in r and "sec_clahe" not in r
    assert not (out / "clahe").exists()


def test_run_case_val_case_without_seg(tmp_path):
    raw, out = _raw(tmp_path)
    d, _ = make_case(raw, with_seg=False)
    r = pp.run_case(d, "val", CFG, out, True, {})
    assert r["status"] == "ok" and r["split"] == "val"
    assert (r["label_counts"], r["roundtrip_ok"], r["seg_dtype"]) == ("", "", "")
    assert r["label_air_dropped"] == 0 and r["air_labels_summary"] == ""


def test_run_case_failure_is_a_row_and_writes_nothing(tmp_path):
    raw, out = _raw(tmp_path)
    d, _ = make_case(raw, edit=(NEAR, 1))  # tumour label in the air
    r = pp.run_case(d, "train", CFG, out, True, {})
    assert r["status"].startswith("failed:") and "outside" in r["status"] and "Traceback" in r["tb"]
    assert not list(out.rglob("*.pt*"))


def test_manifest_label_air_dropped_column(tmp_path):
    raw, out = _raw(tmp_path)
    d, seg = make_case(raw, edit=(AIR, 2))
    r = pp.run_case(d, "train", CFG, out, False, {})
    assert r["status"] == "ok" and r["roundtrip_ok"] is True and r["label_air_dropped"] == 24
    img, _, _ = pp.load_raw(d)
    x, y, z = np.meshgrid(range(34, 40), range(36, 38), range(6, 8), indexing="ij")  # AIR in RAS (x, y flip)
    sel = np.zeros(SHAPE, bool)
    sel[x, y, z] = True
    dmin = ndi.distance_transform_edt(~pp.head_mask(img, CFG["head_mask"]["dilate"]))[sel].min()
    assert dmin >= 2
    assert r["air_labels_summary"] == f"label2:24 ras_min[34,36,6] ras_max[39,37,7] dmin={dmin:.1f} maxsig={img[:, sel].max():.1f}"
    lc = json.loads(r["label_counts"])  # raw counts = cache counts + air
    assert lc[2] + 24 == np.bincount(seg.ravel().astype(np.int64), minlength=5)[2]
    assert r["roundtrip_ok"] is True and "tb" not in r


def test_main_logs_air_count_and_clean_case_has_no_air(tmp_path):
    raw, out = _raw(tmp_path)
    ids = [f"BraTS-PED-0000{i}-000" for i in (1, 2)]
    make_case(raw, cid=ids[0], edit=(AIR, 2))
    make_case(raw, cid=ids[1])
    assert pp.main(["--config", _cfg_file(tmp_path, raw, out), "--split", "train", "--workers", "1", "--no-clahe"]) == 0
    rows = _rows(out)
    assert [rows[i]["label_air_dropped"] for i in ids] == ["24", "0"] and rows[ids[1]]["air_labels_summary"] == ""
    assert rows[ids[0]]["roundtrip_ok"] == "True" and rows[ids[0]]["air_labels_summary"].startswith("label2:24 ")
    lines = {i: next(l for l in (out / "build.log").read_text().splitlines() if i in l) for i in ids}
    assert lines[ids[0]].endswith("MB air 24") and " air" not in lines[ids[1]]


def test_mixed_near_and_far_air_labels_raise(tmp_path):
    raw, out = _raw(tmp_path)
    both = np.zeros(SHAPE, bool)
    both[AIR] = both[NEAR] = True  # a stray blob >= 2 voxels clear, plus one label touching the mask: real tumour may be truncated
    d, _ = make_case(raw, edit=(both, 2))
    r = pp.run_case(d, "train", CFG, out, True, {})
    assert r["status"].startswith("failed:ValueError") and "25 label voxels outside" in r["status"] and not list(out.rglob("*.pt*"))


def test_label_count_mismatch_is_a_failure(tmp_path, monkeypatch):
    raw, out = _raw(tmp_path)
    d, _ = make_case(raw)
    orig = pp.build_case

    def lossy(*a, **k):
        c = orig(*a, **k)
        c["label"][c["label"] == 3] = 0  # cache silently loses the cystic class
        return c

    monkeypatch.setattr(pp, "build_case", lossy)
    r = pp.run_case(d, "train", CFG, out, True, {})
    assert r["status"].startswith("failed:") and "label" in r["status"] and not list(out.rglob("*.pt*"))


def _cfg_file(tmp_path, raw, out):
    cfg = {**CFG, "paths": dict(train_root=str(raw), val_root=str(raw), out_root=str(out))}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    return str(tmp_path / "cfg.yaml")


def _rows(out):
    with open(out / "manifest.csv", newline="") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def test_main_isolates_failures_merges_manifest_and_rerun_skips(tmp_path):
    raw, out = _raw(tmp_path)
    ids = [f"BraTS-PED-0000{i}-000" for i in (1, 2, 3)]
    make_case(raw, cid=ids[0])
    make_case(raw, cid=ids[1], edit=(NEAR, 1))  # fails
    make_case(raw, cid=ids[2])
    (raw / "notacase").mkdir()
    cf = _cfg_file(tmp_path, raw, out)
    assert pp.main(["--config", cf, "--split", "train", "--workers", "2"]) == 1  # a case failed -> non-zero, run finished
    rows = _rows(out)
    assert list(rows) == ids and [r["status"][:6] for r in rows.values()] == ["ok", "failed", "ok"]
    assert set(BRIEF_COLS) <= set(next(iter(rows.values()))) and rows[ids[0]]["lib_versions"] and rows[ids[0]]["git_hash"]
    assert "tb" not in rows[ids[0]]
    log = (out / "build.log").read_text()
    assert "Traceback" in log and ids[1] in log and "notacase" not in log and not list(out.rglob("*.tmp"))
    first = rows[ids[0]]
    # rerun restricted to one built case: skipped, row untouched, others kept
    assert pp.main(["--config", cf, "--split", "train", "--ids", ids[0], "--workers", "1"]) == 0
    assert _rows(out)[ids[0]] == first and list(_rows(out)) == ids
    # fix the failing case: its row is replaced by an ok one, the rest stays
    import shutil
    shutil.rmtree(raw / ids[1])
    make_case(raw, cid=ids[1])
    assert pp.main(["--config", cf, "--split", "train", "--workers", "2"]) == 0
    rows = _rows(out)
    assert [r["status"] for r in rows.values()] == ["ok"] * 3 and rows[ids[0]] == first and rows[ids[1]]["out_md5"]


def test_train_case_without_seg_fails_and_exit_is_nonzero(tmp_path):
    raw, out = _raw(tmp_path)
    d, _ = make_case(raw, with_seg=False)  # e.g. a transient ENOENT on the Drive mount: must not become an unlabelled "ok" case
    r = pp.run_case(d, "train", CFG, out, True, {})
    assert r["status"].startswith("failed:") and "seg" in r["status"] and not list(out.rglob("*.pt*"))
    assert pp.main(["--config", _cfg_file(tmp_path, raw, out), "--split", "train", "--workers", "1"]) == 1
    assert _rows(out)[CID]["status"].startswith("failed:") and not list(out.rglob("*.pt*"))


def _write_rows(out, rows):
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, pp.COLS, restval="")
        w.writeheader()
        w.writerows(rows)


def test_main_rebuilds_cases_without_a_complete_ok_row(tmp_path):
    raw, out = _raw(tmp_path)
    make_case(raw)
    args = ["--config", _cfg_file(tmp_path, raw, out), "--split", "train", "--workers", "1"]
    assert pp.main(args) == 0
    good = _rows(out)[CID]
    # (a) a worker wrote the files but main died before saving the row: files fresh, no row
    _write_rows(out, [])
    assert pp.main(args) == 0
    r = _rows(out)[CID]
    assert r["status"] == "ok" and r["sec_base"] and r["sec_clahe"] and r["roundtrip_ok"] == "True"  # rebuilt, full row
    assert {k: r[k] for k in ("out_md5", "out_md5_clahe", "label_counts", "src_md5", "bbox")} == \
        {k: good[k] for k in ("out_md5", "out_md5_clahe", "label_counts", "src_md5", "bbox")}
    # (b) an ok row that never recorded its sidecar (e.g. a --no-clahe row) does not vouch for a sidecar that is on disk
    _write_rows(out, [{**r, "out_md5_clahe": "", "sec_clahe": ""}])
    assert pp.main(args) == 0
    assert _rows(out)[CID]["sec_clahe"] and _rows(out)[CID]["out_md5_clahe"] == good["out_md5_clahe"]
    # (c) an ok, complete row + fresh files is still skipped: row untouched
    before = _rows(out)[CID]
    assert pp.main(args) == 0 and _rows(out)[CID] == before


def test_main_refuses_a_second_run_while_the_lock_is_held(tmp_path):
    raw, out = _raw(tmp_path)
    make_case(raw)
    out.mkdir()
    args = ["--config", _cfg_file(tmp_path, raw, out), "--split", "train", "--workers", "1"]
    with open(out / ".build.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # another build is running on this out_root
        with pytest.raises(SystemExit, match="another build") as e:
            pp.main(args)
        assert e.value.code and not (out / "manifest.csv").exists()  # a message code = exit status 1; nothing was touched
    assert pp.main(args) == 0  # lock released with the file: the next run proceeds
    assert pp.main(args) == 0  # and releases its own


def test_main_unknown_id_is_an_error(tmp_path):
    raw, out = _raw(tmp_path)
    make_case(raw)
    with pytest.raises(SystemExit):
        pp.main(["--config", _cfg_file(tmp_path, raw, out), "--split", "train", "--ids", "BraTS-PED-09999-000"])


# ---------------------------------------------------------------- real case (needs the Drive mount)
REAL = Path(CFG["paths"]["train_root"]) / "BraTS-PED-00008-000"


@pytest.mark.skipif(not os.path.isdir(REAL), reason="raw case BraTS-PED-00008-000 not available")
def test_f16_storage_error():
    x64, seg, _ = pp.load_raw(REAL)
    mask = pp.head_mask(x64, CFG["head_mask"]["dilate"])
    assert not (seg[~mask] > 0).any()
    st = pp.norm_stats(x64, mask, CFG["norm"]["percentiles"])
    a = pp.normalize(x64, st, mask)
    b = pp.normalize(x64.astype(np.float16), st, mask)  # the cache stores f16 raw; this is the only rounding
    assert np.abs(a - b).max() < 0.01
