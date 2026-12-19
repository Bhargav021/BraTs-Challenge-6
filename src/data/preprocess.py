"""Cache v2 build + native inverse (ADR-001). Raw BraTS NIfTI -> RAS float16 cache; to_native maps back."""
import argparse
import csv
import fcntl
import hashlib
import importlib.metadata as md
import json
import math
import multiprocessing
import os
import resource
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from nibabel import orientations as ori
from scipy import ndimage as ndi
from skimage.exposure import equalize_adapthist
from skimage.filters import threshold_otsu

LAYOUT = "RAS"
MODS = ("t1c", "t1n", "t2f", "t2w")


def _reorient(a, src, dst):
    """Array in axcodes `src` -> axcodes `dst`. Axis permutation + flips only, so exact."""
    t = ori.ornt_transform(ori.axcodes2ornt(src), ori.axcodes2ornt(dst))
    return np.ascontiguousarray(ori.apply_orientation(a, t))


def load_raw(case_dir, mods=MODS):
    """-> (img (C,X,Y,Z) float64 RAS, seg uint8 RAS | None, hdr). Orientation/affine come from t1c only:
    159/261 real seg files have an all-zero sform."""
    case_dir = Path(case_dir)
    cid = case_dir.name
    p = {m: case_dir / f"{cid}-{m}.nii.gz" for m in (*mods, "seg")}
    ref = nib.load(p["t1c"])
    ax, shape = nib.aff2axcodes(ref.affine), ref.shape
    spacing = tuple(float(z) for z in ref.header.get_zooms()[:3])
    if not np.allclose(spacing, 1):  # no resampling in v2: refuse anything that is not 1 mm
        raise ValueError(f"{cid}: spacing {spacing} is not 1 mm")

    def vol(m):
        a = np.asarray(nib.load(p[m]).dataobj)
        if a.shape != shape:
            raise ValueError(f"{cid}: {m} shape {a.shape} != t1c {shape}")
        return a

    img = np.stack([_reorient(vol(m).astype(np.float64), ax, LAYOUT) for m in mods])
    seg = None
    if p["seg"].exists():
        s = vol("seg")
        ok = np.isin(s, range(5))  # check BEFORE the uint8 cast: 300 would wrap to 44
        if not ok.all():
            raise ValueError(f"{cid}: seg values outside {{0..4}}: {np.unique(s[~ok])[:8].tolist()}")
        seg = _reorient(s.astype(np.uint8), ax, LAYOUT)
    md5 = {m: hashlib.md5(f.read_bytes()).hexdigest() for m, f in p.items() if f.exists()}
    hdr = dict(case_id=cid, affine_native=ref.affine, native_axcodes=ax, orig_shape=shape, spacing=spacing,
               src_md5=md5)
    return img, seg, hdr


def head_mask(img, dilate=2):
    """(C,X,Y,Z) -> bool (X,Y,Z). Per-modality Otsu on log1p of nonzero voxels, union, largest 26-connected
    component, filled, dilated `dilate` voxels (6-connected, so within `dilate` mm). A head mask: skull and scalp
    stay in."""
    m = np.zeros(img.shape[1:], bool)
    for x in img:
        v = np.log1p(x[x > 0])
        # skimage returns the centre of the last low-class bin (256 bins); its upper edge is the real class
        # boundary. Without the half-bin shift, noise in the top half of that bin leaks into the mask.
        m |= x > np.expm1(threshold_otsu(v) + np.ptp(v) / 512)
    lab, n = ndi.label(m, np.ones((3, 3, 3)))
    if not n:
        raise ValueError("empty head mask")
    m = ndi.binary_fill_holes(lab == 1 + np.argmax(np.bincount(lab.ravel())[1:]))
    return ndi.binary_dilation(m, iterations=dilate) if dilate else m


def norm_stats(x64, mask, pct=(0.5, 99.5)):
    """Per-channel z-score stats inside the mask, from the float64 raw (before any float16 rounding):
    lo/hi = percentiles, mean/std of the values clipped to [lo, hi]. Each is a float64 array (C,)."""
    # ponytail: no std==0 guard; a flat channel inside the mask would need a nonzero-but-constant modality,
    # and head_mask already raises on an empty one. Add a check if the dry run ever hits it.
    s = {k: [] for k in ("lo", "hi", "mean", "std")}
    for x in x64:
        v = x[mask]
        lo, hi = np.percentile(v, pct)
        c = np.clip(v, lo, hi)
        for k, val in zip(s, (lo, hi, c.mean(), c.std())):
            s[k].append(val)
    return {k: np.array(v, np.float64) for k, v in s.items()}


def normalize(x, stats, mask):
    """Raw (C,X,Y,Z) or (B,C,X,Y,Z) float16/32/64, numpy or torch, mask (X,Y,Z) -> float32 z-score of clamp(x, lo, hi) inside mask; outside it every channel
    is its air value z(lo) = (lo - mean) / std, not 0 (0 is the head's mean: a 1-2 SD step and a spurious edge ring at the
    head boundary and at crop padding). One function for the train patch, whole-volume inference and the container.
    Upcast first, so f16 storage is the only rounding."""
    is_t = torch.is_tensor(x)
    x = torch.as_tensor(x).float()
    lo, hi, mean, std = (torch.as_tensor(np.asarray(stats[k]), dtype=torch.float32).reshape(-1, *[1] * np.ndim(mask))
                         for k in ("lo", "hi", "mean", "std"))
    z = (torch.where(torch.as_tensor(mask), x, lo).clamp(lo, hi) - mean) / std
    return z if is_t else z.numpy()


def _sha1(d):
    return hashlib.sha1(yaml.safe_dump(d, sort_keys=True).encode()).hexdigest()


def cfg_hash(cfg):
    """Base-cache hash: sorted-key yaml dump of cfg without `paths` (moving the roots must not invalidate a cache)
    and without `clahe` (tuning the opt-in CLAHE arm must not force a full base rebuild)."""
    return _sha1({k: v for k, v in cfg.items() if k not in ("paths", "clahe")})


def clahe_cfg_hash(cfg):
    """Sidecar hash = sha1(clahe section + base cfg_hash): changes with CLAHE params or with the base it was built on."""
    return _sha1({"clahe": cfg["clahe"], "base": cfg_hash(cfg)})


def build_case(case_dir, cfg, raw=None):
    """Raw case dir -> {image f16 (4,x,y,z), label u8 | None, mask bool, meta}, cropped to the head-mask bbox.
    `raw`: the load_raw(case_dir) result if the caller already holds it (the CLI reuses its float64 for CLAHE)."""
    img, seg, hdr = raw or load_raw(case_dir, cfg["modalities"])
    mask = head_mask(img, cfg["head_mask"]["dilate"])
    air, summ = np.empty((0, 4), np.int16), ""
    if seg is not None and (out := (seg > 0) & ~mask).any():
        d = ndi.distance_transform_edt(~mask)[out]
        if (d < 2).any():  # touches the mask: may be real tumour the mask truncated
            raise ValueError(f"{hdr['case_id']}: {int(out.sum())} label voxels outside the head mask, {int((d < 2).sum())} within 2 voxels of it")
        # >= 2 voxels clear of the head: stray annotation in air, whatever its signal. Clear it, keep it recoverable (ADR-001)
        air = np.c_[np.argwhere(out), seg[out]].astype(np.int16)  # rows [x, y, z, label], full RAS volume
        seg = np.where(out, np.uint8(0), seg)
        lo, hi = air[:, :3].min(0), air[:, :3].max(0)
        summ = " ".join([*(f"label{k}:{c}" for k, c in zip(*np.unique(air[:, 3], return_counts=True))),
                         f"ras_min[{','.join(map(str, lo))}] ras_max[{','.join(map(str, hi))}]",
                         f"dmin={d.min():.1f} maxsig={img[:, out].max():.1f}"])
    bbox = tuple((int(s.start), int(s.stop)) for s in ndi.find_objects(mask.astype(np.uint8))[0])
    sl = tuple(slice(*b) for b in bbox)
    img, mask = img[(slice(None), *sl)], mask[sl]
    seg = None if seg is None else np.ascontiguousarray(seg[sl])
    if img.max() >= 60000:
        raise ValueError(f"{hdr['case_id']}: max {img.max():.0f} >= 60000, float16 storage not safe")
    meta = dict(version=cfg["version"], layout=LAYOUT, **hdr, modalities=list(cfg["modalities"]), bbox=bbox,
                label_counts=None if seg is None else np.bincount(seg.ravel(), minlength=5).tolist(), air_labels=air, air_summary=summ,
                norm_stats=norm_stats(img, mask, cfg["norm"]["percentiles"]), cfg_hash=cfg_hash(cfg))
    return dict(image=torch.from_numpy(np.ascontiguousarray(img, np.float16)),
                label=None if seg is None else torch.from_numpy(seg),
                mask=torch.from_numpy(np.ascontiguousarray(mask)), meta=meta)


def clahe_channels(case, cfg, raw=None):
    """Case from build_case -> CLAHE sidecar dict (load_case format). `raw`: the same crop of the float64 raw (C,x,y,z), so
    CLAHE never sees float16-rounded input (that differs by up to 2e-2); default is the stored float16 image.
    Per cfg['clahe']['mods']: raw channel clipped to its
    [lo, hi] (the case's p0.5/p99.5) and rescaled to [0,1] (CLAHE's input domain, not the net input), zeroed outside the
    mask, 3D equalize_adapthist, zeroed outside again. Stats come from the float64 output; storage is float16 [0,1]."""
    c, meta, m = cfg["clahe"], case["meta"], case["mask"].numpy()
    out = []
    for mod in c["mods"]:
        i, st = meta["modalities"].index(mod), meta["norm_stats"]
        lo, hi = st["lo"][i], st["hi"][i]
        x = (np.clip((case["image"].numpy() if raw is None else raw)[i].astype(np.float64), lo, hi) - lo) / (hi - lo) * m
        out.append(equalize_adapthist(x, kernel_size=c["kernel_size"], clip_limit=c["clip_limit"], nbins=c["nbins"]) * m)
    y = np.stack(out)
    return dict(clahe=torch.from_numpy(y.astype(np.float16)), mods=list(c["mods"]), params=dict(c), bbox=meta["bbox"],
                version=meta["version"], layout=meta["layout"], stats=norm_stats(y, m, cfg["norm"]["percentiles"]), cfg_hash=clahe_cfg_hash(cfg))


def grad_mag(x, sigma=1.0):
    """(B,C,D,H,W) -> float32 gradient magnitude of the Gaussian-smoothed volume, same shape. Separable conv3d
    (Gaussian-derivative along one axis, Gaussian along the other two), radius ceil(3 sigma), replicate padding, depthwise.
    Always float32 with autocast off: runs on the GPU per patch/window, inside the model wrapper (ADR decisions 8, 14)."""
    r = math.ceil(3 * sigma)
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        t = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
        g = torch.exp(-t ** 2 / (2 * sigma ** 2))
        g = g / g.sum()
        d = t * g
        d = d / (t * d).sum()  # unit response to a ramp, also after the radius truncation

        def conv(v, k, ax):
            sh = [1, 1, 1, 1, 1]
            sh[2 + ax] = -1
            pad = [0] * 6
            pad[2 * (2 - ax):2 * (2 - ax) + 2] = [r, r]  # F.pad lists the last axis first
            return F.conv3d(F.pad(v, pad, mode="replicate"), k.view(sh).repeat(v.shape[1], 1, 1, 1, 1), groups=v.shape[1])

        sq = 0
        for a in range(3):
            y = x
            for b in range(3):
                y = conv(y, d if a == b else g, b)
            sq = sq + y ** 2
        return sq.sqrt()  # ponytail: sqrt'(0) = inf, fine because x is data (no backward); add an eps if the input ever needs grad


def to_native(arr, meta, restore_air=False):
    """Cache-space (bbox-shaped) array -> native grid (orig_shape, native order). Pastes the whole crop into zeros
    and inverts the orientation; the mask is not applied, so no predicted voxel inside the bbox is dropped.
    `restore_air=True` (cache label -> raw seg) writes the cleared air labels back first; predictions keep the default."""
    ax = meta["native_axcodes"]
    full = np.zeros(_reorient(np.empty(meta["orig_shape"], bool), ax, LAYOUT).shape, arr.dtype)
    full[tuple(slice(*b) for b in meta["bbox"])] = arr
    if restore_air:
        a = meta.get("air_labels", np.empty((0, 4), np.int16))  # cache files from before the key: nothing was cleared
        full[tuple(a[:, :3].T)] = a[:, 3]
    return _reorient(full, LAYOUT, ax)


def write_nifti(arr, meta, path):
    """uint8 NIfTI of a native-grid array, with the t1c affine."""
    nib.save(nib.Nifti1Image(np.asarray(arr, np.uint8), meta["affine_native"]), path)


def load_case(base_path, clahe_path=None, clahe_mods=None):
    """Base cache (+ CLAHE sidecar) -> dict(image f16 (4|6,...), label, mask, stats, meta). Raw f16: the caller
    normalises per patch / volume. Raises if sidecar version, layout, bbox, shape or base cfg hash differ from the base.
    `clahe_mods=None` appends every sidecar channel in sidecar order; a list appends only those, in that order
    (unknown mod -> ValueError). Stats rows follow the same selection."""
    b = torch.load(base_path, weights_only=False)  # our own cache files (numpy inside meta)
    meta, image, stats = b["meta"], b["image"], dict(b["meta"]["norm_stats"])
    if clahe_path is not None:
        c = torch.load(clahe_path, weights_only=False)
        if (c["version"], c["layout"]) != (meta["version"], meta["layout"]):
            raise ValueError(f"sidecar version/layout {c['version']} != base {meta['version']}")
        if tuple(map(tuple, c["bbox"])) != tuple(map(tuple, meta["bbox"])):
            raise ValueError(f"sidecar bbox {c['bbox']} != base {meta['bbox']}")
        if tuple(c["clahe"].shape[1:]) != tuple(image.shape[1:]):
            raise ValueError(f"sidecar shape {tuple(c['clahe'].shape)} != base {tuple(image.shape)}")
        if c["cfg_hash"] != _sha1({"clahe": c["params"], "base": meta["cfg_hash"]}):  # clahe_cfg_hash, from the files' own values
            raise ValueError("sidecar was built against a different base cfg than this base file")
        sel = list(range(len(c["mods"]))) if clahe_mods is None else [list(c["mods"]).index(m) for m in clahe_mods]
        image = torch.cat([image, torch.as_tensor(c["clahe"])[sel]])
        stats = {k: np.concatenate([stats[k], np.asarray(c["stats"][k])[sel]]) for k in stats}
    return dict(image=image, label=b["label"], mask=b["mask"], stats=stats, meta=meta)


# ---------------------------------------------------------------- build CLI
COLS = ["case_id", "split", "status", "crop_shape", "bbox", "mask_frac", *(f"max_{m}" for m in MODS),
        *(f"bgzero_{m}" for m in MODS), "label_counts", "label_air_dropped", "air_labels_summary", "seg_dtype", "roundtrip_ok", "src_md5", "out_md5", "out_md5_clahe",
        "version", "cfg_hash", "lib_versions", "git_hash", "sec_base", "sec_clahe", "peak_rss_mb"]


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _save_atomic(obj, path):
    """torch.save to <path>.tmp, then rename: a reader never sees a half-written cache file. Returns the file's md5."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return _md5(path)


def _fresh(path, version, want, base):
    """True iff `path` is a cache file with this version and cfg_hash (base: inside meta; sidecar: top level)."""
    try:
        d = torch.load(path, mmap=True, weights_only=False)  # mmap: reads the header/meta, not the tensors
        d = d["meta"] if base else d
        return d["version"] == version and d["cfg_hash"] == want
    except Exception:  # missing, truncated or foreign file: rebuild
        return False


def run_case(case_dir, split, cfg, out, clahe, stamp, force=False):
    """Build one case's base (+ CLAHE sidecar) files under `out`; returns its manifest row. Fresh files (same version and
    cfg_hash) are not rewritten unless `force`; if both are fresh the row is just {case_id, split}. Never raises: a failure
    is a row with status 'failed:<reason>' plus the traceback under 'tb'."""
    case_dir, out = Path(case_dir), Path(out)
    cid = case_dir.name
    row = dict(case_id=cid, split=split)
    bp, cp = out / "base" / f"{cid}.pt", out / "clahe" / f"{cid}.pt"
    need_b = force or not _fresh(bp, cfg["version"], cfg_hash(cfg), True)
    need_c = clahe and (force or need_b or not _fresh(cp, cfg["version"], clahe_cfg_hash(cfg), False))
    if not (need_b or need_c):
        return row
    try:
        t0 = time.perf_counter()
        raw = load_raw(case_dir, cfg["modalities"])
        case = build_case(case_dir, cfg, raw)
        if split == "train" and case["label"] is None:  # load_raw treats a missing seg as a val case; a train case must have one
            raise ValueError(f"{cid}: train case has no seg file")
        meta, mask, img = case["meta"], case["mask"].numpy(), case["image"].numpy()
        raw64 = raw[0][(slice(None), *(slice(*b) for b in meta["bbox"]))]  # the float64 the f16 image was rounded from
        bg = ~mask
        zero = (img[:, bg] == 0).mean(1) if bg.any() else np.full(len(img), np.nan)  # exact-zero share of the air inside the crop
        row.update(crop_shape=json.dumps(list(mask.shape)), bbox=json.dumps(meta["bbox"]), mask_frac=round(float(mask.mean()), 4),
                   **{f"max_{m}": float(x.max()) for m, x in zip(meta["modalities"], raw64)},
                   **{f"bgzero_{m}": round(float(z), 4) for m, z in zip(meta["modalities"], zero)},
                   label_air_dropped=len(meta["air_labels"]), air_labels_summary=meta["air_summary"],
                   src_md5=json.dumps(meta["src_md5"]), version=meta["version"], cfg_hash=meta["cfg_hash"])
        if case["label"] is None:  # validation case
            row.update(label_counts="", seg_dtype="", roundtrip_ok="")
        else:  # checked against the seg as it sits on disk, before anything is written
            px = nib.load(case_dir / f"{cid}-seg.nii.gz")
            disk = np.asarray(px.dataobj)
            lab = case["label"].numpy()
            want, got, air = (np.bincount(a.ravel().astype(np.int64), minlength=5) for a in (disk, lab, meta["air_labels"][:, 3]))
            if not np.array_equal(want[1:], got[1:] + air[1:]):  # classes 1-4; class 0 differs by the cropped-away air, by design
                raise ValueError(f"label counts (classes 1-4) raw {want[1:].tolist()} != cache {got[1:].tolist()} + air {air[1:].tolist()}")
            if not np.array_equal(to_native(lab, meta, restore_air=True), disk):
                raise ValueError("roundtrip: to_native(cache label, restore_air) != raw seg")
            row.update(label_counts=json.dumps(got.tolist()), seg_dtype=px.get_data_dtype().name, roundtrip_ok=True)
        row["out_md5"] = _save_atomic(case, bp) if need_b else _md5(bp)
        row["sec_base"] = round(time.perf_counter() - t0, 2)
        if clahe:
            t0 = time.perf_counter()
            row["out_md5_clahe"] = _save_atomic(clahe_channels(case, cfg, raw64), cp) if need_c else _md5(cp)
            row["sec_clahe"] = round(time.perf_counter() - t0, 2) if need_c else ""
        row.update(stamp, status="ok", peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
    except Exception as e:
        row = dict(case_id=cid, split=split, status=f"failed:{type(e).__name__}: {' '.join(str(e).split())}",
                   tb=traceback.format_exc())
    return row


def _log(out, msg):
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with open(out / "build.log", "a") as f:
        f.write(line + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the cache v2 base files + CLAHE sidecars for one split.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", choices=("train", "val"), required=True)
    ap.add_argument("--ids", nargs="+", help="only these case ids")
    ap.add_argument("--no-clahe", action="store_true", help="base files only")
    ap.add_argument("--workers", type=int, default=6, help="~800 MB peak RSS each")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    root, out = Path(cfg["paths"][f"{a.split}_root"]), Path(cfg["paths"]["out_root"])
    cases = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("BraTS-PED-"))
    if a.ids and (bad := set(a.ids) - {d.name for d in cases}):
        ap.error(f"ids not found in {root}: {sorted(bad)}")
    cases = [d for d in cases if not a.ids or d.name in a.ids]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ".build.lock", "w") as lock:  # flock held for the whole run (the manifest merge assumes one writer)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"another build is running on {out} ({lock.name} is locked); wait for it to finish")
        return _build(a, cfg, cases, out)


def _build(a, cfg, cases, out):
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True)
    stamp = dict(lib_versions=" ".join(f"{p}={md.version(p)}" for p in ("numpy", "scipy", "scikit-image", "nibabel", "torch")),
                 git_hash=git.stdout.strip())
    mp = out / "manifest.csv"
    rows = {}
    if mp.exists():
        with open(mp, newline="") as f:
            rows = {r["case_id"]: r for r in csv.DictReader(f)}
    # the manifest decides what is skipped: only a complete ok row (sidecar md5 recorded unless --no-clahe) AND fresh files
    # skip a case; anything else is rebuilt (atomic overwrite), so a file written by a worker whose row was lost heals
    redo = {d.name for d in cases if rows.get(d.name, {}).get("status") != "ok" or not (a.no_clahe or rows[d.name].get("out_md5_clahe"))}
    _log(out, f"build {a.split}: {len(cases)} cases, {a.workers} workers, clahe={not a.no_clahe}, cfg_hash {cfg_hash(cfg)[:8]}")
    n_bad = 0
    # spawn, not fork: this process has torch loaded (threads), and fork-after-threads can deadlock
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=torch.set_num_threads, initargs=(1,)) as ex:
        futs = {ex.submit(run_case, d, a.split, cfg, out, not a.no_clahe, stamp, d.name in redo): d.name for d in cases}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # ponytail: a killed worker (OOM) breaks the whole pool, so every pending case lands here; rerun resumes
                r = dict(case_id=futs[f], split=a.split, status=f"failed:{type(e).__name__}: {e}", tb=traceback.format_exc())
            tb, cid = r.pop("tb", None), r["case_id"]
            if tb:
                n_bad += 1
                _log(out, f"{cid} {r['status']}\n{tb}")
            else:
                _log(out, f"{cid} " + (f"{r['status']} base {r['sec_base']}s clahe {r.get('sec_clahe', '-')}s rss {r['peak_rss_mb']}MB"
                                       + (f" air {r['label_air_dropped']}" if r["label_air_dropped"] else "")
                                       if "status" in r else "skipped (fresh)"))
            # a built or failed row replaces the old one; a skipped row (no status) only refreshes it
            rows[cid] = r if "status" in r else {"status": "skipped", **rows.get(cid, {}), **r}
            tmp = mp.with_name(mp.name + ".tmp")
            with open(tmp, "w", newline="") as fh:
                w = csv.DictWriter(fh, COLS, restval="")
                w.writeheader()
                w.writerows(rows[k] for k in sorted(rows))
            os.replace(tmp, mp)
    _log(out, f"done: {len(cases)} cases, {n_bad} failed")
    return int(n_bad > 0)


if __name__ == "__main__":
    sys.exit(main())
