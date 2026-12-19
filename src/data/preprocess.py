"""Cache v2 build + native inverse (ADR-001). Raw BraTS NIfTI -> RAS float16 cache; to_native maps back."""
import hashlib
import math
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
    """Raw (C,...) float16/32/64, numpy or torch -> float32 z-score inside mask, 0 outside. One function for the
    train patch, whole-volume inference and the container. Upcast first, so f16 storage is the only rounding."""
    is_t = torch.is_tensor(x)
    x = torch.as_tensor(x).float()
    lo, hi, mean, std = (torch.as_tensor(np.asarray(stats[k]), dtype=torch.float32).reshape(-1, *[1] * (x.ndim - 1))
                         for k in ("lo", "hi", "mean", "std"))
    z = (x.clamp(lo, hi) - mean) / std * torch.as_tensor(mask)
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


def build_case(case_dir, cfg):
    """Raw case dir -> {image f16 (4,x,y,z), label u8 | None, mask bool, meta}, cropped to the head-mask bbox."""
    img, seg, hdr = load_raw(case_dir, cfg["modalities"])
    mask = head_mask(img, cfg["head_mask"]["dilate"])
    if seg is not None and (n := int((seg[~mask] > 0).sum())):
        raise ValueError(f"{hdr['case_id']}: {n} label voxels outside the head mask")
    bbox = tuple((int(s.start), int(s.stop)) for s in ndi.find_objects(mask.astype(np.uint8))[0])
    sl = tuple(slice(*b) for b in bbox)
    img, mask = img[(slice(None), *sl)], mask[sl]
    seg = None if seg is None else np.ascontiguousarray(seg[sl])
    if img.max() >= 60000:
        raise ValueError(f"{hdr['case_id']}: max {img.max():.0f} >= 60000, float16 storage not safe")
    meta = dict(version=cfg["version"], layout=LAYOUT, **hdr, modalities=list(cfg["modalities"]), bbox=bbox,
                label_counts=None if seg is None else np.bincount(seg.ravel(), minlength=5).tolist(),
                norm_stats=norm_stats(img, mask, cfg["norm"]["percentiles"]), cfg_hash=cfg_hash(cfg))
    return dict(image=torch.from_numpy(np.ascontiguousarray(img, np.float16)),
                label=None if seg is None else torch.from_numpy(seg),
                mask=torch.from_numpy(np.ascontiguousarray(mask)), meta=meta)


def clahe_channels(case, cfg):
    """Case from build_case -> CLAHE sidecar dict (load_case format). Per cfg['clahe']['mods']: raw channel clipped to its
    [lo, hi] (the case's p0.5/p99.5) and rescaled to [0,1] (CLAHE's input domain, not the net input), zeroed outside the
    mask, 3D equalize_adapthist, zeroed outside again. Stats come from the float64 output; storage is float16 [0,1]."""
    c, meta, m = cfg["clahe"], case["meta"], case["mask"].numpy()
    out = []
    for mod in c["mods"]:
        i, st = meta["modalities"].index(mod), meta["norm_stats"]
        lo, hi = st["lo"][i], st["hi"][i]
        x = (np.clip(case["image"][i].numpy().astype(np.float64), lo, hi) - lo) / (hi - lo) * m
        out.append(equalize_adapthist(x, kernel_size=c["kernel_size"], clip_limit=c["clip_limit"], nbins=c["nbins"]) * m)
    y = np.stack(out)
    return dict(clahe=torch.from_numpy(y.astype(np.float16)), mods=list(c["mods"]), params=dict(c), bbox=meta["bbox"],
                version=meta["version"], stats=norm_stats(y, m, cfg["norm"]["percentiles"]), cfg_hash=clahe_cfg_hash(cfg))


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


def to_native(arr, meta):
    """Cache-space (bbox-shaped) array -> native grid (orig_shape, native order). Pastes the whole crop into zeros
    and inverts the orientation; the mask is not applied, so no predicted voxel inside the bbox is dropped."""
    ax = meta["native_axcodes"]
    full = np.zeros(_reorient(np.empty(meta["orig_shape"], bool), ax, LAYOUT).shape, arr.dtype)
    full[tuple(slice(*b) for b in meta["bbox"])] = arr
    return _reorient(full, LAYOUT, ax)


def write_nifti(arr, meta, path):
    """uint8 NIfTI of a native-grid array, with the t1c affine."""
    nib.save(nib.Nifti1Image(np.asarray(arr, np.uint8), meta["affine_native"]), path)


def load_case(base_path, clahe_path=None):
    """Base cache (+ CLAHE sidecar) -> dict(image f16 (4|6,...), label, mask, stats, meta). Raw f16: the caller
    normalises per patch / volume. Raises if sidecar version, layout, bbox or shape differ from the base."""
    b = torch.load(base_path, weights_only=False)  # our own cache files (numpy inside meta)
    meta, image, stats = b["meta"], b["image"], dict(b["meta"]["norm_stats"])
    if clahe_path is not None:
        c = torch.load(clahe_path, weights_only=False)
        # ponytail: sidecar format (Task 2) has no layout key, so layout is only checked if present
        if (c["version"], c.get("layout", LAYOUT)) != (meta["version"], meta["layout"]):
            raise ValueError(f"sidecar version/layout {c['version']} != base {meta['version']}")
        if tuple(map(tuple, c["bbox"])) != tuple(map(tuple, meta["bbox"])):
            raise ValueError(f"sidecar bbox {c['bbox']} != base {meta['bbox']}")
        if tuple(c["clahe"].shape[1:]) != tuple(image.shape[1:]):
            raise ValueError(f"sidecar shape {tuple(c['clahe'].shape)} != base {tuple(image.shape)}")
        image = torch.cat([image, torch.as_tensor(c["clahe"])])
        stats = {k: np.concatenate([stats[k], c["stats"][k]]) for k in stats}
    return dict(image=image, label=b["label"], mask=b["mask"], stats=stats, meta=meta)
