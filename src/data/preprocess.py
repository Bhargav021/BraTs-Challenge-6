"""Cache v2 build + native inverse (ADR-001). Raw BraTS NIfTI -> RAS float16 cache; to_native maps back."""
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import yaml
from nibabel import orientations as ori
from scipy import ndimage as ndi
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
