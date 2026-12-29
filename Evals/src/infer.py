"""Write per-case predictions for the official scorer (src/metrics/evaluate.py).

    python -m src.infer --ckpt P --splits S --data-dir D --out-dir O [--device cpu|cuda] [--no-gate] [--limit N]
    python -m src.infer --labels-only --split train|val|all --splits S --data-dir D --out-dir O

Reuses the training script's model, normalization and sliding-window inference
(codebase/Bratsv18.py) so evaluation sees exactly what training validated. TTA only with --tta.
Per case: O/<id>.npz {pred_raw, pred_post, gt (uint8, (D,H,W)), spacing, spacing_default,
soft_mean_in_gt[4], soft_max[4], probs (float16, only with --save-probs)}; plus O/meta.json. --save-maps adds O/../maps/<id>.npz. Failed cases are recorded, never dropped.
"""
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "codebase" / "Bratsv18.py"
sys.path.insert(0, str(SCRIPT.parent))
import Bratsv18 as B  # noqa: E402
from src.data import preprocess as pp  # noqa: E402

_CONN26 = np.ones((3, 3, 3), bool)
TRAIN_HW = (240, 155)  # (H, W) of the training cache layout (C, D, H, W)


def _ids(splits: Path, split: str) -> list:
    s = json.loads(Path(splits).read_text())
    return {"train": s["train_ids"], "val": s["val_ids"], "all": s["train_ids"] + s["val_ids"]}[split]


def _git_sha() -> "str | None":
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def _label_audit(lab: np.ndarray) -> dict:
    out = {"voxels": [int((lab == c).sum()) for c in range(1, 5)], "comp_sizes": {}}
    for c in range(1, 5):
        cl, n = ndimage.label(lab == c, _CONN26)
        out["comp_sizes"][str(c)] = sorted(np.bincount(cl.ravel())[1:].tolist(), reverse=True) if n else []
    return out


class MirrorTTA(torch.nn.Module):
    """Mean softmax over the 8 mirror combinations, returned as (wt, log-probabilities): logits_to_probs gives it back."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        wt, p = 0, 0
        for dims in (c for n in range(4) for c in itertools.combinations((2, 3, 4), n)):
            w, c = self.model(torch.flip(x, dims))
            wt, p = wt + w.flip(dims).float() / 8, p + torch.softmax(c.float(), 1).flip(dims) / 8
        return wt, p.clamp_min(1e-12).log()


def ablate(img, lbl, head, what):
    """G3 input ablation. A modality name: that channel becomes its in-head mean. ctx<k>: everything outside the GT
    tumour box grown by k voxels becomes the channel's in-head mean (inside the head only, so the head shape stays)."""
    img = img.clone()
    mean = torch.stack([c[head].mean() for c in img])
    if what in pp.MODS:
        c = pp.MODS.index(what)
        img[c][head] = mean[c]
    elif what.startswith("ctx"):
        k, nz = int(what[3:]), torch.nonzero(lbl > 0)
        drop = head.clone()
        if len(nz):
            drop[tuple(slice(max(0, int(a) - k), int(b) + k + 1) for a, b in zip(nz.min(0).values, nz.max(0).values))] = False
        for c in range(len(img)):
            img[c][drop] = mean[c]
    else:
        raise ValueError(f"unknown ablation {what!r}")
    return img


def _predict_case(model, path: Path, device, nifti_dir: "str | Path | None" = None,
                  save_probs: bool = False, ablation: "str | None" = None) -> "tuple[dict | None, dict | None]":
    img, lbl, spacing, case_meta = B.load_volume(str(path))
    if case_meta is None:
        # Training cache (InputScans_Final) is (D, 240, 155) with D cropped per case. Kaggle
        # brats-dataset is (155, 240, 240): permuted + flipped, scored 2026-12-17 as garbage.
        if tuple(lbl.shape[1:]) != TRAIN_HW or img.shape[1:] != lbl.shape:
            raise ValueError(f"image {tuple(img.shape)} / label {tuple(lbl.shape)} "
                             f"is not the training layout (C, D, {TRAIN_HW[0]}, {TRAIN_HW[1]}) / (D, {TRAIN_HW[0]}, {TRAIN_HW[1]})")
    if lbl is None and nifti_dir is None:
        raise ValueError(f"{Path(path).name}: no label and no --nifti-dir")
    if ablation:
        img = ablate(img, lbl, torch.load(path, map_location="cpu", weights_only=False, mmap=True)["mask"].bool(), ablation)
    pm = B.sliding_window_inference(model, img, patch_size=B.PATCH_SIZE, overlap=B.HD95_SLIDING_OVERLAP,
                                    device=device, use_tta=False)  # (5, D, H, W) probs
    del img
    post, _ = B.postprocess(pm.unsqueeze(0), already_probs=True)
    pred_post = post[0].numpy().astype(np.uint8)
    if nifti_dir is not None and case_meta is not None:
        pp.write_nifti(pp.to_native(pred_post, case_meta), case_meta, Path(nifti_dir) / f"{Path(path).stem}.nii.gz")
    if lbl is None:
        return None, case_meta
    gt = lbl.numpy().astype(np.uint8)  # (D, H, W); labels are 0..4
    p = pm.numpy()
    presence = {}
    if getattr(model, "pres", None) is not None:   # P probe: one patch centred on the predicted tumour, as trained
        img = B.load_volume(str(path))[0]
        x = B.centre_patch(img, torch.from_numpy(pred_post > 0), B.PATCH_SIZE)
        presence = {"presence": torch.sigmoid(model.presence(x[None].float().to(device))).cpu().numpy()[0]}
    soft_mean = [float(p[c][gt == c].mean()) if (gt == c).any() else np.nan for c in range(1, 5)]
    return {
        "pred_raw": p.argmax(0).astype(np.uint8), "pred_post": pred_post,
        "gt": gt, "spacing": np.asarray(spacing, np.float32),
        "spacing_default": np.bool_(spacing is B.DEFAULT_VOXEL_SPACING),
        "soft_mean_in_gt": np.asarray(soft_mean, np.float32),
        "soft_max": np.asarray([p[c].max() for c in range(1, 5)], np.float32),
        **presence, **({"probs": p.astype(np.float16)} if save_probs else {}),
    }, case_meta


def _save(path: Path, arrays: dict) -> None:
    """Never leave a truncated npz for the scorer to glob."""
    tmp = path.with_name(f".{path.stem}.tmp.npz")
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _reduced(z: dict) -> dict:
    """Softmax and labels of the voxels that are not confident background; every other voxel is 0 in raw, post and gt."""
    p = z["probs"]
    ix = np.flatnonzero((p[0] < 0.99) | (z["gt"] > 0) | (z["pred_post"] > 0))
    return {"ix": ix.astype(np.int32), "shape": np.array(p.shape[1:]), "p": p.reshape(5, -1)[:, ix], "gt": z["gt"].flat[ix],
            "raw": z["pred_raw"].flat[ix], "post": z["pred_post"].flat[ix], "spacing": z["spacing"]}


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--no-gate", action="store_true", help="argmax ungated CLS softmax (WT_CONDITIONAL_GATING=False)")
    ap.add_argument("--limit", type=int, help="first N cases only (timing probe)")
    ap.add_argument("--labels-only", action="store_true", help="write label_audit.json, no model")
    ap.add_argument("--split", default="val", choices=("train", "val", "all"))
    ap.add_argument("--clahe-dir", default=None)
    ap.add_argument("--nifti-dir", default=None)
    ap.add_argument("--save-probs", action="store_true", help="also store softmax (5, D, H, W) float16 in each npz")
    ap.add_argument("--save-maps", action="store_true", help="also write compact softmax files to <out-dir>/../maps")
    ap.add_argument("--shard", default=None, help="i/n: every n-th case from case i (0-based); writes meta_shard<i>.json")
    ap.add_argument("--tta", action="store_true", help="8-flip mirror TTA")
    ap.add_argument("--ablate", default=None, help="G3: t1c|t1n|t2f|t2w (in-head mean) or ctx<k> (GT tumour box grown by k)")
    a = ap.parse_args(argv)
    if not a.labels_only and not a.ckpt:
        ap.error("--ckpt is required unless --labels-only")
    shard, n_shards = map(int, (a.shard or "0/1").split("/"))
    if not 0 <= shard < n_shards:
        ap.error(f"--shard {a.shard}: need 0 <= i < n")
    out, data = Path(a.out_dir), Path(a.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_path, maps = out / (f"meta_shard{shard}.json" if a.shard else "meta.json"), out.parent / "maps"
    if a.save_maps:
        maps.mkdir(exist_ok=True)
    ids = _ids(a.splits, a.split)[: a.limit][shard::n_shards]

    if a.labels_only:
        audit = {}
        for i, f in enumerate(ids, 1):
            p = data / (f if f.endswith(".pt") else f + ".pt")
            try:
                audit[Path(f).stem] = _label_audit(torch.load(p, map_location="cpu", weights_only=False)["label"].numpy())
                print(f"[labels] {i}/{len(ids)} {f}", flush=True)
            except Exception as e:  # recorded in label_audit.json, never dropped
                audit[Path(f).stem] = {"error": f"{type(e).__name__}: {e}"}
                print(f"[labels] {i}/{len(ids)} {f} FAILED {type(e).__name__}: {e}", flush=True)
        (out / "label_audit.json").write_text(json.dumps(audit))
        return 0

    device = torch.device(a.device)
    # own checkpoints only (weights_only=False runs pickle). CPU first: resume ckpts can be ~17 GB.
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    spec = (ck.get("flags") or {}).get("input", B.V1_SPEC)
    B.apply_input_spec(spec, a.clahe_dir)
    B.apply_recipe((ck.get("flags") or {}).get("recipe", "v18"))   # b0 builds PlainUNet and never gates
    B.apply_arch((ck.get("flags") or {}).get("arch", "plain"))
    B.PRESENCE_HEAD = bool((ck.get("flags") or {}).get("presence", False))
    model = B.build_model()
    sd = ck.get("model") or ck.get("model_state_dict") or ck  # best ckpt / resume ckpt / bare state_dict
    model.load_state_dict(sd, strict=True)  # architecture drift aborts the run
    model.to(device).eval()
    if a.tta:
        model = MirrorTTA(model).eval()
    ck_epoch, ck_score, ck_def = ck.get("epoch"), ck.get("combined_score"), ck.get("score_def", "pre_d016")
    del ck
    if a.nifti_dir:
        Path(a.nifti_dir).mkdir(parents=True, exist_ok=True)
    meta = {"ckpt": str(a.ckpt), "ckpt_epoch": ck_epoch, "ckpt_combined_score": ck_score,
            "ckpt_score_def": ck_def,
            "postprocess": {"recipe": B.RECIPE, "wt_min": B.PP_WT_MIN if B.RECIPE == "b0" else B.MIN_COMPONENT_VOXELS,
                            "comp_min": {str(k): v for k, v in B.PP_COMP_MIN.items()},
                            "vol_min": {str(k): v for k, v in B.PP_VOL_MIN.items()}} if B.RECIPE == "b0" else
                           {"recipe": B.RECIPE, "wt_min": B.MIN_COMPONENT_VOXELS},
            "input_spec": spec,
            "git_sha": _git_sha(), "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
            "recipe": B.RECIPE, "gate": "none" if (a.no_gate or not B.WT_CONDITIONAL_GATING) else "wt", "tta": a.tta, "ablation": a.ablate, "device": a.device, "split": a.split,
            "n_total": len(ids), "n_ok": 0, "unlabeled": [], "failed": [], "sec_per_case": None}
    gate_before = B.WT_CONDITIONAL_GATING
    B.WT_CONDITIONAL_GATING = gate_before and not a.no_gate
    secs = []
    try:
        for i, f in enumerate(ids, 1):
            t0 = time.perf_counter()
            p = data / (f if f.endswith(".pt") else f + ".pt")
            dst, dst_map = out / f"{Path(f).stem}.npz", maps / f"{Path(f).stem}.npz"
            try:
                with torch.no_grad():
                    npz_dict, _ = _predict_case(model, p, device, nifti_dir=a.nifti_dir, save_probs=a.save_probs or a.save_maps, ablation=a.ablate)
                if npz_dict is not None:
                    if a.save_maps:
                        _save(dst_map, _reduced(npz_dict))
                        if not a.save_probs:
                            del npz_dict["probs"]
                    _save(dst, npz_dict)
                    meta["n_ok"] += 1
                else:
                    meta["unlabeled"].append(Path(f).stem)
                secs.append(time.perf_counter() - t0)
                print(f"[infer] {i}/{len(ids)} {Path(f).stem} {secs[-1]:.1f}s", flush=True)
            except Exception as e:  # recorded in meta.json, surfaced as n_failed by the scorer
                meta["failed"].append({"id": Path(f).stem, "error": f"{type(e).__name__}: {e}"})
                print(f"[infer] {i}/{len(ids)} {Path(f).stem} FAILED {type(e).__name__}: {e}", flush=True)
                dst.unlink(missing_ok=True)  # stale npz from an earlier run must not be scored
                if a.save_maps:
                    dst_map.unlink(missing_ok=True)
            meta["sec_per_case"] = float(np.mean(secs)) if secs else None
            meta_path.write_text(json.dumps(meta, indent=1, default=float))  # survives a kill mid-run
    finally:
        B.WT_CONDITIONAL_GATING = gate_before
    meta_path.write_text(json.dumps(meta, indent=1, default=float))
    print(f"[infer] ok={meta['n_ok']} unlabeled={len(meta['unlabeled'])} failed={len(meta['failed'])} sec/case={meta['sec_per_case']}", flush=True)
    return 0 if (meta["n_ok"] or meta["unlabeled"] or not ids) else 1  # every case failing = systemic problem


if __name__ == "__main__":
    raise SystemExit(main())
