"""G1/G2 feature dump: one 128^3 patch per case centred on the predicted tumour, through the frozen B0 snapshot.

usage: python -m src.probe_features --ckpt P --splits S --data-dir D --split train|val --preds <infer npz dir> --out-dir O
Per case O/<id>.npz: pooled (bottleneck means), present (ET, CC, ED > 10 GT voxels), gt_vox/pred_vox (per label, D-019
post-processing), vox_label, vox_logit (5 classes), vox_raw (4 intensities, their 3^3 and 9^3 means), vox_dec0.. (decoder stages, deepest first).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.infer import B, _ids
from src.pp_tune import CURRENT, apply_rule


@torch.no_grad()
def case_features(model, img, gt, pred, device, per_class=100):
    m = torch.from_numpy(np.asarray(pred) > 0)
    x = B.centre_patch(img.float(), m, B.PATCH_SIZE)[None].to(device)
    lab = B.centre_patch(torch.from_numpy(gt.astype(np.int64))[None], m, B.PATCH_SIZE)[0]
    g = torch.Generator().manual_seed(0)
    idx = torch.cat([(v := torch.nonzero(lab == c))[torch.randperm(len(v), generator=g)[:per_class]] for c in range(1, 5)])
    feats, hooks = [], [d.register_forward_hook(lambda _m, _i, o: feats.append(o)) for d in model.dec]
    bott = []
    hooks.append(model.enc[-1].register_forward_hook(lambda _m, _i, o: bott.append(o)))
    try:
        logits = model(x)[1]
    finally:
        for h in hooks:
            h.remove()
    raw = torch.cat([x, F.avg_pool3d(x, 3, 1, 1), F.avg_pool3d(x, 9, 1, 4)], 1)

    def at(t):   # the feature cell that holds each sampled voxel
        k = B.PATCH_SIZE[0] // t.shape[2]
        z, y, w = (idx // k).to(t.device).unbind(1)
        return t[0][:, z, y, w].T.float().cpu().numpy().astype(np.float16)

    count = lambda a: np.bincount(np.asarray(a).ravel().astype(np.int64), minlength=5)  # noqa: E731
    n = count(gt)
    return {"pooled": bott[0].float().mean((2, 3, 4))[0].cpu().numpy(), "present": (n[[1, 3, 4]] > B.PRESENCE_MIN_VOX).astype(np.float32),
            "gt_vox": n, "pred_vox": count(pred), "vox_label": lab[tuple(idx.T)].numpy().astype(np.uint8), "vox_raw": at(raw),
            "vox_logit": at(logits), **{f"vox_dec{i}": at(f) for i, f in enumerate(feats)}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("ckpt", "splits", "data-dir", "preds", "out-dir"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--split", choices=("train", "val"), required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    B.apply_input_spec(ck["flags"]["input"], None)
    B.apply_recipe(ck["flags"]["recipe"])
    model = B.build_model()
    model.load_state_dict(ck["model"], strict=True)
    model.to(a.device).eval()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = [Path(i).stem if i.endswith(".pt") else i for i in _ids(a.splits, a.split)][: a.limit]
    for n, i in enumerate(ids, 1):   # any failure stops the dump: a partial feature set must not be analysed
        img, lbl, *_ = B.load_volume(str(Path(a.data_dir) / f"{i}.pt"))
        pred = apply_rule(np.load(Path(a.preds) / f"{i}.npz")["pred_raw"], CURRENT)
        np.savez_compressed(out / f"{i}.npz", **case_features(model, img, lbl.numpy(), pred, torch.device(a.device)))
        print(f"[features] {n}/{len(ids)} {i}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
