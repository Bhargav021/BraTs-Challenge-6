"""Contrast stretch on all patients (CARD.md). Run from the repo root: python experiments/t2_stretch/stretch.py [case_id ...]"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def stretch_t2(x, tumour, net, factor=1.5):
    """x (4, D, H, W): T2W (channel 3) pushed away from the NET median, inside the tumour only."""
    if not net.any():
        return x
    out = x.clone()
    med = x[3][net].median()
    out[3][tumour] = (med + factor * (x[3][tumour] - med)).clamp(max=x[3].max())
    return out


def rename(logp, raw, diff):
    """logp (5, N), raw (N,), diff (4, tumour voxels): new names for the voxels P0 calls tumour (raw > 0)."""
    new = raw.copy()
    new[raw > 0] = (logp[1:, raw > 0] + diff).argmax(0) + 1
    return new


def window(tumour, size=128):
    """One size^3 window centred on the tumour, kept inside the scan."""
    assert min(tumour.shape) >= size, f"scan {tuple(tumour.shape)} is smaller than the {size} window"
    centre = torch.nonzero(tumour).float().mean(0).round().int().tolist()
    return tuple(slice(lo, lo + size) for lo in (min(max(0, a - size // 2), n - size) for a, n in zip(centre, tumour.shape)))


def in_tumour(win, tumour, sl):
    """(4, window) values at the tumour voxels, in flat-index order (= ix[raw > 0]); 0 for voxels outside the window."""
    full = torch.zeros((4, *tumour.shape))
    full[(slice(None), *sl)] = win
    return full[:, tumour]


def main(only):
    """Both network passes per patient; saves log-softmax(stretched) - log-softmax(unstretched), classes 1-4, at P0's tumour voxels."""
    import time
    sys.path.insert(0, str(HERE.parent / "naming_diag"))
    from c_full import L  # the 259 patients as (fold, id); importing it also loads Bratsv18
    from src.infer import B, _save
    from src.data.preprocess import load_case, normalize
    B.apply_recipe("b0")
    torch.set_num_threads(3)  # Bratsv18 sets 1 on import
    (HERE / "delta").mkdir(exist_ok=True)
    todo = [(k, c) for k, c in L if (not only or c in only) and not (HERE / f"delta/{c}.npz").exists()]
    fold = None
    for n, (k, cid) in enumerate(todo, 1):
        t = time.time()
        z = np.load(f"experiments/probes3/runs/P0F{k}/maps/{cid}.npz")
        raw, d = np.zeros(int(np.prod(z["shape"])), np.uint8), np.zeros((4, 0), np.float16)
        raw[z["ix"]] = z["raw"]
        raw = torch.from_numpy(raw.reshape(tuple(z["shape"])))
        if (raw > 0).any():
            if k != fold:
                ck = torch.load(f"experiments/probes3/runs/P0F{k}/snapshots/ep072.pt", map_location="cpu", weights_only=False)
                B.apply_input_spec(ck["flags"]["input"], None)
                model, fold = B.build_model(), k
                model.load_state_dict(ck["model"], strict=True)
                model.eval()
            cs = load_case(f"/home/bhargav/BraTS2025/cache_v2/base/{cid}.pt")
            x = normalize(cs["image"], cs["stats"], cs["mask"]).float()
            sl = window(raw > 0)
            with torch.inference_mode():
                a, b = (model(v[(..., *sl)][None])[1][0].log_softmax(0)[1:] for v in (x, stretch_t2(x, raw > 0, raw == 2)))
                d = in_tumour(b - a, raw > 0, sl).numpy().astype(np.float16)
        _save(HERE / f"delta/{cid}.npz", {"d": d})
        print(f"{n}/{len(todo)} {cid} {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main(set(sys.argv[1:]))
