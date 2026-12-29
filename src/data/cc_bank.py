"""Option C (PROBE-PROTOCOL-2.md): move cysts between patients. A bank entry is the largest CC component of a TRAIN case, stored
as its contrast to the median NET of its own tumour, so a paste keeps the cyst's T2-bright / T1-dark look relative to the
tumour that receives it. Idea after CarveMix (arXiv 2108.06883), restricted to NET voxels: tumour outline, ET and ED stay.

build: python -m src.data.cc_bank --splits configs/splits.json --data-dir ../cache_v2/base --out <cc_bank.pt>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NET, CC = 2, 3
MIN_VOX, MAX_EDGE, TRIES = 200, 64, 10    # smallest donor cyst, largest box edge, paste positions tried
MIN_PASTE = 32                           # fewer converted voxels than this: leave the patch alone


def entry(cid, img, lbl):
    """{id, mask, contrast (4, box)} of the largest CC component, or None (no cyst of MIN_VOX voxels, too large, no NET)."""
    from scipy import ndimage
    comp, n = ndimage.label((lbl == CC).numpy(), np.ones((3, 3, 3)))
    if not n or not (lbl == NET).any():
        return None
    size = np.bincount(comp.ravel())[1:]
    k = int(size.argmax()) + 1
    box = ndimage.find_objects(comp)[k - 1]
    if size[k - 1] < MIN_VOX or max(s.stop - s.start for s in box) > MAX_EDGE:
        return None
    ref = img[:, lbl == NET].float().median(1).values
    return {"id": cid, "mask": torch.from_numpy(comp[box] == k), "contrast": (img[(slice(None), *box)].float() - ref[:, None, None, None])}


def transplant(img, lbl, donor):
    """Paste the donor cyst (random flips) into NET of a normalised patch (4 modalities, then the head mask). Of TRIES random NET
    positions the one that converts most voxels wins. Returns new tensors, or the inputs when there is no room."""
    dims = [d for d in range(3) if torch.rand(1) < 0.5]
    mask, con = donor["mask"].flip(dims), donor["contrast"].float().flip([d + 1 for d in dims])
    net = torch.nonzero(lbl == NET)
    if not len(net):
        return img, lbl
    best, n_best = None, 0
    for c in net[torch.randint(0, len(net), (TRIES,))].tolist():
        lo = [ci - m // 2 for ci, m in zip(c, mask.shape)]
        a = tuple(slice(max(0, i), min(i + m, n)) for i, m, n in zip(lo, mask.shape, lbl.shape))
        b = tuple(slice(s.start - i, s.stop - i) for s, i in zip(a, lo))
        hit = mask[b] & (lbl[a] == NET)
        if (n := int(hit.sum())) > n_best:
            best, n_best = (a, b, hit), n
    if n_best < MIN_PASTE:
        return img, lbl
    a, b, hit = best
    ref = img[:4, lbl == NET].median(1).values[:, None, None, None]
    w = F.avg_pool3d(hit[None, None].float(), 3, 1, 1)[0, 0] * hit       # 1 inside, fading at the rim
    img, lbl, box = img.clone(), lbl.clone(), (slice(0, 4), *a)
    img[box] = img[box] * (1 - w) + (con[(slice(None), *b)] + ref).to(img.dtype) * w
    lbl[a] = torch.where(hit, CC, lbl[a])
    return img, lbl


def main(argv=None):
    from src.data.preprocess import load_case, normalize
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("splits", "data-dir", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    ids = json.loads(Path(a.splits).read_text())["train_ids"]
    bank = []
    for i in sorted(ids):
        c = load_case(Path(a.data_dir) / f"{i}.pt")
        if (c["label"] == CC).sum() >= MIN_VOX and (e := entry(i, normalize(c["image"], c["stats"], c["mask"]), c["label"].long())):
            bank.append({**e, "contrast": e["contrast"].half()})
    torch.save(bank, a.out)
    print(f"[cc_bank] {len(bank)} donors of {len(ids)} train cases -> {a.out}")


if __name__ == "__main__":
    main()
