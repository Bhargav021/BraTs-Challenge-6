"""A4: (1) P2 size: voxels/cases whose label would change if GT groups the 2025 scorer drops were relabelled; and all
26-connected GT specks <= 10 voxels. (2) Train hard negatives for N3: cases where class k (ET, CC, ED) has <= 10 GT voxels
but B0 ep095 (D-019 post-processing) emits > 10. Train only."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(R / "Evals"), str(R / "codebase")]
import Bratsv18 as B
from src.pp_tune import CURRENT, apply_rule, _load
D = R / "experiments/b0/selection_d018/sel/train/preds"; S26 = np.ones((3, 3, 3)); DIL = ndimage.generate_binary_structure(3, 2)
names = {1: "ET", 2: "NET", 3: "CC", 4: "ED"}
sp = {n: {"dropped_groups": 0, "dropped_vox": 0, "speck_vox": 0, "vox": 0, "speck_only_cases": 0} for n in names.values()}; hard = {}
for f in sorted(D.glob("*.npz")):
    cid, (gt, raw, _) = _load(f); post = apply_rule(raw, CURRENT)
    for k, n in names.items():
        g = gt == k; s = sp[n]; s["vox"] += int(g.sum())
        if g.any():
            sz = np.bincount(ndimage.label(g, S26)[0].ravel())[1:]; s["speck_vox"] += int(sz[sz <= 10].sum()); s["speck_only_cases"] += bool((sz <= 10).all())
            gz = np.bincount(np.where(g, ndimage.label(ndimage.binary_dilation(np.pad(g, 6), DIL, iterations=5), S26)[0][6:-6, 6:-6, 6:-6], 0).ravel())[1:]
            gz = gz[(gz > 0) & (gz <= 10)]; s["dropped_groups"] += len(gz); s["dropped_vox"] += int(gz.sum())
        if k != 2 and g.sum() <= 10 and (post == k).sum() > 10:
            hard.setdefault(cid, []).append(n)
out = {"targets": sp, "hard_negatives": {"n_cases": len(hard), "per_class": {n: sum(n in v for v in hard.values()) for n in ("ET", "CC", "ED")}}}
print(json.dumps(out, indent=1)); Path(sys.argv[1]).write_text(json.dumps({**out, "hard_cases": hard}, indent=1))
