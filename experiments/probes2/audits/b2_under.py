"""b2: GT label under each predicted tissue (final labels), and outer-outline volume, per arm: how much false tissue the in-tumour readout cannot see."""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).parents[1] / "runs"; out = {}
for a, rs in {"C0": ("R1", "R4"), "B": ("R2", "R5"), "T": ("R3", "R6")}.items():
    S = 0
    for r in rs:
        for f in sorted((R / r / "preds").glob("*.npz")):
            z = np.load(f); S = S + np.bincount(z["gt"].ravel().astype(np.int64) * 5 + z["pred_raw"].ravel(), minlength=25).reshape(5, 5)
    for k, t in ((1, "ET"), (3, "CC"), (4, "ED")):
        out[f"{a} {t}"] = {"pred/gt": round(S[:, k].sum() / S[k].sum(), 3), "GT under pred (BG ET NET CC ED), share of GT vol": (S[:, k] / S[k].sum()).round(3).tolist()}
    out[f"{a} WT"] = {"pred/gt": round(S[:, 1:].sum() / S[1:].sum(), 3), "Dice": round(2 * S[1:, 1:].sum() / (S[:, 1:].sum() + S[1:].sum()), 4)}
for k, v in out.items(): print(k, v)
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
