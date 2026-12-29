"""A9 part 3, exploratory: which val cases carry the CC change? Per case with more than 10 CC voxels: GT size, recall, global Dice."""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).parents[1] / "runs"
ARMS = {"C0": ("R1", "R4"), "B": ("R2", "R5"), "T": ("R3", "R6")}
card = {r: json.loads((R / r / "scorecard.json").read_text())["cases"] for a in ARMS.values() for r in a}
rows = []
for f in sorted((R / "R1/preds").glob("*.npz")):
    n = int((np.load(f)["gt"] == 3).sum())
    if n > 10:
        rec = {}
        for a, rs in ARMS.items():
            v = [np.load(R / r / "preds" / f.name) for r in rs]
            rec[a] = np.mean([((z["pred_post"] == 3) & (z["gt"] == 3)).sum() / n for z in v])
        rows.append((n, f.stem, rec, {a: np.mean([card[r][f.stem]["CC"]["global_dice"] for r in rs]) for a, rs in ARMS.items()}))
tot = sum(r[0] for r in rows)
for n, c, rec, d in sorted(rows, reverse=True):
    print(c, n, f"{n / tot:.0%}", "recall", " ".join(f"{a} {v:.2f}" for a, v in rec.items()), "| dice", " ".join(f"{a} {v:.2f}" for a, v in d.items()))
