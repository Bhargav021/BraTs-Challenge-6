"""C4, before the freeze: rare_score skips a patient whose tissue is absent and not predicted, and gives 0 for a false alarm, so the number of
averaged patients depends on the prediction. Compare the arm difference under three rules on all 28 pairs of F1-F8 (39 val cases):
rule (as scored), full (correct empty = 1, every patient counts), both (only patients scored in both runs)."""
import itertools, json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[3]; K = ("f1_ckpt", "global_dice", "global_nsd"); T = ("ET", "CC", "ED")
C = [json.loads((R / f"experiments/probes/runs/F{i}/scorecard.json").read_text())["cases"] for i in range(1, 9)]; ids = sorted(C[0])
A = np.array([[[[np.nan if c[i][t][k] is None else c[i][t][k] for i in ids] for k in K] for t in T] for c in C], float)
free = np.array([not C[0][i]["CC"]["gt_any"] for i in ids]); fa = np.array([sum(c[i]["CC"]["pred_any"] for i in np.array(ids)[free]) for c in C])
rows = []
for a, b in itertools.combinations(range(8), 2):
    x, y = A[a], A[b]; m = np.isfinite(x) & np.isfinite(y)
    rows.append([np.nanmean(x, -1).mean() - np.nanmean(y, -1).mean(), (np.nan_to_num(x, nan=1) - np.nan_to_num(y, nan=1)).mean(),
                 (np.where(m, x - y, 0).sum(-1) / m.sum(-1)).mean(), fa[a] - fa[b]])
r = np.array(rows); c = np.corrcoef(r.T)
print("patients scored per run, CC global Dice:", np.isfinite(A[:, 1, 1]).sum(-1))
print("SD of difference: rule %.4f full %.4f both %.4f" % tuple(r[:, :3].std(0)))
print("correlation with rule: full %.2f both %.2f; correlation with extra CC false alarms: rule %.2f full %.2f both %.2f" % (c[0, 1], c[0, 2], c[0, 3], c[1, 3], c[2, 3]))
print("same sign as rule: full %d/28 both %d/28" % ((r[:, 0] * r[:, 1] > 0).sum(), (r[:, 0] * r[:, 2] > 0).sum()))
