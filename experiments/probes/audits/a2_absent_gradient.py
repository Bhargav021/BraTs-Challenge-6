"""A2: gradient the b0 loss gives a hallucinated absent class, per loss term, on a synthetic patch with the real loss code.
A CC blob of V voxels is predicted at p=0.9 inside a NET tumour; the patch has no CC. Reports |dL/dlogit_CC| summed over the blob."""
import json, sys
from pathlib import Path
import torch, torch.nn.functional as F
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(R / "Evals"), str(R / "codebase")]
import Bratsv18 as B
torch.set_num_threads(1)
out = {}
for V in (125, 1000, 8000):
    e = round(V ** (1 / 3)); S = 64
    t = torch.zeros(1, S, S, S, dtype=torch.long); t[0, 10:40, 10:40, 10:40] = 2
    lg = torch.zeros(1, 5, S, S, S); lg[:, 0] = 6.0
    lg[0, :, 10:40, 10:40, 10:40] = torch.tensor([0., 0, 6, 0, 0])[:, None, None, None]
    lg[0, :, 15:15 + e, 15:15 + e, 15:15 + e] = torch.tensor([0., 0, 0, 3.6, 0])[:, None, None, None]
    row = {}
    for name, fn in {"ce": lambda x: F.cross_entropy(x, t), "dice": lambda x: B.soft_dice_loss(x, t)}.items():
        x = lg.clone().requires_grad_(); fn(x).backward(); row[name] = float(x.grad[0, 3, 15:15 + e, 15:15 + e, 15:15 + e].abs().sum())
    # Dice term of the absent class alone: 1 - s/(P+s), averaged over 4 classes
    x = lg.clone().requires_grad_(); p = F.softmax(x, 1)[:, 3].sum(); ((1 - 1e-5 / (p + 1e-5)) / 4).backward()
    row["dice_absent_term_only"] = float(x.grad[0, 3, 15:15 + e, 15:15 + e, 15:15 + e].abs().sum()); out[V] = row
Path(sys.argv[1]).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
