"""A3: noise floor of the existing evidence. From stored B0 scorecards only (no new inference).
1. Epoch-to-epoch SD of the val checkpoint score (detrended) over ep050-100: training noise a single snapshot carries.
2. Case-bootstrap SE of the paired score difference between neighbouring snapshots: MDE at 80% power, two-sided 5%.
3. Presence errors per class, train and val."""
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R / "Evals")]
from src.metrics.paired import _ckpt
S = R / "experiments/b0/selection_d018/sel"; E = list(range(50, 101, 5))
sc = {e: json.loads((S / f"ep{e:03d}/scorecard.json").read_text()) for e in E}
y = np.array([sc[e]["summary"]["checkpoint_score"] for e in E]); f = np.polyfit(E, y, 1); res = y - np.polyval(f, E)
rng = np.random.default_rng(0); ses = []
ids = sorted(sc[50]["cases"])
for a, b in zip(E[:-1], E[1:]):
    d = []
    for ix in rng.integers(0, len(ids), (300, len(ids))):
        d.append(_ckpt([sc[b]["cases"][ids[i]] for i in ix]) - _ckpt([sc[a]["cases"][ids[i]] for i in ix]))
    ses.append(np.std(d))
out = {"scores": dict(zip(map(str, E), y.round(4).tolist())), "slope_per_epoch": float(f[0]), "detrended_sd": float(res.std(ddof=2)),
       "paired_case_se_mean": float(np.mean(ses)), "mde80_case_only": float(2.8 * np.mean(ses))}
for n in ("train",):
    t = json.loads((S / n / "scorecard.json").read_text()); out["train_presence"] = {r: v["presence"] for r, v in t["regions"].items()}
out["val_presence_ep095"] = {r: v["presence"] for r, v in sc[95]["regions"].items()}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
