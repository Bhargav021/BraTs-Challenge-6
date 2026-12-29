"""Option D, first look: the N1 gate of protocol 1 driven by predicted volume (cross-fitted in 5 val folds). ep095 and the 8 factorial
runs. Exploratory: thought of after G1, and the same 39 cases suggested it."""
import json, sys
from pathlib import Path
import numpy as np
from src.probe_linear import _files, run_gate

if __name__ == "__main__":      # run_gate starts a spawn pool
    out = {}
    for r in sys.argv[1:]:
        d = Path("experiments/probes/runs") / r / "preds"
        s = {f.stem: np.log1p(np.bincount(np.load(f)["pred_post"].ravel(), minlength=5)[[1, 3, 4]].astype(float)) for f in _files(d)}
        g = out[r] = run_gate(d, s)
        print(r, f"{g['score_ungated']:.4f} -> {g['score_gated']:.4f} diff {g['diff']:+.4f} [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}]", {c: (v['before'], v['after']) for c, v in g["presence"].items()}, flush=True)
    Path("experiments/probes/audits/a8.json").write_text(json.dumps({k: {a: b for a, b in v.items() if a != "folds"} for k, v in out.items()}, indent=1))
