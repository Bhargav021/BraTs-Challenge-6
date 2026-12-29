"""Run the official BraTS 2026 PED evaluator (Panoptica, config_ped.yaml) on infer.py npz files."""
import json, sys, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
CFG, PRED_DIR, KEY, OUT = sys.argv[1:5]
KEEP = ("tp", "fp", "fn", "rq", "sq_dsc", "sq_nsd", "sq_hd95", "global_bin_dsc", "global_bin_nsd", "global_bin_hd95")

def one(f):
    from panoptica import Panoptica_Evaluator
    ev = Panoptica_Evaluator.load_from_config(CFG)
    z = np.load(f)
    r = ev.evaluate(z[KEY].astype(np.uint8), z["gt"].astype(np.uint8), voxelspacing=tuple(float(s) for s in z["spacing"]))
    return f.stem, {g: {k: (None if v is None or not np.isfinite(v) else float(v)) if not isinstance(v, (int, np.integer)) else int(v)
                        for k, v in ((k, res.to_dict(True).get(k)) for k in KEEP)} for g, res in r.items()}

files = sorted(p for p in Path(PRED_DIR).glob("*.npz") if not p.name.startswith("."))
with Pool(6) as pool:
    Path(OUT).write_text(json.dumps(dict(pool.map(one, files)), indent=1))
print("done", len(files))
