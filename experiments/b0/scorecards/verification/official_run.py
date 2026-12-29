"""Run the official BraTS 2025 PED scorer (metrics_PED.py @9e8879a) on infer npz files.
usage: official_run.py <pred_dir> <out_json> [pred_key]   (run with cwd = a scratch dir)"""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, "/tmp/claude-1000/s/652844233694/scratchpad/infra/m24")
np.Inf = np.inf  # numpy 2 removed the alias the 2025 code uses; same value
import metrics_PED  # noqa: E402

PRED_DIR, OUT, KEY = Path(sys.argv[1]), sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "pred_post")
NII = Path("nii")


def one(f):
    z = np.load(f)
    aff = np.diag(list(map(float, z["spacing"])) + [1.0])
    g, p = NII / f"{f.stem}-gt.nii.gz", NII / f"{f.stem}-pred.nii.gz"
    nib.save(nib.Nifti1Image(z["gt"].astype(np.uint8), aff), g)
    nib.save(nib.Nifti1Image(z[KEY].astype(np.uint8), aff), p)
    df, _ = metrics_PED.get_LesionWiseResults(str(p), str(g), "BraTS-PED")
    return f.stem, {r["Labels"]: {"dice": float(r["LesionWise_Score_Dice"]), "nsd10": float(r["LesionWise_Score_NSD @ 1.0"]),
                                  "hd95": float(r["LesionWise_Score_HD95"]), "n_fp": int(r["Num_FP"]),
                                  "n_tp": int(r["Num_TP"]), "n_fn": int(r["Num_FN"])} for _, r in df.iterrows()}


if __name__ == "__main__":
    NII.mkdir(exist_ok=True)
    files = sorted(PRED_DIR.glob("*.npz"))
    with Pool(6) as pool:
        res = dict(pool.map(one, files))
    Path(OUT).write_text(json.dumps(res))
    print(len(res), "cases")
