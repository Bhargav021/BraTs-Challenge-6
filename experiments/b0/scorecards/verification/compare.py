"""Our strict scorer vs official Panoptica (config_ped.yaml): exact counts, max |diff| of the rest."""
import json, os, sys
from multiprocessing import Pool
import numpy as np
from src.metrics.evaluate import score_case
pan = json.load(open(sys.argv[1])); pred_dir, key = sys.argv[2], sys.argv[3]
def one(c):
    z = np.load(f"{pred_dir}/{c}.npz")
    return c, score_case(z["gt"], z[key], tuple(z["spacing"]), "strict")
with Pool(int(os.environ.get("EVAL_WORKERS", 3))) as p: ours = dict(p.map(one, sorted(pan)))
G = {"ET": "et", "NET": "netc", "CC": "cc", "ED": "ed", "TC": "tc", "WT": "wt"}
def d(a, b):
    if a is None or b is None: return 0.0 if a is None and b is None else float("inf")
    return abs(a - b)
for r, g in G.items():
    cnt = sum(ours[c][r][f"n_{k}"] != pan[c][g][k] for c in pan for k in ("tp", "fp", "fn"))
    rows = {"f1": [], "sq_dsc": [], "sq_nsd": [], "sq_hd95": [], "g_dsc": [], "g_nsd": [], "g_hd95": []}
    for c in pan:
        o, q = ours[c][r], pan[c][g]
        rows["f1"].append(d(o["f1"], q["rq"]))
        m = [l for l in o["lesions"] if l["detected"]]
        if m:
            for k in ("dsc", "nsd", "hd95"):
                rows[f"sq_{k}"].append(d(float(np.mean([l["dice" if k == "dsc" else k] for l in m])), q[f"sq_{k}"]))
        gh = q["global_bin_hd95"] if q["global_bin_hd95"] is not None or q["global_bin_dsc"] is None else 373.0
        for k, ok, qv in (("g_dsc", "global_dice", q["global_bin_dsc"]), ("g_nsd", "global_nsd", q["global_bin_nsd"]), ("g_hd95", "global_hd95", gh)):
            rows[k].append(d(o[ok], qv))
    print(f"{r:4} count mismatches {cnt} | " + " ".join(f"{k} {max(v) if v else 0:.1e}" for k, v in rows.items()))
