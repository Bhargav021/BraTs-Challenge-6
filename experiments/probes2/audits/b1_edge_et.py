"""B1 check: is the CC/NET edge only the enhancing rim? Same edge AUC with border and NET interior at least 3 voxels from ET, ED and background."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score as auc
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[3])]
from b1_extract import BASE, ROOT


def one(cid):
    import torch; torch.set_num_threads(1)
    from src.data.preprocess import load_case, normalize
    c = load_case(BASE / f"{cid}.pt"); lab = c["label"].numpy()
    if (lab == 3).sum() < 50: return None
    z = normalize(c["image"], c["stats"], c["mask"]).numpy(); b = tuple(slice(max(0, s.start - 6), s.stop + 6) for s in ndi.find_objects((lab > 0).astype(int))[0]); z, lab = z[(slice(None), *b)], lab[b]
    far = ndi.distance_transform_edt((lab == 2) | (lab == 3)) > 3; st = ndi.generate_binary_structure(3, 1)
    bd = (((lab == 3) & ndi.binary_dilation(lab == 2, st)) | ((lab == 2) & ndi.binary_dilation(lab == 3, st))) & far; ni = far & (lab == 2) & (ndi.distance_transform_edt(lab != 3) > 3)
    if bd.sum() < 30 or ni.sum() < 30: return None
    g = [ndi.gaussian_gradient_magnitude(q, .7) for q in z]
    return cid, [float(auc(np.r_[np.ones(bd.sum()), np.zeros(ni.sum())], np.r_[q[bd], q[ni]])) for q in g]


if __name__ == "__main__":
    from b1_analyse import boot, MODS
    with Pool(2, maxtasksperchild=20) as p: r = [x for x in p.imap_unordered(one, sorted(json.loads((ROOT / "configs/splits.json").read_text())["train_ids"])) if x]
    o = {"n": len(r), **{m: boot([x[1][j] for x in r]) for j, m in enumerate(MODS)}}; print(o); Path(__file__).with_suffix(".json").write_text(json.dumps(o))
