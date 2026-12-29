"""A1: what does the b0 sampler deliver? Runs the production sampler (_sample_nnunet) on the 220 train label maps.
Per class k: P(patch contains k | case has k), P(patch has none of k), share of patches from k-absent cases, voxel share.
Reads labels only. usage: python a1_sampler_exposure.py <cache base dir> <out.json>"""
import json, random, sys
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R), str(R / "Evals"), str(R / "codebase")]
import Bratsv18 as B
torch.set_num_threads(1); random.seed(0); torch.manual_seed(0)
B.apply_recipe("b0")
ds = B.CacheV2Dataset.__new__(B.CacheV2Dataset); ds.psize = B.PATCH_SIZE; ds.fg_frac = B.FG_OVERSAMPLE_FRACTION; ds.recipe = "b0"; ds.locs = {}
ids = json.loads((R / "configs/splits.json").read_text())["train_ids"]
N = 40; rows = []
for i in ids:
    p = Path(sys.argv[1]) / (i if i.endswith(".pt") else i + ".pt")
    lbl = torch.load(p, map_location="cpu", weights_only=False, mmap=True)["label"].long()
    img = torch.zeros((1,) + tuple(lbl.shape)); img, lbl = ds._pad(img, lbl)
    tot = torch.bincount(lbl.flatten(), minlength=5).tolist()
    cnt = np.stack([torch.bincount(ds._sample_nnunet(img, lbl, key=str(p))[1].flatten(), minlength=5).numpy() for _ in range(N)])
    ds.locs.clear(); rows.append((Path(i).stem, tot, cnt))
T = np.array([r[1] for r in rows]); C = np.stack([r[2] for r in rows])   # cases x N x 5
out = {"n_cases": len(rows), "patches_per_case": N, "any_tumour_patch": float((C[..., 1:].sum(-1) > 0).mean())}
for k, n in enumerate(("ET", "NET", "CC", "ED"), 1):
    has = T[:, k] > 0; has10 = T[:, k] > 10
    out[n] = {"cases_with": int(has.sum()), "cases_with_gt10vox": int(has10.sum()),
              "patch_has_k_given_case_has": float((C[has, :, k] > 0).mean()),
              "patches_without_k": float((C[..., k] == 0).mean()),
              "patches_from_absent_cases": float((~has).mean()),
              "tumour_patches_without_k": float(((C[..., k] == 0) & (C[..., 1:].sum(-1) > 0)).sum() / (C[..., 1:].sum(-1) > 0).sum()),
              "voxel_share_of_patch": float(C[..., k].sum() / C.sum())}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
