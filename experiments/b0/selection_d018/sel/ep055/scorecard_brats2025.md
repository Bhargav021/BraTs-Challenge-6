# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep055.pt` (epoch 55) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.691 · mean lesion NSD 0.639 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.605 | 0.620 | 0.782 | 0.646 | 0.777 | 86.731 | 30 | 5 | 4 | 23 | 5 | 9 | 15 | 0.571 |
| NET | 0.797 | 0.797 | 0.862 | 0.701 | 0.698 | 11.789 | 39 | 0 | 0 | 39 | 0 | 1 | 8 | 1.000 |
| CC | 0.350 | 0.391 | 0.000 | 0.359 | 0.000 | 204.397 | 17 | 7 | 15 | 8 | 2 | 25 | 22 | 0.800 |
| ED | 0.666 | 0.497 | 1.000 | 0.668 | 1.000 | 103.045 | 12 | 20 | 7 | 6 | 3 | 12 | 10 | 0.333 |
| TC | 0.859 | 0.859 | 0.907 | 0.716 | 0.758 | 19.919 | 39 | 0 | 0 | 39 | 2 | 1 | 16 | 0.000 |
| WT | 0.867 | 0.867 | 0.921 | 0.746 | 0.772 | 23.156 | 39 | 0 | 0 | 39 | 2 | 2 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00144-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00127-000, BraTS-PED-00144-000, BraTS-PED-00140-000
- CC: BraTS-PED-00008-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00140-000
- TC: BraTS-PED-00127-000, BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00144-000, BraTS-PED-00185-000
- WT: BraTS-PED-00133-000, BraTS-PED-00127-000, BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000

## Conventions

- source: BraTS-2024-Metrics metrics_PED.py @9e8879a = BraTS 2025 PED image lesionwise-evaluation:2025-v1.1.1
- dil_iter: 5
- dil_structure: generate_binary_structure(3,2)
- connectivity: 26
- min_vol_mm3: 10.0
- min_vol_rule: GT lesions with vol_mm3 <= 10 dropped
- pred_rule: pred components grouped by the same dilation; groups <= 10 voxels deleted before matching
- nsd_tol_mm: 1.0
- hd95_penalty: 374.0
- both_empty: dice=1, nsd=1, hd95=0
- empty_gt_with_pred: dice=0, nsd=0, hd95=374
- score: sum(lesion dice) / (n_gt_kept + n_fp)
