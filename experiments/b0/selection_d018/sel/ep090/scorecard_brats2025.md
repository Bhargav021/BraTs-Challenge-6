# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep090.pt` (epoch 90) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.733 · mean lesion NSD 0.695 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.626 | 0.614 | 0.776 | 0.679 | 0.784 | 77.212 | 30 | 6 | 3 | 23 | 5 | 4 | 15 | 0.429 |
| NET | 0.827 | 0.827 | 0.885 | 0.746 | 0.796 | 6.768 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.493 | 0.426 | 0.510 | 0.506 | 0.584 | 146.498 | 17 | 12 | 10 | 8 | 2 | 16 | 22 | 0.800 |
| ED | 0.683 | 0.469 | 1.000 | 0.697 | 1.000 | 89.835 | 12 | 21 | 6 | 7 | 2 | 12 | 10 | 0.667 |
| TC | 0.877 | 0.877 | 0.924 | 0.756 | 0.792 | 14.732 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.895 | 0.895 | 0.926 | 0.788 | 0.808 | 13.849 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00071-000, BraTS-PED-00116-000, BraTS-PED-00117-000, BraTS-PED-00144-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00140-000
- CC: BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00078-000, BraTS-PED-00112-000, BraTS-PED-00127-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00133-000
- WT: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00099-000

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
