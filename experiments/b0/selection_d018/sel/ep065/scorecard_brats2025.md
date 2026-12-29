# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep065.pt` (epoch 65) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.744 · mean lesion NSD 0.698 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.615 | 0.632 | 0.756 | 0.643 | 0.792 | 95.362 | 30 | 5 | 4 | 21 | 7 | 7 | 15 | 0.286 |
| NET | 0.822 | 0.822 | 0.878 | 0.739 | 0.761 | 7.144 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.519 | 0.543 | 0.603 | 0.536 | 0.772 | 136.984 | 17 | 11 | 11 | 9 | 1 | 16 | 22 | 1.000 |
| ED | 0.743 | 0.497 | 1.000 | 0.746 | 1.000 | 74.694 | 12 | 23 | 4 | 6 | 3 | 9 | 10 | 0.333 |
| TC | 0.874 | 0.874 | 0.919 | 0.745 | 0.787 | 15.475 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.893 | 0.893 | 0.924 | 0.778 | 0.804 | 13.970 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00035-000
- CC: BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000, BraTS-PED-00073-000
- ED: BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00140-000, BraTS-PED-00144-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00019-000, BraTS-PED-00144-000, BraTS-PED-00140-000
- WT: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00008-000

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
