# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep075.pt` (epoch 75) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.722 · mean lesion NSD 0.672 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.643 | 0.636 | 0.773 | 0.667 | 0.824 | 85.674 | 30 | 6 | 3 | 21 | 7 | 3 | 15 | 0.286 |
| NET | 0.824 | 0.824 | 0.869 | 0.732 | 0.781 | 6.115 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.518 | 0.482 | 0.536 | 0.530 | 0.668 | 141.497 | 17 | 12 | 10 | 8 | 2 | 16 | 22 | 0.800 |
| ED | 0.576 | 0.456 | 1.000 | 0.581 | 1.000 | 131.522 | 12 | 17 | 10 | 7 | 2 | 18 | 10 | 0.667 |
| TC | 0.875 | 0.875 | 0.919 | 0.740 | 0.784 | 14.472 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.896 | 0.896 | 0.927 | 0.782 | 0.785 | 13.235 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00035-000
- CC: BraTS-PED-00008-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00078-000, BraTS-PED-00112-000, BraTS-PED-00127-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00144-000, BraTS-PED-00019-000, BraTS-PED-00185-000
- WT: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00099-000, BraTS-PED-00008-000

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
