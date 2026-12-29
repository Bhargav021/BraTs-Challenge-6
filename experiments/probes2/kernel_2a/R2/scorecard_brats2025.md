# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/R2/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.723 · mean lesion NSD 0.669 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.530 | 0.556 | 0.700 | 0.566 | 0.743 | 119.115 | 30 | 4 | 5 | 22 | 6 | 13 | 15 | 0.286 |
| NET | 0.813 | 0.813 | 0.866 | 0.719 | 0.739 | 10.807 | 39 | 0 | 0 | 39 | 0 | 1 | 8 | 1.000 |
| CC | 0.458 | 0.461 | 0.335 | 0.474 | 0.386 | 165.899 | 17 | 10 | 12 | 8 | 2 | 21 | 22 | 0.800 |
| ED | 0.794 | 0.581 | 1.000 | 0.786 | 1.000 | 64.494 | 12 | 24 | 3 | 4 | 5 | 3 | 10 | 0.333 |
| TC | 0.863 | 0.863 | 0.921 | 0.720 | 0.751 | 19.013 | 39 | 0 | 0 | 39 | 2 | 1 | 16 | 0.000 |
| WT | 0.878 | 0.878 | 0.926 | 0.749 | 0.766 | 18.392 | 39 | 0 | 0 | 39 | 2 | 1 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00116-000, BraTS-PED-00117-000, BraTS-PED-00144-000
- NET: BraTS-PED-00019-000, BraTS-PED-00207-000, BraTS-PED-00144-000, BraTS-PED-00099-000, BraTS-PED-00035-000
- CC: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00035-000, BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00144-000, BraTS-PED-00185-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00207-000, BraTS-PED-00019-000, BraTS-PED-00144-000
- WT: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00207-000, BraTS-PED-00008-000, BraTS-PED-00117-000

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
