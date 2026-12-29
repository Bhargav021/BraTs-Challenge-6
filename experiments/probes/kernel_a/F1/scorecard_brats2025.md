# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/F1/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.775 · mean lesion NSD 0.734 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.734 | 0.654 | 0.834 | 0.767 | 0.878 | 51.333 | 30 | 9 | 0 | 22 | 6 | 1 | 15 | 0.429 |
| NET | 0.834 | 0.834 | 0.886 | 0.755 | 0.804 | 6.668 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.542 | 0.478 | 0.637 | 0.559 | 0.739 | 136.356 | 17 | 13 | 9 | 7 | 3 | 14 | 22 | 0.600 |
| ED | 0.771 | 0.505 | 1.000 | 0.774 | 1.000 | 65.296 | 12 | 24 | 3 | 5 | 4 | 6 | 10 | 0.333 |
| TC | 0.877 | 0.877 | 0.925 | 0.761 | 0.796 | 14.947 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.894 | 0.894 | 0.934 | 0.791 | 0.811 | 13.859 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00175-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00185-000, BraTS-PED-00144-000
- CC: BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00060-000, BraTS-PED-00071-000, BraTS-PED-00073-000
- ED: BraTS-PED-00008-000, BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00140-000, BraTS-PED-00144-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00185-000, BraTS-PED-00019-000, BraTS-PED-00144-000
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
