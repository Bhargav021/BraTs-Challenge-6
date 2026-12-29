# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.750 · mean lesion NSD 0.700 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.635 | 0.592 | 0.780 | 0.662 | 0.751 | 89.868 | 30 | 7 | 2 | 20 | 8 | 4 | 15 | 0.143 |
| NET | 0.822 | 0.822 | 0.875 | 0.724 | 0.743 | 6.590 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.551 | 0.383 | 0.749 | 0.566 | 0.769 | 127.259 | 17 | 15 | 7 | 7 | 3 | 12 | 22 | 0.600 |
| ED | 0.727 | 0.446 | 1.000 | 0.738 | 1.000 | 72.342 | 12 | 23 | 4 | 7 | 2 | 10 | 10 | 0.667 |
| TC | 0.875 | 0.875 | 0.919 | 0.738 | 0.785 | 14.810 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.891 | 0.891 | 0.930 | 0.772 | 0.811 | 14.111 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00144-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00089-000, BraTS-PED-00185-000
- CC: BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000, BraTS-PED-00071-000
- ED: BraTS-PED-00050-000, BraTS-PED-00078-000, BraTS-PED-00127-000, BraTS-PED-00140-000, BraTS-PED-00144-000
- TC: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00133-000, BraTS-PED-00144-000
- WT: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00133-000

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
