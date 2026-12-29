# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.571 · mean lesion NSD 0.484 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.546 | 0.476 | 0.631 | 0.573 | 0.720 | 124.664 | 30 | 7 | 2 | 20 | 8 | 13 | 15 | 0.143 |
| NET | 0.610 | 0.610 | 0.738 | 0.474 | 0.518 | 66.352 | 39 | 0 | 0 | 39 | 0 | 16 | 8 | 1.000 |
| CC | 0.455 | 0.396 | 0.260 | 0.459 | 0.284 | 173.455 | 17 | 11 | 11 | 8 | 2 | 32 | 22 | 0.800 |
| ED | 0.543 | 0.265 | 1.000 | 0.548 | 1.000 | 159.242 | 12 | 18 | 9 | 2 | 7 | 11 | 10 | 0.333 |
| TC | 0.632 | 0.632 | 0.741 | 0.423 | 0.413 | 82.168 | 39 | 0 | 0 | 39 | 2 | 20 | 16 | 0.000 |
| WT | 0.642 | 0.642 | 0.768 | 0.428 | 0.413 | 83.316 | 39 | 0 | 0 | 39 | 2 | 21 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00078-000
- NET: BraTS-PED-00014-000, BraTS-PED-00019-000, BraTS-PED-00008-000, BraTS-PED-00127-000, BraTS-PED-00099-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00023-000, BraTS-PED-00035-000
- TC: BraTS-PED-00014-000, BraTS-PED-00008-000, BraTS-PED-00127-000, BraTS-PED-00099-000, BraTS-PED-00029-000
- WT: BraTS-PED-00014-000, BraTS-PED-00008-000, BraTS-PED-00127-000, BraTS-PED-00099-000, BraTS-PED-00029-000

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
