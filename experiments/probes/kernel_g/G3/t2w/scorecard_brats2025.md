# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.752 · mean lesion NSD 0.695 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.636 | 0.594 | 0.749 | 0.660 | 0.743 | 85.496 | 30 | 7 | 2 | 20 | 8 | 2 | 15 | 0.143 |
| NET | 0.813 | 0.813 | 0.873 | 0.709 | 0.705 | 11.443 | 39 | 0 | 0 | 39 | 0 | 1 | 8 | 1.000 |
| CC | 0.611 | 0.401 | 1.000 | 0.634 | 1.000 | 114.210 | 17 | 17 | 5 | 6 | 4 | 9 | 22 | 0.400 |
| ED | 0.756 | 0.541 | 1.000 | 0.755 | 1.000 | 74.155 | 12 | 23 | 4 | 5 | 4 | 6 | 10 | 0.333 |
| TC | 0.842 | 0.842 | 0.897 | 0.694 | 0.699 | 26.120 | 39 | 0 | 0 | 39 | 2 | 3 | 16 | 0.000 |
| WT | 0.853 | 0.853 | 0.918 | 0.716 | 0.756 | 25.454 | 39 | 0 | 0 | 39 | 2 | 3 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00089-000, BraTS-PED-00099-000, BraTS-PED-00185-000, BraTS-PED-00029-000
- CC: BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00060-000, BraTS-PED-00073-000, BraTS-PED-00078-000
- ED: BraTS-PED-00008-000, BraTS-PED-00099-000, BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00144-000
- TC: BraTS-PED-00029-000, BraTS-PED-00023-000, BraTS-PED-00089-000, BraTS-PED-00116-000, BraTS-PED-00185-000
- WT: BraTS-PED-00029-000, BraTS-PED-00023-000, BraTS-PED-00089-000, BraTS-PED-00116-000, BraTS-PED-00185-000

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
