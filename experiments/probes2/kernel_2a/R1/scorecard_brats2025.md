# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/R1/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.772 · mean lesion NSD 0.733 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.679 | 0.649 | 0.829 | 0.712 | 0.852 | 75.646 | 30 | 7 | 2 | 21 | 7 | 2 | 15 | 0.286 |
| NET | 0.834 | 0.834 | 0.888 | 0.757 | 0.801 | 6.137 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.532 | 0.456 | 0.694 | 0.556 | 0.735 | 136.659 | 17 | 13 | 9 | 7 | 3 | 14 | 22 | 0.600 |
| ED | 0.807 | 0.622 | 1.000 | 0.809 | 1.000 | 51.005 | 12 | 24 | 3 | 6 | 3 | 4 | 10 | 0.667 |
| TC | 0.883 | 0.883 | 0.927 | 0.767 | 0.789 | 14.475 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.899 | 0.899 | 0.931 | 0.798 | 0.812 | 13.561 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00116-000, BraTS-PED-00144-000, BraTS-PED-00175-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00185-000, BraTS-PED-00144-000
- CC: BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00060-000, BraTS-PED-00071-000, BraTS-PED-00073-000
- ED: BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00035-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00019-000
- WT: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00117-000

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
