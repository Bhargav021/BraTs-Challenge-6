# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/F3/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.784 · mean lesion NSD 0.747 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.700 | 0.644 | 0.834 | 0.730 | 0.865 | 66.103 | 30 | 8 | 1 | 21 | 7 | 1 | 15 | 0.286 |
| NET | 0.833 | 0.833 | 0.887 | 0.758 | 0.805 | 6.483 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.589 | 0.409 | 1.000 | 0.616 | 1.000 | 117.318 | 17 | 16 | 6 | 7 | 3 | 11 | 22 | 0.600 |
| ED | 0.807 | 0.540 | 1.000 | 0.810 | 1.000 | 50.830 | 12 | 25 | 2 | 6 | 3 | 4 | 10 | 0.667 |
| TC | 0.882 | 0.882 | 0.928 | 0.770 | 0.790 | 14.814 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.895 | 0.895 | 0.930 | 0.795 | 0.827 | 13.975 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00116-000, BraTS-PED-00144-000, BraTS-PED-00175-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00140-000
- CC: BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000, BraTS-PED-00071-000
- ED: BraTS-PED-00008-000, BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00144-000, BraTS-PED-00035-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00133-000
- WT: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00144-000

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
