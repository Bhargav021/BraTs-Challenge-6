# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/F7/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.755 · mean lesion NSD 0.712 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.654 | 0.650 | 0.806 | 0.698 | 0.842 | 76.028 | 30 | 6 | 3 | 22 | 6 | 3 | 15 | 0.286 |
| NET | 0.819 | 0.819 | 0.883 | 0.742 | 0.745 | 6.333 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.492 | 0.541 | 0.488 | 0.508 | 0.586 | 146.693 | 17 | 10 | 12 | 9 | 1 | 16 | 22 | 1.000 |
| ED | 0.801 | 0.602 | 1.000 | 0.804 | 1.000 | 50.809 | 12 | 24 | 3 | 7 | 2 | 5 | 10 | 0.667 |
| TC | 0.873 | 0.873 | 0.919 | 0.744 | 0.759 | 14.843 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.892 | 0.892 | 0.931 | 0.777 | 0.797 | 13.881 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00071-000, BraTS-PED-00116-000, BraTS-PED-00144-000, BraTS-PED-00175-000, BraTS-PED-00207-000
- NET: BraTS-PED-00019-000, BraTS-PED-00140-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00089-000
- CC: BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00133-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00140-000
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
