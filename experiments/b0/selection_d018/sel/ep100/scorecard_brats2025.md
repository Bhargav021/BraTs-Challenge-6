# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep100.pt` (epoch 100) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.730 · mean lesion NSD 0.687 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.643 | 0.602 | 0.793 | 0.662 | 0.809 | 89.849 | 30 | 7 | 2 | 21 | 7 | 4 | 15 | 0.286 |
| NET | 0.816 | 0.816 | 0.879 | 0.734 | 0.779 | 7.198 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.477 | 0.388 | 0.388 | 0.498 | 0.459 | 146.879 | 17 | 12 | 10 | 8 | 2 | 18 | 22 | 0.800 |
| ED | 0.699 | 0.520 | 1.000 | 0.713 | 1.000 | 90.489 | 12 | 21 | 6 | 6 | 3 | 12 | 10 | 0.333 |
| TC | 0.869 | 0.869 | 0.923 | 0.746 | 0.776 | 15.540 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.877 | 0.877 | 0.933 | 0.771 | 0.813 | 19.013 | 39 | 0 | 0 | 39 | 2 | 1 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00117-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00185-000
- CC: BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00099-000, BraTS-PED-00127-000, BraTS-PED-00140-000, BraTS-PED-00144-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00019-000
- WT: BraTS-PED-00133-000, BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00008-000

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
