# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep070.pt` (epoch 70) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.731 · mean lesion NSD 0.684 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.604 | 0.618 | 0.788 | 0.632 | 0.809 | 95.324 | 30 | 5 | 4 | 23 | 5 | 8 | 15 | 0.571 |
| NET | 0.822 | 0.822 | 0.886 | 0.743 | 0.770 | 6.646 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.576 | 0.497 | 0.844 | 0.586 | 0.854 | 118.043 | 17 | 14 | 8 | 8 | 2 | 11 | 22 | 0.800 |
| ED | 0.618 | 0.510 | 1.000 | 0.622 | 1.000 | 121.853 | 12 | 18 | 9 | 5 | 4 | 16 | 10 | 0.333 |
| TC | 0.872 | 0.872 | 0.915 | 0.746 | 0.738 | 14.987 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.892 | 0.892 | 0.922 | 0.776 | 0.783 | 14.029 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00117-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00185-000, BraTS-PED-00035-000
- CC: BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00060-000, BraTS-PED-00071-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00099-000, BraTS-PED-00112-000, BraTS-PED-00116-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00185-000, BraTS-PED-00019-000, BraTS-PED-00140-000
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
