# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.684 · mean lesion NSD 0.634 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.274 | 0.157 | 0.000 | 0.308 | 0.000 | 227.636 | 30 | 6 | 3 | 6 | 22 | 4 | 15 | 0.000 |
| NET | 0.764 | 0.764 | 0.865 | 0.653 | 0.669 | 27.073 | 39 | 0 | 0 | 39 | 0 | 4 | 8 | 1.000 |
| CC | 0.610 | 0.400 | 1.000 | 0.618 | 1.000 | 134.662 | 17 | 17 | 5 | 2 | 8 | 8 | 22 | 0.200 |
| ED | 0.781 | 0.456 | 1.000 | 0.790 | 1.000 | 63.998 | 12 | 25 | 2 | 3 | 6 | 3 | 10 | 0.333 |
| TC | 0.826 | 0.826 | 0.920 | 0.704 | 0.748 | 33.539 | 39 | 0 | 0 | 39 | 2 | 4 | 16 | 0.000 |
| WT | 0.846 | 0.846 | 0.931 | 0.732 | 0.768 | 33.609 | 39 | 0 | 0 | 39 | 2 | 5 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00060-000, BraTS-PED-00014-000
- CC: BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00051-000, BraTS-PED-00071-000, BraTS-PED-00073-000
- ED: BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00089-000, BraTS-PED-00116-000, BraTS-PED-00127-000
- TC: BraTS-PED-00019-000, BraTS-PED-00140-000, BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00014-000
- WT: BraTS-PED-00127-000, BraTS-PED-00140-000, BraTS-PED-00014-000, BraTS-PED-00060-000, BraTS-PED-00023-000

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
