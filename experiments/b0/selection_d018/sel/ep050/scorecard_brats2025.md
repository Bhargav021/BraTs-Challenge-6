# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep050.pt` (epoch 50) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.643 · mean lesion NSD 0.597 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.464 | 0.537 | 0.531 | 0.523 | 0.618 | 134.614 | 30 | 2 | 7 | 24 | 4 | 14 | 15 | 0.714 |
| NET | 0.782 | 0.782 | 0.844 | 0.692 | 0.704 | 12.062 | 39 | 0 | 0 | 39 | 0 | 1 | 8 | 1.000 |
| CC | 0.322 | 0.385 | 0.000 | 0.341 | 0.000 | 204.376 | 17 | 6 | 16 | 9 | 1 | 24 | 22 | 1.000 |
| ED | 0.563 | 0.414 | 1.000 | 0.561 | 1.000 | 139.983 | 12 | 17 | 10 | 6 | 3 | 20 | 10 | 0.333 |
| TC | 0.856 | 0.856 | 0.912 | 0.714 | 0.754 | 19.883 | 39 | 0 | 0 | 39 | 2 | 1 | 16 | 0.000 |
| WT | 0.874 | 0.874 | 0.919 | 0.750 | 0.769 | 18.452 | 39 | 0 | 0 | 39 | 2 | 1 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00150-000, BraTS-PED-00144-000, BraTS-PED-00185-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00050-000, BraTS-PED-00112-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00150-000, BraTS-PED-00185-000, BraTS-PED-00144-000
- WT: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00150-000, BraTS-PED-00185-000, BraTS-PED-00008-000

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
