# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep060.pt` (epoch 60) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.664 · mean lesion NSD 0.615 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.595 | 0.640 | 0.738 | 0.643 | 0.777 | 87.036 | 30 | 4 | 5 | 24 | 4 | 9 | 15 | 0.571 |
| NET | 0.795 | 0.795 | 0.862 | 0.696 | 0.735 | 17.606 | 39 | 0 | 0 | 39 | 0 | 3 | 8 | 1.000 |
| CC | 0.359 | 0.471 | 0.000 | 0.379 | 0.000 | 185.567 | 17 | 6 | 16 | 10 | 0 | 26 | 22 | 1.000 |
| ED | 0.532 | 0.479 | 0.830 | 0.532 | 0.724 | 159.762 | 12 | 15 | 12 | 5 | 4 | 21 | 10 | 0.333 |
| TC | 0.846 | 0.846 | 0.918 | 0.706 | 0.753 | 25.793 | 39 | 0 | 0 | 39 | 2 | 3 | 16 | 0.000 |
| WT | 0.854 | 0.854 | 0.928 | 0.737 | 0.798 | 29.111 | 39 | 0 | 0 | 39 | 2 | 4 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00144-000, BraTS-PED-00150-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00127-000, BraTS-PED-00144-000, BraTS-PED-00140-000
- CC: BraTS-PED-00008-000, BraTS-PED-00014-000, BraTS-PED-00023-000, BraTS-PED-00038-000, BraTS-PED-00050-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00051-000, BraTS-PED-00073-000
- TC: BraTS-PED-00099-000, BraTS-PED-00127-000, BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00144-000
- WT: BraTS-PED-00099-000, BraTS-PED-00127-000, BraTS-PED-00014-000, BraTS-PED-00023-000, BraTS-PED-00116-000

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
