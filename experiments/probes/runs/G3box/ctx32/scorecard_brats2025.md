# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `?` (epoch ?) · pred: `pred_post` · gate: ? · tta: ? · scored 39 · failed 0

Mean lesion Dice 0.660 · mean lesion NSD 0.622 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.607 | 0.589 | 0.781 | 0.640 | 0.829 | 105.487 | 30 | 6 | 3 | 21 | 7 | 9 | 15 | 0.286 |
| NET | 0.631 | 0.631 | 0.727 | 0.558 | 0.582 | 81.480 | 39 | 0 | 0 | 39 | 0 | 18 | 8 | 1.000 |
| CC | 0.645 | 0.540 | 1.000 | 0.675 | 1.000 | 88.671 | 17 | 16 | 6 | 8 | 2 | 9 | 22 | 0.800 |
| ED | 0.728 | 0.532 | 1.000 | 0.733 | 1.000 | 79.746 | 12 | 22 | 5 | 6 | 3 | 11 | 10 | 0.667 |
| TC | 0.667 | 0.667 | 0.735 | 0.551 | 0.511 | 89.916 | 39 | 0 | 0 | 39 | 2 | 18 | 16 | 0.000 |
| WT | 0.679 | 0.679 | 0.735 | 0.573 | 0.511 | 89.155 | 39 | 0 | 0 | 39 | 2 | 18 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00116-000, BraTS-PED-00117-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00051-000, BraTS-PED-00140-000
- CC: BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00060-000, BraTS-PED-00073-000, BraTS-PED-00078-000
- ED: BraTS-PED-00008-000, BraTS-PED-00038-000, BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00140-000
- TC: BraTS-PED-00144-000, BraTS-PED-00051-000, BraTS-PED-00127-000, BraTS-PED-00038-000, BraTS-PED-00117-000
- WT: BraTS-PED-00144-000, BraTS-PED-00051-000, BraTS-PED-00127-000, BraTS-PED-00038-000, BraTS-PED-00117-000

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
