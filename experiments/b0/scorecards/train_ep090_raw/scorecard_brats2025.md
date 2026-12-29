# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `?` (epoch ?) · pred: `pred_raw` · gate: ? · tta: ? · scored 220 · failed 0

Mean lesion Dice 0.768 · mean lesion NSD 0.732 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.666 | 0.728 | 0.807 | 0.710 | 0.891 | 78.086 | 160 | 26 | 34 | 147 | 9 | 53 | 53 | 0.814 |
| NET | 0.854 | 0.854 | 0.903 | 0.787 | 0.817 | 14.256 | 220 | 0 | 0 | 220 | 2 | 10 | 33 | 0.600 |
| CC | 0.624 | 0.626 | 0.839 | 0.639 | 0.864 | 110.550 | 90 | 71 | 59 | 74 | 5 | 87 | 46 | 0.871 |
| ED | 0.683 | 0.580 | 1.000 | 0.673 | 1.000 | 100.513 | 78 | 95 | 47 | 51 | 11 | 68 | 57 | 0.353 |
| TC | 0.891 | 0.891 | 0.933 | 0.787 | 0.831 | 16.762 | 220 | 0 | 0 | 221 | 5 | 12 | 59 | 0.429 |
| WT | 0.891 | 0.891 | 0.935 | 0.793 | 0.834 | 19.315 | 220 | 0 | 0 | 221 | 7 | 14 | 58 | 0.333 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00006-000, BraTS-PED-00016-000, BraTS-PED-00022-000, BraTS-PED-00025-000, BraTS-PED-00039-000
- NET: BraTS-PED-00141-000, BraTS-PED-00094-000, BraTS-PED-00147-000, BraTS-PED-00123-000, BraTS-PED-00034-000
- CC: BraTS-PED-00003-000, BraTS-PED-00004-000, BraTS-PED-00025-000, BraTS-PED-00030-000, BraTS-PED-00043-000
- ED: BraTS-PED-00002-000, BraTS-PED-00016-000, BraTS-PED-00039-000, BraTS-PED-00047-000, BraTS-PED-00049-000
- TC: BraTS-PED-00063-000, BraTS-PED-00123-000, BraTS-PED-00147-000, BraTS-PED-00141-000, BraTS-PED-00006-000
- WT: BraTS-PED-00123-000, BraTS-PED-00063-000, BraTS-PED-00006-000, BraTS-PED-00102-000, BraTS-PED-00147-000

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
