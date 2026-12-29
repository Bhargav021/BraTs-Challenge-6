# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `?` (epoch ?) · pred: `pred_post` · gate: ? · tta: ? · scored 220 · failed 0

Mean lesion Dice 0.803 · mean lesion NSD 0.766 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.704 | 0.737 | 0.825 | 0.744 | 0.892 | 64.826 | 160 | 37 | 23 | 144 | 12 | 34 | 53 | 0.744 |
| NET | 0.854 | 0.854 | 0.903 | 0.787 | 0.821 | 14.259 | 220 | 0 | 0 | 220 | 2 | 10 | 33 | 0.600 |
| CC | 0.721 | 0.672 | 1.000 | 0.734 | 1.000 | 75.216 | 90 | 98 | 32 | 70 | 9 | 46 | 46 | 0.742 |
| ED | 0.751 | 0.632 | 1.000 | 0.742 | 1.000 | 74.090 | 78 | 116 | 26 | 51 | 11 | 44 | 57 | 0.353 |
| TC | 0.895 | 0.895 | 0.933 | 0.790 | 0.831 | 15.097 | 220 | 0 | 0 | 221 | 5 | 10 | 59 | 0.429 |
| WT | 0.896 | 0.896 | 0.935 | 0.797 | 0.834 | 17.361 | 220 | 0 | 0 | 221 | 7 | 11 | 58 | 0.333 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00006-000, BraTS-PED-00016-000, BraTS-PED-00025-000, BraTS-PED-00039-000, BraTS-PED-00042-000
- NET: BraTS-PED-00141-000, BraTS-PED-00094-000, BraTS-PED-00147-000, BraTS-PED-00123-000, BraTS-PED-00034-000
- CC: BraTS-PED-00003-000, BraTS-PED-00004-000, BraTS-PED-00030-000, BraTS-PED-00043-000, BraTS-PED-00047-000
- ED: BraTS-PED-00002-000, BraTS-PED-00016-000, BraTS-PED-00039-000, BraTS-PED-00047-000, BraTS-PED-00057-000
- TC: BraTS-PED-00063-000, BraTS-PED-00123-000, BraTS-PED-00147-000, BraTS-PED-00102-000, BraTS-PED-00134-000
- WT: BraTS-PED-00063-000, BraTS-PED-00123-000, BraTS-PED-00102-000, BraTS-PED-00147-000, BraTS-PED-00134-000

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
