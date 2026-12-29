# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `?` (epoch ?) · pred: `pred_post` · gate: ? · tta: ? · scored 39 · failed 0

Mean lesion Dice 0.359 · mean lesion NSD 0.274 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.254 | 0.330 | 0.121 | 0.317 | 0.283 | 184.336 | 30 | 0 | 9 | 26 | 2 | 32 | 15 | 0.857 |
| NET | 0.452 | 0.452 | 0.465 | 0.334 | 0.323 | 27.968 | 39 | 0 | 0 | 39 | 0 | 1 | 8 | 1.000 |
| CC | 0.055 | 0.126 | 0.000 | 0.079 | 0.000 | 316.971 | 17 | 0 | 22 | 8 | 2 | 64 | 22 | 0.600 |
| ED | 0.333 | 0.416 | 0.000 | 0.329 | 0.000 | 224.767 | 12 | 8 | 19 | 7 | 2 | 41 | 10 | 1.000 |
| TC | 0.513 | 0.513 | 0.504 | 0.287 | 0.259 | 36.458 | 39 | 0 | 0 | 40 | 1 | 2 | 16 | 1.000 |
| WT | 0.550 | 0.550 | 0.558 | 0.296 | 0.291 | 32.105 | 39 | 0 | 0 | 40 | 1 | 1 | 17 | 1.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00065-000, BraTS-PED-00072-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00117-000, BraTS-PED-00051-000, BraTS-PED-00144-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00023-000, BraTS-PED-00035-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00051-000, BraTS-PED-00072-000, BraTS-PED-00073-000
- TC: BraTS-PED-00117-000, BraTS-PED-00116-000, BraTS-PED-00019-000, BraTS-PED-00051-000, BraTS-PED-00023-000
- WT: BraTS-PED-00117-000, BraTS-PED-00116-000, BraTS-PED-00073-000, BraTS-PED-00051-000, BraTS-PED-00023-000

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
