# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `?` (epoch ?) · pred: `pred_post` · gate: ? · tta: ? · scored 39 · failed 0

Mean lesion Dice 0.285 · mean lesion NSD 0.235 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.314 | 0.408 | 0.245 | 0.374 | 0.350 | 168.874 | 30 | 0 | 9 | 25 | 3 | 30 | 15 | 0.714 |
| NET | 0.363 | 0.363 | 0.383 | 0.300 | 0.291 | 53.378 | 39 | 0 | 0 | 39 | 0 | 6 | 8 | 1.000 |
| CC | 0.120 | 0.157 | 0.000 | 0.133 | 0.000 | 307.326 | 17 | 2 | 20 | 5 | 5 | 100 | 22 | 0.200 |
| ED | 0.097 | 0.147 | 0.000 | 0.089 | 0.000 | 320.054 | 12 | 2 | 25 | 5 | 4 | 68 | 10 | 0.333 |
| TC | 0.398 | 0.398 | 0.363 | 0.251 | 0.232 | 55.357 | 39 | 0 | 0 | 40 | 1 | 7 | 16 | 1.000 |
| WT | 0.419 | 0.419 | 0.389 | 0.262 | 0.260 | 45.998 | 39 | 0 | 0 | 40 | 1 | 4 | 17 | 1.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00072-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00117-000, BraTS-PED-00051-000, BraTS-PED-00060-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00035-000, BraTS-PED-00038-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00029-000, BraTS-PED-00050-000
- TC: BraTS-PED-00117-000, BraTS-PED-00116-000, BraTS-PED-00051-000, BraTS-PED-00065-000, BraTS-PED-00023-000
- WT: BraTS-PED-00117-000, BraTS-PED-00116-000, BraTS-PED-00051-000, BraTS-PED-00023-000, BraTS-PED-00140-000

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
