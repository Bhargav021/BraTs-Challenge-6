# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/P0F0/snapshots/ep006.pt` (epoch 6) · pred: `pred_post` · gate: none · tta: False · scored 2 · failed 0

Mean lesion Dice 0.376 · mean lesion NSD 0.368 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 187.000 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | – |
| NET | 0.079 | 0.079 | 0.079 | 0.066 | 0.066 | 274.371 | 2 | 0 | 0 | 2 | 0 | 7 | 0 | – |
| CC | 1.000 | – | 1.000 | 1.000 | 1.000 | 0.000 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | – |
| ED | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 187.000 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 0.000 |
| TC | 0.087 | 0.087 | 0.087 | 0.070 | 0.070 | 274.371 | 2 | 0 | 0 | 2 | 0 | 7 | 0 | – |
| WT | 0.087 | 0.087 | 0.087 | 0.070 | 0.070 | 274.371 | 2 | 0 | 0 | 2 | 0 | 7 | 0 | – |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00002-000, BraTS-PED-00006-000
- NET: BraTS-PED-00006-000, BraTS-PED-00002-000
- CC: BraTS-PED-00002-000, BraTS-PED-00006-000
- ED: BraTS-PED-00002-000, BraTS-PED-00006-000
- TC: BraTS-PED-00006-000, BraTS-PED-00002-000
- WT: BraTS-PED-00006-000, BraTS-PED-00002-000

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
