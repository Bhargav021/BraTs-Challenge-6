# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/P0F2/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

Mean lesion Dice 0.749 · mean lesion NSD 0.698 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.616 | 0.649 | 0.741 | 0.642 | 0.774 | 86.834 | 37 | 8 | 7 | 29 | 4 | 15 | 19 | 0.636 |
| NET | 0.782 | 0.782 | 0.867 | 0.696 | 0.748 | 24.111 | 52 | 0 | 0 | 51 | 0 | 6 | 6 | – |
| CC | 0.641 | 0.543 | 0.971 | 0.664 | 0.972 | 89.898 | 19 | 23 | 10 | 15 | 1 | 14 | 12 | 1.000 |
| ED | 0.806 | 0.521 | 1.000 | 0.803 | 1.000 | 48.289 | 19 | 32 | 1 | 8 | 5 | 7 | 13 | 0.000 |
| TC | 0.814 | 0.814 | 0.906 | 0.681 | 0.740 | 28.920 | 52 | 0 | 0 | 52 | 2 | 6 | 12 | 0.000 |
| WT | 0.834 | 0.834 | 0.911 | 0.705 | 0.745 | 30.334 | 52 | 0 | 0 | 52 | 2 | 9 | 14 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00022-000, BraTS-PED-00043-000, BraTS-PED-00077-000, BraTS-PED-00124-000, BraTS-PED-00160-000
- NET: BraTS-PED-00097-000, BraTS-PED-00188-000, BraTS-PED-00100-000, BraTS-PED-00022-000, BraTS-PED-00147-000
- CC: BraTS-PED-00022-000, BraTS-PED-00043-000, BraTS-PED-00046-000, BraTS-PED-00068-000, BraTS-PED-00070-000
- ED: BraTS-PED-00015-000, BraTS-PED-00022-000, BraTS-PED-00046-000, BraTS-PED-00147-000, BraTS-PED-00174-000
- TC: BraTS-PED-00022-000, BraTS-PED-00063-000, BraTS-PED-00188-000, BraTS-PED-00141-000, BraTS-PED-00147-000
- WT: BraTS-PED-00147-000, BraTS-PED-00022-000, BraTS-PED-00063-000, BraTS-PED-00188-000, BraTS-PED-00174-000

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
