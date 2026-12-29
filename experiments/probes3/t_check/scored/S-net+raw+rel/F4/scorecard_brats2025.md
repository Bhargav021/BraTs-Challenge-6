# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/P0F4/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 51 · failed 0

Mean lesion Dice 0.760 · mean lesion NSD 0.715 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.705 | 0.673 | 0.826 | 0.714 | 0.842 | 62.585 | 40 | 9 | 2 | 31 | 8 | 3 | 14 | 0.273 |
| NET | 0.777 | 0.777 | 0.868 | 0.713 | 0.771 | 18.398 | 51 | 0 | 0 | 51 | 0 | 4 | 11 | – |
| CC | 0.627 | 0.500 | 0.934 | 0.653 | 0.893 | 100.075 | 22 | 21 | 8 | 15 | 4 | 13 | 12 | 0.714 |
| ED | 0.733 | 0.469 | 1.000 | 0.723 | 1.000 | 89.247 | 20 | 28 | 3 | 5 | 9 | 7 | 16 | 0.143 |
| TC | 0.864 | 0.864 | 0.926 | 0.748 | 0.817 | 17.093 | 51 | 0 | 0 | 51 | 0 | 4 | 16 | – |
| WT | 0.852 | 0.852 | 0.920 | 0.743 | 0.789 | 23.919 | 51 | 0 | 0 | 51 | 2 | 4 | 15 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00016-000, BraTS-PED-00042-000, BraTS-PED-00052-000, BraTS-PED-00075-000, BraTS-PED-00084-000
- NET: BraTS-PED-00003-000, BraTS-PED-00128-000, BraTS-PED-00093-000, BraTS-PED-00156-000, BraTS-PED-00123-000
- CC: BraTS-PED-00003-000, BraTS-PED-00038-000, BraTS-PED-00042-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00003-000, BraTS-PED-00008-000, BraTS-PED-00093-000, BraTS-PED-00094-000, BraTS-PED-00101-000
- TC: BraTS-PED-00128-000, BraTS-PED-00123-000, BraTS-PED-00156-000, BraTS-PED-00093-000, BraTS-PED-00255-000
- WT: BraTS-PED-00128-000, BraTS-PED-00123-000, BraTS-PED-00156-000, BraTS-PED-00101-000, BraTS-PED-00093-000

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
