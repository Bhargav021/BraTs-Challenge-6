# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/P0F4/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 51 · failed 0

Mean lesion Dice 0.773 · mean lesion NSD 0.731 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.723 | 0.672 | 0.833 | 0.736 | 0.845 | 55.279 | 40 | 10 | 1 | 31 | 8 | 2 | 14 | 0.273 |
| NET | 0.775 | 0.775 | 0.868 | 0.711 | 0.771 | 18.255 | 51 | 0 | 0 | 51 | 0 | 4 | 11 | – |
| CC | 0.664 | 0.495 | 1.000 | 0.693 | 1.000 | 84.671 | 22 | 23 | 6 | 14 | 5 | 10 | 12 | 0.571 |
| ED | 0.761 | 0.541 | 1.000 | 0.754 | 1.000 | 71.888 | 20 | 28 | 3 | 7 | 7 | 5 | 16 | 0.286 |
| TC | 0.864 | 0.864 | 0.926 | 0.747 | 0.803 | 17.016 | 51 | 0 | 0 | 51 | 0 | 4 | 16 | – |
| WT | 0.852 | 0.852 | 0.920 | 0.743 | 0.789 | 23.919 | 51 | 0 | 0 | 51 | 2 | 4 | 15 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00016-000, BraTS-PED-00042-000, BraTS-PED-00075-000, BraTS-PED-00084-000, BraTS-PED-00175-000
- NET: BraTS-PED-00003-000, BraTS-PED-00128-000, BraTS-PED-00093-000, BraTS-PED-00156-000, BraTS-PED-00123-000
- CC: BraTS-PED-00003-000, BraTS-PED-00038-000, BraTS-PED-00042-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00003-000, BraTS-PED-00093-000, BraTS-PED-00094-000, BraTS-PED-00101-000, BraTS-PED-00104-000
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
