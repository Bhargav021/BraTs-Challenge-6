# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/P0F0/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

Mean lesion Dice 0.683 · mean lesion NSD 0.632 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.537 | 0.588 | 0.680 | 0.554 | 0.705 | 101.952 | 39 | 5 | 8 | 35 | 4 | 13 | 11 | 0.692 |
| NET | 0.761 | 0.761 | 0.871 | 0.683 | 0.730 | 13.815 | 52 | 0 | 0 | 52 | 0 | 2 | 8 | – |
| CC | 0.569 | 0.408 | 0.850 | 0.580 | 0.846 | 126.514 | 21 | 21 | 10 | 14 | 5 | 19 | 11 | 0.571 |
| ED | 0.565 | 0.375 | 1.000 | 0.574 | 1.000 | 135.058 | 17 | 23 | 12 | 10 | 9 | 16 | 7 | 0.167 |
| TC | 0.817 | 0.817 | 0.922 | 0.681 | 0.756 | 21.141 | 52 | 0 | 0 | 52 | 1 | 4 | 17 | 0.000 |
| WT | 0.850 | 0.850 | 0.923 | 0.719 | 0.769 | 20.029 | 52 | 0 | 0 | 52 | 1 | 4 | 16 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00041-000, BraTS-PED-00044-000, BraTS-PED-00072-000, BraTS-PED-00078-000, BraTS-PED-00116-000
- NET: BraTS-PED-00034-000, BraTS-PED-00017-000, BraTS-PED-00167-000, BraTS-PED-00131-000, BraTS-PED-00102-000
- CC: BraTS-PED-00017-000, BraTS-PED-00041-000, BraTS-PED-00047-000, BraTS-PED-00059-000, BraTS-PED-00073-000
- ED: BraTS-PED-00002-000, BraTS-PED-00006-000, BraTS-PED-00041-000, BraTS-PED-00073-000, BraTS-PED-00076-000
- TC: BraTS-PED-00017-000, BraTS-PED-00102-000, BraTS-PED-00228-000, BraTS-PED-00006-000, BraTS-PED-00162-000
- WT: BraTS-PED-00228-000, BraTS-PED-00102-000, BraTS-PED-00162-000, BraTS-PED-00006-000, BraTS-PED-00127-000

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
