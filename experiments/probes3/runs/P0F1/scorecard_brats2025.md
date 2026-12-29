# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/P0F1/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

Mean lesion Dice 0.726 · mean lesion NSD 0.686 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.614 | 0.603 | 0.786 | 0.657 | 0.803 | 84.133 | 38 | 9 | 5 | 33 | 6 | 9 | 20 | 0.375 |
| NET | 0.757 | 0.757 | 0.889 | 0.699 | 0.766 | 24.856 | 52 | 0 | 0 | 52 | 1 | 4 | 12 | 0.750 |
| CC | 0.552 | 0.440 | 0.821 | 0.572 | 0.769 | 114.962 | 22 | 19 | 11 | 14 | 2 | 15 | 23 | 0.714 |
| ED | 0.769 | 0.650 | 1.000 | 0.761 | 1.000 | 57.519 | 20 | 27 | 5 | 10 | 1 | 10 | 20 | 1.000 |
| TC | 0.818 | 0.818 | 0.915 | 0.693 | 0.800 | 30.938 | 52 | 0 | 0 | 52 | 2 | 5 | 23 | 0.667 |
| WT | 0.845 | 0.845 | 0.936 | 0.732 | 0.819 | 29.779 | 52 | 0 | 0 | 52 | 2 | 5 | 21 | 0.667 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00037-000, BraTS-PED-00039-000, BraTS-PED-00066-000, BraTS-PED-00071-000, BraTS-PED-00115-000
- NET: BraTS-PED-00164-000, BraTS-PED-00019-000, BraTS-PED-00005-000, BraTS-PED-00021-000, BraTS-PED-00145-000
- CC: BraTS-PED-00010-000, BraTS-PED-00030-000, BraTS-PED-00035-000, BraTS-PED-00039-000, BraTS-PED-00066-000
- ED: BraTS-PED-00035-000, BraTS-PED-00066-000, BraTS-PED-00118-000, BraTS-PED-00125-000, BraTS-PED-00134-000
- TC: BraTS-PED-00164-000, BraTS-PED-00005-000, BraTS-PED-00145-000, BraTS-PED-00037-000, BraTS-PED-00134-000
- WT: BraTS-PED-00164-000, BraTS-PED-00005-000, BraTS-PED-00037-000, BraTS-PED-00134-000, BraTS-PED-00145-000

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
