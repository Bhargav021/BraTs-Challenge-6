# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/P0F3/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

Mean lesion Dice 0.743 · mean lesion NSD 0.698 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.724 | 0.712 | 0.797 | 0.771 | 0.896 | 49.800 | 36 | 12 | 4 | 32 | 2 | 9 | 4 | 1.000 |
| NET | 0.759 | 0.759 | 0.862 | 0.682 | 0.722 | 32.430 | 52 | 0 | 0 | 51 | 3 | 5 | 4 | 0.000 |
| CC | 0.588 | 0.502 | 0.779 | 0.610 | 0.805 | 113.809 | 23 | 19 | 10 | 16 | 3 | 17 | 10 | 0.750 |
| ED | 0.745 | 0.481 | 1.000 | 0.734 | 1.000 | 78.814 | 14 | 32 | 6 | 7 | 7 | 8 | 11 | 0.200 |
| TC | 0.814 | 0.814 | 0.912 | 0.680 | 0.718 | 35.254 | 52 | 0 | 0 | 51 | 4 | 5 | 7 | 0.000 |
| WT | 0.829 | 0.829 | 0.920 | 0.708 | 0.731 | 34.221 | 52 | 0 | 0 | 51 | 4 | 5 | 9 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00137-000, BraTS-PED-00144-000, BraTS-PED-00172-000, BraTS-PED-00179-000
- NET: BraTS-PED-00152-000, BraTS-PED-00155-000, BraTS-PED-00179-000, BraTS-PED-00095-000, BraTS-PED-00138-000
- CC: BraTS-PED-00058-000, BraTS-PED-00085-000, BraTS-PED-00087-000, BraTS-PED-00095-000, BraTS-PED-00130-000
- ED: BraTS-PED-00036-000, BraTS-PED-00085-000, BraTS-PED-00130-000, BraTS-PED-00144-000, BraTS-PED-00153-000
- TC: BraTS-PED-00152-000, BraTS-PED-00179-000, BraTS-PED-00155-000, BraTS-PED-00153-000, BraTS-PED-00095-000
- WT: BraTS-PED-00152-000, BraTS-PED-00179-000, BraTS-PED-00155-000, BraTS-PED-00153-000, BraTS-PED-00095-000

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
