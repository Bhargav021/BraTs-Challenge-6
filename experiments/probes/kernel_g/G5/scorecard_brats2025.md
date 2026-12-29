# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/G5/snapshots/ep010.pt` (epoch 10) · pred: `pred_post` · gate: none · tta: False · scored 8 · failed 0

Mean lesion Dice 0.905 · mean lesion NSD 0.918 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.893 | 0.893 | 0.895 | 0.933 | 0.946 | 1.994 | 8 | 0 | 0 | 8 | 0 | 0 | 3 | – |
| NET | 0.875 | 0.875 | 0.894 | 0.921 | 0.927 | 2.877 | 8 | 0 | 0 | 8 | 0 | 0 | 6 | – |
| CC | 0.923 | 0.923 | 0.936 | 0.945 | 0.945 | 2.264 | 8 | 0 | 0 | 8 | 0 | 0 | 4 | – |
| ED | 0.803 | 0.803 | 0.923 | 0.830 | 0.944 | 49.521 | 8 | 0 | 0 | 9 | 2 | 0 | 6 | 0.333 |
| TC | 0.966 | 0.966 | 0.966 | 0.938 | 0.939 | 1.868 | 8 | 0 | 0 | 8 | 0 | 0 | 7 | – |
| WT | 0.968 | 0.968 | 0.967 | 0.942 | 0.945 | 1.557 | 8 | 0 | 0 | 8 | 0 | 0 | 5 | – |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00036-000, BraTS-PED-00017-000, BraTS-PED-00031-000, BraTS-PED-00091-000, BraTS-PED-00028-000
- NET: BraTS-PED-00091-000, BraTS-PED-00028-000, BraTS-PED-00034-000, BraTS-PED-00031-000, BraTS-PED-00032-000
- CC: BraTS-PED-00034-000, BraTS-PED-00017-000, BraTS-PED-00009-000, BraTS-PED-00091-000, BraTS-PED-00031-000
- ED: BraTS-PED-00036-000, BraTS-PED-00032-000, BraTS-PED-00031-000, BraTS-PED-00009-000, BraTS-PED-00017-000
- TC: BraTS-PED-00091-000, BraTS-PED-00036-000, BraTS-PED-00009-000, BraTS-PED-00028-000, BraTS-PED-00034-000
- WT: BraTS-PED-00028-000, BraTS-PED-00034-000, BraTS-PED-00017-000, BraTS-PED-00031-000, BraTS-PED-00036-000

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
