# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/F4/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.781 · mean lesion NSD 0.738 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.703 | 0.647 | 0.827 | 0.731 | 0.873 | 65.794 | 30 | 8 | 1 | 21 | 7 | 1 | 15 | 0.286 |
| NET | 0.835 | 0.835 | 0.897 | 0.753 | 0.793 | 6.259 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.581 | 0.450 | 1.000 | 0.608 | 1.000 | 117.513 | 17 | 15 | 7 | 7 | 3 | 10 | 22 | 0.600 |
| ED | 0.796 | 0.503 | 1.000 | 0.799 | 1.000 | 55.826 | 12 | 25 | 2 | 5 | 4 | 4 | 10 | 0.333 |
| TC | 0.878 | 0.878 | 0.920 | 0.754 | 0.784 | 14.643 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.891 | 0.891 | 0.928 | 0.781 | 0.804 | 13.979 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00144-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00140-000
- CC: BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000, BraTS-PED-00073-000
- ED: BraTS-PED-00008-000, BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00144-000, BraTS-PED-00263-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00019-000
- WT: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00099-000, BraTS-PED-00008-000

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
