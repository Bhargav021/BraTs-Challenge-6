# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/R6/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.678 · mean lesion NSD 0.622 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.541 | 0.604 | 0.703 | 0.576 | 0.715 | 105.106 | 30 | 3 | 6 | 23 | 5 | 10 | 15 | 0.429 |
| NET | 0.805 | 0.805 | 0.864 | 0.709 | 0.717 | 11.220 | 39 | 0 | 0 | 39 | 0 | 1 | 8 | 1.000 |
| CC | 0.212 | 0.369 | 0.000 | 0.217 | 0.000 | 260.721 | 17 | 2 | 20 | 8 | 2 | 34 | 22 | 0.800 |
| ED | 0.773 | 0.514 | 1.000 | 0.773 | 1.000 | 64.400 | 12 | 24 | 3 | 5 | 4 | 6 | 10 | 0.333 |
| TC | 0.861 | 0.861 | 0.912 | 0.715 | 0.721 | 19.400 | 39 | 0 | 0 | 39 | 2 | 1 | 16 | 0.000 |
| WT | 0.876 | 0.876 | 0.916 | 0.745 | 0.775 | 18.496 | 39 | 0 | 0 | 39 | 2 | 1 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00127-000, BraTS-PED-00140-000, BraTS-PED-00144-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00023-000, BraTS-PED-00035-000
- ED: BraTS-PED-00008-000, BraTS-PED-00116-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00185-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00127-000, BraTS-PED-00185-000, BraTS-PED-00019-000
- WT: BraTS-PED-00023-000, BraTS-PED-00127-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00117-000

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
