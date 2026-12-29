# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/R5/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.714 · mean lesion NSD 0.658 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.506 | 0.558 | 0.704 | 0.538 | 0.726 | 115.820 | 30 | 3 | 6 | 23 | 5 | 12 | 15 | 0.429 |
| NET | 0.810 | 0.810 | 0.864 | 0.714 | 0.756 | 11.071 | 39 | 0 | 0 | 39 | 0 | 1 | 8 | 1.000 |
| CC | 0.456 | 0.516 | 0.349 | 0.470 | 0.373 | 175.063 | 17 | 9 | 13 | 7 | 3 | 22 | 22 | 0.600 |
| ED | 0.759 | 0.551 | 1.000 | 0.758 | 1.000 | 69.350 | 12 | 23 | 4 | 6 | 3 | 6 | 10 | 0.667 |
| TC | 0.861 | 0.861 | 0.917 | 0.715 | 0.752 | 19.060 | 39 | 0 | 0 | 39 | 2 | 1 | 16 | 0.000 |
| WT | 0.890 | 0.890 | 0.921 | 0.756 | 0.773 | 13.337 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00117-000
- NET: BraTS-PED-00019-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00099-000, BraTS-PED-00035-000
- CC: BraTS-PED-00008-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000, BraTS-PED-00065-000
- ED: BraTS-PED-00071-000, BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00140-000, BraTS-PED-00144-000
- TC: BraTS-PED-00144-000, BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00019-000, BraTS-PED-00140-000
- WT: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00099-000, BraTS-PED-00117-000, BraTS-PED-00185-000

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
