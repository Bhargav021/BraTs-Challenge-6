# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep085.pt` (epoch 85) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.743 · mean lesion NSD 0.705 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.650 | 0.645 | 0.820 | 0.694 | 0.825 | 75.659 | 30 | 6 | 3 | 22 | 6 | 4 | 15 | 0.429 |
| NET | 0.825 | 0.825 | 0.889 | 0.745 | 0.799 | 10.869 | 39 | 0 | 0 | 39 | 0 | 1 | 8 | 1.000 |
| CC | 0.562 | 0.525 | 0.850 | 0.584 | 0.849 | 126.762 | 17 | 13 | 9 | 7 | 3 | 12 | 22 | 0.600 |
| ED | 0.708 | 0.468 | 1.000 | 0.715 | 1.000 | 83.795 | 12 | 22 | 5 | 5 | 4 | 7 | 10 | 0.333 |
| TC | 0.853 | 0.853 | 0.929 | 0.738 | 0.759 | 23.958 | 39 | 0 | 0 | 39 | 2 | 2 | 16 | 0.000 |
| WT | 0.859 | 0.859 | 0.936 | 0.756 | 0.803 | 27.805 | 39 | 0 | 0 | 39 | 2 | 3 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00071-000, BraTS-PED-00116-000, BraTS-PED-00144-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00140-000, BraTS-PED-00185-000
- CC: BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00060-000, BraTS-PED-00073-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00140-000
- TC: BraTS-PED-00144-000, BraTS-PED-00038-000, BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00019-000
- WT: BraTS-PED-00144-000, BraTS-PED-00038-000, BraTS-PED-00023-000, BraTS-PED-00127-000, BraTS-PED-00116-000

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
