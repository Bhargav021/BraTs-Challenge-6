# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/F8/snapshots/ep012.pt` (epoch 12) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.753 · mean lesion NSD 0.710 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.661 | 0.627 | 0.817 | 0.697 | 0.838 | 67.456 | 30 | 7 | 2 | 23 | 5 | 3 | 15 | 0.429 |
| NET | 0.826 | 0.826 | 0.886 | 0.746 | 0.790 | 6.432 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.581 | 0.451 | 1.000 | 0.608 | 1.000 | 122.154 | 17 | 15 | 7 | 7 | 3 | 11 | 22 | 0.600 |
| ED | 0.674 | 0.439 | 1.000 | 0.670 | 1.000 | 103.294 | 12 | 21 | 6 | 5 | 4 | 9 | 10 | 0.333 |
| TC | 0.880 | 0.880 | 0.925 | 0.756 | 0.788 | 14.534 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.895 | 0.895 | 0.933 | 0.782 | 0.794 | 13.474 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00071-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00117-000, BraTS-PED-00144-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00035-000
- CC: BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00060-000, BraTS-PED-00071-000, BraTS-PED-00073-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00050-000, BraTS-PED-00116-000, BraTS-PED-00127-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00008-000
- WT: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00008-000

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
