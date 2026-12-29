# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/tmp/pkg/results/b0/ep100.pt` (epoch 100) · pred: `pred_raw` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.698 · mean lesion NSD 0.662 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.565 | 0.601 | 0.704 | 0.616 | 0.779 | 97.314 | 30 | 4 | 5 | 25 | 3 | 10 | 15 | 0.714 |
| NET | 0.816 | 0.816 | 0.879 | 0.733 | 0.780 | 7.188 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.437 | 0.414 | 0.242 | 0.466 | 0.462 | 160.861 | 17 | 9 | 13 | 9 | 1 | 20 | 22 | 1.000 |
| ED | 0.622 | 0.439 | 1.000 | 0.638 | 1.000 | 118.937 | 12 | 18 | 9 | 6 | 3 | 17 | 10 | 0.333 |
| TC | 0.869 | 0.869 | 0.922 | 0.746 | 0.776 | 15.535 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.877 | 0.877 | 0.933 | 0.771 | 0.813 | 19.013 | 39 | 0 | 0 | 39 | 2 | 1 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00065-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00117-000, BraTS-PED-00144-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00144-000, BraTS-PED-00185-000
- CC: BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00071-000, BraTS-PED-00099-000, BraTS-PED-00127-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00185-000, BraTS-PED-00144-000, BraTS-PED-00019-000
- WT: BraTS-PED-00133-000, BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00008-000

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
