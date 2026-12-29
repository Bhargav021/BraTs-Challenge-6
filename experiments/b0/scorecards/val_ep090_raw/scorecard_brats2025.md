# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/tmp/pkg/results/b0/best_brats_v18.pt` (epoch 90) · pred: `pred_raw` · gate: none · tta: False · scored 39 · failed 0

Mean lesion Dice 0.704 · mean lesion NSD 0.667 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.573 | 0.611 | 0.677 | 0.638 | 0.779 | 91.818 | 30 | 2 | 7 | 25 | 3 | 9 | 15 | 0.714 |
| NET | 0.827 | 0.827 | 0.884 | 0.745 | 0.794 | 6.738 | 39 | 0 | 0 | 39 | 0 | 0 | 8 | 1.000 |
| CC | 0.472 | 0.377 | 0.340 | 0.489 | 0.478 | 155.814 | 17 | 7 | 15 | 9 | 1 | 19 | 22 | 1.000 |
| ED | 0.578 | 0.380 | 1.000 | 0.588 | 1.000 | 132.157 | 12 | 15 | 12 | 7 | 2 | 16 | 10 | 0.667 |
| TC | 0.877 | 0.877 | 0.924 | 0.756 | 0.792 | 14.730 | 39 | 0 | 0 | 39 | 2 | 0 | 16 | 0.000 |
| WT | 0.895 | 0.895 | 0.926 | 0.788 | 0.808 | 13.841 | 39 | 0 | 0 | 39 | 2 | 0 | 17 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00065-000, BraTS-PED-00116-000, BraTS-PED-00117-000, BraTS-PED-00144-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00140-000
- CC: BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00038-000, BraTS-PED-00050-000, BraTS-PED-00060-000
- ED: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00071-000, BraTS-PED-00073-000, BraTS-PED-00078-000
- TC: BraTS-PED-00116-000, BraTS-PED-00023-000, BraTS-PED-00144-000, BraTS-PED-00185-000, BraTS-PED-00133-000
- WT: BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00185-000, BraTS-PED-00008-000, BraTS-PED-00099-000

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
