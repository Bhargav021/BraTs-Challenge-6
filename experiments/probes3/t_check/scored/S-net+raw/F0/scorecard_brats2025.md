# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/P0F0/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

Mean lesion Dice 0.685 · mean lesion NSD 0.634 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.527 | 0.575 | 0.676 | 0.545 | 0.705 | 112.632 | 39 | 5 | 8 | 33 | 6 | 13 | 11 | 0.538 |
| NET | 0.771 | 0.771 | 0.875 | 0.695 | 0.737 | 10.217 | 52 | 0 | 0 | 52 | 0 | 1 | 8 | – |
| CC | 0.547 | 0.355 | 0.740 | 0.556 | 0.698 | 134.502 | 21 | 21 | 10 | 13 | 6 | 18 | 11 | 0.429 |
| ED | 0.597 | 0.415 | 1.000 | 0.609 | 1.000 | 121.040 | 17 | 24 | 11 | 10 | 9 | 14 | 7 | 0.167 |
| TC | 0.817 | 0.817 | 0.922 | 0.683 | 0.756 | 21.172 | 52 | 0 | 0 | 52 | 1 | 4 | 17 | 0.000 |
| WT | 0.850 | 0.850 | 0.923 | 0.719 | 0.769 | 20.029 | 52 | 0 | 0 | 52 | 1 | 4 | 16 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00041-000, BraTS-PED-00044-000, BraTS-PED-00072-000, BraTS-PED-00076-000, BraTS-PED-00078-000
- NET: BraTS-PED-00034-000, BraTS-PED-00017-000, BraTS-PED-00167-000, BraTS-PED-00131-000, BraTS-PED-00006-000
- CC: BraTS-PED-00017-000, BraTS-PED-00041-000, BraTS-PED-00047-000, BraTS-PED-00059-000, BraTS-PED-00073-000
- ED: BraTS-PED-00002-000, BraTS-PED-00006-000, BraTS-PED-00041-000, BraTS-PED-00073-000, BraTS-PED-00076-000
- TC: BraTS-PED-00017-000, BraTS-PED-00102-000, BraTS-PED-00228-000, BraTS-PED-00006-000, BraTS-PED-00162-000
- WT: BraTS-PED-00228-000, BraTS-PED-00102-000, BraTS-PED-00162-000, BraTS-PED-00006-000, BraTS-PED-00127-000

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
