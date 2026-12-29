# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/working/P0F0/snapshots/ep072.pt` (epoch 72) · pred: `pred_post` · gate: none · tta: False · scored 52 · failed 0

Mean lesion Dice 0.678 · mean lesion NSD 0.627 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.533 | 0.583 | 0.685 | 0.553 | 0.716 | 109.187 | 39 | 5 | 8 | 34 | 5 | 12 | 11 | 0.615 |
| NET | 0.769 | 0.769 | 0.872 | 0.694 | 0.733 | 10.242 | 52 | 0 | 0 | 52 | 0 | 1 | 8 | – |
| CC | 0.528 | 0.356 | 0.656 | 0.535 | 0.692 | 139.502 | 21 | 20 | 11 | 14 | 5 | 20 | 11 | 0.571 |
| ED | 0.573 | 0.341 | 1.000 | 0.580 | 1.000 | 136.397 | 17 | 24 | 11 | 8 | 11 | 15 | 7 | 0.000 |
| TC | 0.816 | 0.816 | 0.922 | 0.680 | 0.756 | 21.212 | 52 | 0 | 0 | 52 | 1 | 4 | 17 | 0.000 |
| WT | 0.850 | 0.850 | 0.923 | 0.719 | 0.769 | 20.029 | 52 | 0 | 0 | 52 | 1 | 4 | 16 | 0.000 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00041-000, BraTS-PED-00044-000, BraTS-PED-00072-000, BraTS-PED-00076-000, BraTS-PED-00078-000
- NET: BraTS-PED-00034-000, BraTS-PED-00017-000, BraTS-PED-00167-000, BraTS-PED-00131-000, BraTS-PED-00006-000
- CC: BraTS-PED-00017-000, BraTS-PED-00041-000, BraTS-PED-00047-000, BraTS-PED-00059-000, BraTS-PED-00073-000
- ED: BraTS-PED-00002-000, BraTS-PED-00006-000, BraTS-PED-00017-000, BraTS-PED-00041-000, BraTS-PED-00073-000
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
