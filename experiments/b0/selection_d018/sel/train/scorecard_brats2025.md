# Scorecard: BraTS 2025 PED (leaderboard comparison only)

ckpt: `/kaggle/input/datasets/lbhargav0914/b0-snapshots-50-100/ep095.pt` (epoch 95) · pred: `pred_post` · gate: none · tta: False · scored 220 · failed 0

Mean lesion Dice 0.823 · mean lesion NSD 0.786 (both-empty = 1, as the 2025 scorer does)

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.721 | 0.742 | 0.840 | 0.761 | 0.911 | 58.940 | 160 | 40 | 20 | 143 | 13 | 31 | 53 | 0.721 |
| NET | 0.864 | 0.864 | 0.905 | 0.796 | 0.822 | 10.921 | 220 | 0 | 0 | 220 | 2 | 6 | 33 | 0.600 |
| CC | 0.783 | 0.680 | 1.000 | 0.798 | 1.000 | 54.717 | 90 | 111 | 19 | 67 | 12 | 29 | 46 | 0.645 |
| ED | 0.769 | 0.670 | 1.000 | 0.761 | 1.000 | 70.171 | 78 | 117 | 25 | 51 | 11 | 44 | 57 | 0.353 |
| TC | 0.904 | 0.904 | 0.933 | 0.801 | 0.836 | 12.020 | 220 | 0 | 0 | 221 | 5 | 7 | 59 | 0.429 |
| WT | 0.899 | 0.899 | 0.935 | 0.801 | 0.834 | 15.973 | 220 | 0 | 0 | 221 | 7 | 10 | 58 | 0.333 |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00006-000, BraTS-PED-00016-000, BraTS-PED-00025-000, BraTS-PED-00039-000, BraTS-PED-00042-000
- NET: BraTS-PED-00141-000, BraTS-PED-00094-000, BraTS-PED-00093-000, BraTS-PED-00147-000, BraTS-PED-00102-000
- CC: BraTS-PED-00003-000, BraTS-PED-00021-000, BraTS-PED-00030-000, BraTS-PED-00039-000, BraTS-PED-00043-000
- ED: BraTS-PED-00002-000, BraTS-PED-00039-000, BraTS-PED-00040-000, BraTS-PED-00047-000, BraTS-PED-00057-000
- TC: BraTS-PED-00179-000, BraTS-PED-00063-000, BraTS-PED-00102-000, BraTS-PED-00006-000, BraTS-PED-00147-000
- WT: BraTS-PED-00179-000, BraTS-PED-00063-000, BraTS-PED-00123-000, BraTS-PED-00102-000, BraTS-PED-00006-000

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
