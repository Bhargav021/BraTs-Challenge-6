# Scorecard

ckpt: `/home/bhargav/BraTS2025/BraTs-Challenge-6/Evals/repo/results/v18_l4_calib_r2/best_brats_v18.pt` (epoch 8) · pred: `pred_post` · gate: wt · tta: False · scored 39 · failed 0
spacing: 39/39 cases had no spacing in the .pt; assumed 1 mm isotropic

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.385 | 0.200 | 0.000 | 0.385 | 0.000 | 230.154 | 30 | 9 | 0 | 0 | 26 | 0 | 18 | 0.000 |
| NET | 0.570 | 0.570 | 0.593 | 0.361 | 0.332 | 95.470 | 39 | 0 | 0 | 39 | 2 | 20 | 12 | 1.000 |
| CC | 0.769 | 0.471 | 1.000 | 0.769 | 1.000 | 86.308 | 17 | 22 | 0 | 0 | 9 | 0 | 26 | 0.000 |
| ED | 0.821 | 0.417 | 1.000 | 0.821 | 1.000 | 67.128 | 12 | 27 | 0 | 0 | 9 | 0 | 11 | 0.000 |
| TC | 0.614 | 0.614 | 0.749 | 0.387 | 0.378 | 94.227 | 39 | 0 | 0 | 39 | 3 | 19 | 20 | – |
| WT | 0.624 | 0.624 | 0.749 | 0.393 | 0.378 | 94.096 | 39 | 0 | 0 | 39 | 3 | 19 | 19 | – |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00014-000, BraTS-PED-00019-000, BraTS-PED-00023-000, BraTS-PED-00029-000, BraTS-PED-00035-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00140-000, BraTS-PED-00038-000, BraTS-PED-00029-000
- CC: BraTS-PED-00019-000, BraTS-PED-00029-000, BraTS-PED-00051-000, BraTS-PED-00073-000, BraTS-PED-00089-000
- ED: BraTS-PED-00019-000, BraTS-PED-00023-000, BraTS-PED-00035-000, BraTS-PED-00089-000, BraTS-PED-00116-000
- TC: BraTS-PED-00140-000, BraTS-PED-00099-000, BraTS-PED-00019-000, BraTS-PED-00038-000, BraTS-PED-00242-000
- WT: BraTS-PED-00140-000, BraTS-PED-00099-000, BraTS-PED-00038-000, BraTS-PED-00242-000, BraTS-PED-00127-000

## Conventions

- dil_iter: 3
- dil_structure: generate_binary_structure(3,2)
- connectivity: 26
- min_vol_mm3: 50.0
- min_vol_rule: GT lesions with vol_mm3 <= 50 dropped
- nsd_tol_mm: 1.0
- hd95_penalty: 374.0
- both_empty: dice=1, nsd=1, hd95=0
- empty_gt_with_pred: dice=0, nsd=0, hd95=374
- score: sum(lesion dice) / (n_gt_kept + n_fp)
- source: BraTS-2023-Metrics metrics.py PED; 2025 unconfirmed
