# Scorecard

ckpt: `results/v18-12/resume_checkpoint_v18.pt` (epoch 11) · pred: `pred_post` · gate: none · tta: False · scored 39 · failed 0
spacing: 39/39 cases had no spacing in the .pt; assumed 1 mm isotropic

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.230 | 0.266 | 0.096 | 0.194 | 0.074 | 219.238 | 30 | 1 | 8 | 21 | 5 | 81 | 18 | 0.400 |
| NET | 0.544 | 0.544 | 0.638 | 0.391 | 0.424 | 116.216 | 39 | 0 | 0 | 40 | 1 | 52 | 12 | 1.000 |
| CC | 0.103 | 0.060 | 0.000 | 0.104 | 0.000 | 325.274 | 17 | 3 | 19 | 5 | 4 | 208 | 26 | 0.500 |
| ED | 0.674 | 0.359 | 1.000 | 0.673 | 1.000 | 113.998 | 12 | 22 | 5 | 6 | 3 | 53 | 11 | 0.000 |
| TC | 0.568 | 0.568 | 0.452 | 0.389 | 0.350 | 128.202 | 39 | 0 | 0 | 40 | 2 | 42 | 20 | – |
| WT | 0.582 | 0.582 | 0.452 | 0.400 | 0.364 | 124.475 | 39 | 0 | 0 | 40 | 2 | 36 | 19 | – |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00072-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00008-000, BraTS-PED-00038-000, BraTS-PED-00065-000
- CC: BraTS-PED-00008-000, BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00029-000, BraTS-PED-00035-000
- ED: BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00078-000, BraTS-PED-00116-000, BraTS-PED-00127-000
- TC: BraTS-PED-00019-000, BraTS-PED-00008-000, BraTS-PED-00207-000, BraTS-PED-00189-000, BraTS-PED-00219-000
- WT: BraTS-PED-00008-000, BraTS-PED-00207-000, BraTS-PED-00189-000, BraTS-PED-00219-000, BraTS-PED-00065-000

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
