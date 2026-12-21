# Scorecard

ckpt: `results/v18-12/resume_checkpoint_v18.pt` (epoch 11) · pred: `pred_post` · gate: wt · tta: False · scored 39 · failed 0
spacing: 39/39 cases had no spacing in the .pt; assumed 1 mm isotropic

| Region | Dice mean | Dice mean (GT present) | Dice median | NSD mean | NSD median | HD95 mean | GT present | both empty | empty-GT FP | TP | FN | FP | tiny GT | small det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ET | 0.249 | 0.290 | 0.096 | 0.209 | 0.096 | 204.896 | 30 | 1 | 8 | 21 | 5 | 67 | 18 | 0.400 |
| NET | 0.544 | 0.544 | 0.553 | 0.420 | 0.383 | 116.851 | 39 | 0 | 0 | 40 | 1 | 47 | 12 | 1.000 |
| CC | 0.487 | 0.235 | 0.001 | 0.487 | 0.004 | 188.191 | 17 | 15 | 7 | 3 | 6 | 160 | 26 | 0.000 |
| ED | 0.709 | 0.470 | 1.000 | 0.705 | 1.000 | 92.851 | 12 | 22 | 5 | 6 | 3 | 25 | 11 | 0.000 |
| TC | 0.603 | 0.603 | 0.635 | 0.449 | 0.430 | 111.326 | 39 | 0 | 0 | 40 | 2 | 36 | 20 | – |
| WT | 0.638 | 0.638 | 0.820 | 0.471 | 0.438 | 98.088 | 39 | 0 | 0 | 40 | 2 | 26 | 19 | – |

## Worst 5 cases per region (by lesion-wise Dice)

- ET: BraTS-PED-00013-000, BraTS-PED-00014-000, BraTS-PED-00065-000, BraTS-PED-00071-000, BraTS-PED-00072-000
- NET: BraTS-PED-00019-000, BraTS-PED-00099-000, BraTS-PED-00008-000, BraTS-PED-00038-000, BraTS-PED-00065-000
- CC: BraTS-PED-00023-000, BraTS-PED-00029-000, BraTS-PED-00035-000, BraTS-PED-00051-000, BraTS-PED-00060-000
- ED: BraTS-PED-00013-000, BraTS-PED-00023-000, BraTS-PED-00116-000, BraTS-PED-00127-000, BraTS-PED-00150-000
- TC: BraTS-PED-00019-000, BraTS-PED-00008-000, BraTS-PED-00207-000, BraTS-PED-00189-000, BraTS-PED-00065-000
- WT: BraTS-PED-00008-000, BraTS-PED-00207-000, BraTS-PED-00189-000, BraTS-PED-00065-000, BraTS-PED-00099-000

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
