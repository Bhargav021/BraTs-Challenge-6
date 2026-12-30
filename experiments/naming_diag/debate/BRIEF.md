# Problem brief: why CC (cyst) and ED (edema) fail in BraTS-PEDs P0 (2026-12-29)

Base: P0, plain nnU-Net, 5 folds, 259 patients, out-of-fold (OOF). Strict scorer: rare_score (ET, CC, ED) 0.2772; CC global Dice 0.225, ED 0.161.
Read first: /home/bhargav/BraTS2025/BraTS/docs/FINDINGS.md (ledger, "Closed levers"), then MAP.md in that folder. Code: /home/bhargav/BraTS2025/BraTs-Challenge-6
(CODEMAP.md, src/models/plain_unet.py, src/data/preprocess.py `normalize`, codebase/Bratsv18.py `IntensityAugmentation` l.905, `_sample_nnunet`, `soft_dice_loss` l.1894, `sliding_window_inference` l.2027).

## Measured today (exploratory estimates on OOF patients; margin = log p(tissue) - log p(NET))
1. Naming inside the found tumour is the loss: perfect names +0.299 rare_score, perfect outline +0.011 (ledger).
2. Ranking inside one patient is good, the cut is wrong. Median within-patient AUC: CC 0.962, ED 0.868, ET 0.975. Balanced accuracy at the network's cut against
   the patient's own best cut (oracle): CC 0.738 / 0.916, ED 0.659 / 0.816, ET 0.876 / 0.930. Best cut, 10th/50th/90th percentile in logits: CC -11.8/-7.5/-2.1, ED -10.9/-5.7/+1.6.
3. ED also lacks signal: within-patient AUC under 0.7 in 22% of ED patients (CC 8%).
4. Predicted/true volume per patient, 10th to 90th percentile: CC 0 to 9.9, ED 0.03 to 5.7. Pooled ratios are near 0.8 to 0.9, so this is not one global bias.
5. The patient shift is SHARED: two networks (B0 lineage and P0), different starts and mostly shared training patients, both without this patient: correlation of the
   patient-median margin 0.92 (CC in cyst, n=11), 0.96 (ED in edema, n=7), 0.75 and 0.81 inside NET (n=39). Averaging them: rare_score -0.023 [-0.062, +0.009] against the better one.
   So: not seed noise. It is input information, training distribution, objective, or labels.
6. Train against new patients: CC vs NET AUC 0.981 / 0.859 (ledger). Raw input added to the network output helps CC AUC +0.026 but gives no scored gain (ledger).
7. Patient-level detection from the 95th percentile margin: AUC CC 0.867, ED 0.885. Medians overlap: a present patient's lower quartile (-2.8 CC, -1.5 ED) lies above most absent patients (upper quartile -3.8, -2.5).
Pending: spatial scale of the naming error; layer-by-layer readout.

## Limits
- Laptop CPU: 4 cores/8 threads, about 5 GB free. One 128^3 forward pass is about 25 s. All P0 checkpoints and OOF softmax maps are local. GPU: Kaggle 2xT4, about 30 h a week, about 3.85 h per fold.
- No BraTS-PEDs 2026 data. No skull-stripped training data. Patient-level folds only. Never tune on the scored patients (cross-fit).
- Detectable effect: about +0.037 to +0.05 rare_score with 5 retrained folds; post-hoc CPU arms on fixed maps are more sensitive (case bootstrap over 259).
- A half-data study is running on Kaggle; its scores are sealed. Do not look at them.

## Added 22:55: scale of the naming error (strict scorer functions, 259 OOF cases, exploratory)
8. One global offset per tissue, cross-fitted: CC -0.0019 [-0.0052, +0.0011], ED +0.0048 [-0.0010, +0.0118], ET (-1.5) +0.0042 [+0.0008, +0.0079] rare_score. No useful gain from a global cut for CC or ED.
9. True majority name for each predicted piece: +0.057 [+0.039, +0.073]. True majority name per 4 / 8 / 16 voxel block: +0.112 / +0.017 / -0.084. Tissues are fine-grained; a coarse
   (region-level, 8 voxels or more) naming fix cannot reach the ceiling even if perfect.
10. True names only inside a band of about 2 to 3 voxels around tissue borders: +0.228. DO NOT read this as "it is a contour problem": the band holds 78% of all true CC voxels and 76% of the
   misnamed ones (ED 82% / 85%, ET 93% / 92%). Errors are not concentrated at borders; the tissues are thin. The test neither supports nor rules out contour methods.
11. The oracle cuts in fact 2 are balanced accuracy, not Dice; ledger A10 gives the Dice value of an oracle cut: CC +0.125, ED +0.158 (n = 11 and 7).
