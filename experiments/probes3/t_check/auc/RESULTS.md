# T check, AUC part: does the tumour-relative signal add CC-vs-NET information the network does not use?

Protocol: `../PROTOCOL-T-CHECK.md` (sha256 4b3d5847…bad4a, verified unchanged). This file covers its sections Data,
Region and features, and Tests. **Every number here is a held-out, patient-weighted voxel-AUC estimate. None comes
from `src/metrics/evaluate.py`, and none is a challenge score (lesion-wise Dice / NSD).**

Code: `t_auc.py` (`extract`, `fit lr`, `fit hgb`, `report`). Outputs: `checks.json` (per-case self-checks),
`features.npz` (2,815,625 sampled voxel rows), `results.json`, `tables.md`, logs `extract.log`, `fit_lr.log`, `fit_hgb.log`.

## Verdict (protocol "Reading", CC, logistic regression on predicted tumour): **Weak**

Primary contrast AUC(net+raw+rel) - AUC(net+raw) = **+0.0037 [-0.0069, +0.0130]**. The point estimate is above 0 and the
95% CI includes 0. The rel channels on their own carry CC-vs-NET signal: the control contrast AUC(raw+rel) - AUC(raw) is
+0.0351 [+0.0093, +0.0586]. But nearly all of that signal is already in the network's softmax plus the z-scored input.

## Self-checks (all 259 cases; none failed, so the run continued)
- Maps vs folds: 259 maps, 259 `val_ids` over the 5 cv5 folds; each case sits in `P0F{k}` for its own fold k. None missing, none extra.
- `shape` equals the cache image grid: 259/259.
- Map `gt` equals the cache label at `ix`: 259/259. Tumour voxels in the cache label outside `ix`: 0 in every case.
- D-019 post-processing (`src.pp_tune.apply_rule` with `CURRENT` = WT 200, comp NET/ET 100, CC 50, ED 400) of the
  full `raw` volume reproduces `post` at `ix` in 259/259, and gives 0 nonzero voxels outside `ix`.
- Voxels outside `ix` are background. `Evals/src/infer.py` `_reduced` keeps every voxel with p0 < 0.99, gt > 0 or post > 0.
  So outside `ix`, gt = 0 and post = 0 (both verified above), and p0 >= 0.99, which forces argmax = 0. Every stored voxel
  meets the rule (0 violations). The p values outside `ix` are not stored, so that last step follows from the code, not from a direct check.
- `raw` vs argmax of the stored float16 `p`: 232 voxels differ, in 100 cases (at most 9 per case). These are float16 ties or
  rounding; `raw` came from float32. T is taken as argmax(p), as the protocol says.
- Sum of `p`: minimum 0.0055. Sums below 0.99 occur only within 7 voxels of the volume edge (largest edge distance = 7) and
  never inside predicted tumour T (0 voxels). Renormalised before use, as the protocol says.
- Log floor: the cache's `lo` is 0, so clamp(raw, lo, hi) can be 0. rel uses max(clamped, 1e-3·hi). 751 sampled voxels hit
  the floor, 746 of them in BraTS-PED-00259-000; the other 5 cases have 1 each.

## Choices the protocol left open (fixed before any fit)
- Weights: each (patient, tissue) group has total weight 1 (w = 1 / sampled voxels), in both fitting and AUC. This makes
  each patient count once in the positive and once in the negative distribution. Fit weights are rescaled to mean 1, so
  LR's default C=1 acts as it would on an unweighted fit.
- Sampling: up to 3000 voxels per patient, tissue and region, using `np.random.default_rng(0)` once per case.
- Secondary region (GT tumour): GT tumour stands in for T both as the voxel set and in the rel median.
- LR = StandardScaler + LogisticRegression(max_iter=2000), weighted. HGB = HistGradientBoostingClassifier(random_state=0),
  default settings. Its automatic early stopping holds out a random 10% of voxels, not of patients.
- AUC is pooled over the held-out voxels of all 5 fold models. The bootstrap resamples patients (2000 draws, seed 0) and
  reuses the same draws for every feature set within a task, so the contrasts are paired. AUCs come from a
  patient-by-patient pair matrix, which was checked against `sklearn.roc_auc_score` with weights (difference < 1e-9).
- Sensitivity column (">=10 vox groups", point estimate only, no refit): drops (patient, tissue) groups with fewer than 10 voxels in the region.

## Results (held-out voxel AUC, patient-weighted, [95% patient-cluster bootstrap CI])

| region | task | learner | raw | raw+rel | net | net+raw | net+raw+rel |
|---|---|---|---|---|---|---|---|
| pred_tumour | CC_vs_NET | lr | 0.833 [0.795, 0.870] | 0.868 [0.833, 0.899] | 0.896 [0.865, 0.922] | 0.922 [0.899, 0.942] | 0.926 [0.903, 0.945] |
| pred_tumour | ED_vs_NET | lr | 0.638 [0.589, 0.687] | 0.634 [0.579, 0.687] | 0.785 [0.739, 0.829] | 0.791 [0.748, 0.834] | 0.787 [0.740, 0.831] |
| pred_tumour | ET_vs_NET | lr | 0.846 [0.822, 0.869] | 0.890 [0.873, 0.906] | 0.937 [0.923, 0.950] | 0.935 [0.920, 0.949] | 0.939 [0.925, 0.952] |
| gt_tumour | CC_vs_NET | lr | 0.847 [0.812, 0.879] | 0.881 [0.852, 0.907] | 0.889 [0.859, 0.916] | 0.924 [0.902, 0.943] | 0.930 [0.909, 0.948] |
| gt_tumour | ED_vs_NET | lr | 0.610 [0.565, 0.656] | 0.617 [0.566, 0.666] | 0.792 [0.749, 0.832] | 0.796 [0.755, 0.834] | 0.793 [0.751, 0.833] |
| gt_tumour | ET_vs_NET | lr | 0.847 [0.824, 0.870] | 0.892 [0.876, 0.906] | 0.934 [0.920, 0.946] | 0.934 [0.921, 0.947] | 0.940 [0.927, 0.951] |
| pred_tumour | CC_vs_NET | hgb | 0.840 [0.806, 0.871] | 0.891 [0.867, 0.914] | 0.879 [0.843, 0.909] | 0.896 [0.869, 0.921] | 0.913 [0.888, 0.936] |
| pred_tumour | ED_vs_NET | hgb | 0.604 [0.561, 0.645] | 0.676 [0.634, 0.715] | 0.771 [0.717, 0.819] | 0.773 [0.728, 0.818] | 0.781 [0.734, 0.825] |
| pred_tumour | ET_vs_NET | hgb | 0.840 [0.818, 0.861] | 0.898 [0.883, 0.912] | 0.935 [0.918, 0.949] | 0.931 [0.915, 0.946] | 0.936 [0.922, 0.950] |
| gt_tumour | CC_vs_NET | hgb | 0.846 [0.815, 0.874] | 0.890 [0.868, 0.912] | 0.868 [0.834, 0.900] | 0.903 [0.878, 0.925] | 0.912 [0.887, 0.934] |
| gt_tumour | ED_vs_NET | hgb | 0.610 [0.573, 0.646] | 0.674 [0.636, 0.710] | 0.781 [0.739, 0.819] | 0.776 [0.737, 0.814] | 0.793 [0.756, 0.830] |
| gt_tumour | ET_vs_NET | hgb | 0.840 [0.819, 0.861] | 0.898 [0.884, 0.911] | 0.930 [0.915, 0.943] | 0.928 [0.913, 0.942] | 0.937 [0.925, 0.949] |

| region | task | learner | primary (net+raw+rel) - (net+raw) | control (raw+rel) - raw | (net+raw) - net | primary, >=10 vox groups |
|---|---|---|---|---|---|---|
| pred_tumour | CC_vs_NET | lr | +0.0037 [-0.0069, +0.0130] | +0.0351 [+0.0093, +0.0586] | +0.0263 [+0.0052, +0.0492] | +0.0035 |
| pred_tumour | ED_vs_NET | lr | -0.0041 [-0.0179, +0.0090] | -0.0043 [-0.0273, +0.0186] | +0.0064 [-0.0071, +0.0192] | -0.0055 |
| pred_tumour | ET_vs_NET | lr | +0.0041 [-0.0004, +0.0092] | +0.0436 [+0.0286, +0.0583] | -0.0023 [-0.0057, +0.0008] | +0.0033 |
| gt_tumour | CC_vs_NET | lr | +0.0055 [+0.0017, +0.0098] | +0.0339 [+0.0185, +0.0499] | +0.0349 [+0.0133, +0.0586] | +0.0061 |
| gt_tumour | ED_vs_NET | lr | -0.0031 [-0.0134, +0.0073] | +0.0064 [-0.0186, +0.0299] | +0.0044 [-0.0064, +0.0147] | -0.0008 |
| gt_tumour | ET_vs_NET | lr | +0.0053 [+0.0014, +0.0093] | +0.0447 [+0.0312, +0.0575] | +0.0004 [-0.0031, +0.0041] | +0.0038 |
| pred_tumour | CC_vs_NET | hgb | +0.0164 [+0.0066, +0.0278] | +0.0512 [+0.0300, +0.0730] | +0.0176 [+0.0046, +0.0317] | +0.0162 |
| pred_tumour | ED_vs_NET | hgb | +0.0076 [-0.0103, +0.0261] | +0.0721 [+0.0361, +0.1092] | +0.0026 [-0.0191, +0.0240] | +0.0013 |
| pred_tumour | ET_vs_NET | hgb | +0.0055 [+0.0025, +0.0088] | +0.0581 [+0.0439, +0.0721] | -0.0041 [-0.0082, -0.0003] | +0.0031 |
| gt_tumour | CC_vs_NET | hgb | +0.0094 [-0.0007, +0.0203] | +0.0446 [+0.0271, +0.0637] | +0.0346 [+0.0160, +0.0561] | +0.0105 |
| gt_tumour | ED_vs_NET | hgb | +0.0170 [-0.0012, +0.0367] | +0.0647 [+0.0292, +0.0956] | -0.0048 [-0.0230, +0.0132] | +0.0108 |
| gt_tumour | ET_vs_NET | hgb | +0.0090 [+0.0040, +0.0148] | +0.0580 [+0.0446, +0.0710] | -0.0013 [-0.0050, +0.0025] | +0.0053 |

| region | task | patients | with positive tissue | with NET | voxels positive | voxels NET |
|---|---|---|---|---|---|---|
| pred_tumour | CC_vs_NET | 259 | 102 (84 with >=10) | 259 | 144105 | 752391 |
| pred_tumour | ED_vs_NET | 259 | 77 (55 with >=10) | 259 | 131556 | 752391 |
| pred_tumour | ET_vs_NET | 259 | 180 (169 with >=10) | 259 | 370343 | 752391 |
| gt_tumour | CC_vs_NET | 259 | 107 (86 with >=10) | 259 | 146804 | 761482 |
| gt_tumour | ED_vs_NET | 259 | 90 (61 with >=10) | 259 | 135775 | 761482 |
| gt_tumour | ET_vs_NET | 259 | 190 (175 with >=10) | 259 | 373169 | 761482 |

"patients" counts patients with at least one voxel of either tissue. Every patient has NET inside both regions.

## Reading
- **CC (primary): Weak.** On predicted tumour, rel adds +0.004 AUC beyond net+raw, with a CI that spans 0. On GT tumour
  (upper bound) the gain is +0.0055 [+0.0017, +0.0098]: the CI excludes 0, but the gain is small.
- The control contrast replicates the old in-sample claim's direction: rel helps when the network's output is absent
  (+0.034 to +0.035 with LR, both regions). The earlier test (in-sample, 220 cases, 0.905 to 0.926) most likely measured
  this kind of contrast, not the network-adjusted one. Its script was not found, so that is an inference.
- ED vs NET: no gain from rel under LR in either region. ET vs NET: +0.004 to +0.005, CI excludes 0 on GT tumour only.
- HGB (secondary) shows a larger CC primary gain on predicted tumour: +0.0164 [+0.0066, +0.0278]. But HGB fits worse than LR on
  these features. HGB net+raw+rel (0.913) sits below LR net+raw (0.922) and LR net (0.896 vs HGB 0.879). Its rel gain partly
  makes up for a weaker fit, so it does not change the verdict.
- Side finding, outside the protocol's contrasts: net+raw beats net for CC by +0.026 [+0.005, +0.049] (LR, predicted tumour).
  A linear readout of the input intensities improves on the softmax ranking for CC vs NET. Stage-2 relabelling without rel could test this.
