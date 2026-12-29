# T check, scored proxy (PROTOCOL-T-CHECK.md "Reading": Scored proxy), 2026-12-27

Code: `tcheck_scored.py` and `score.sh`. Outputs: `checks.json`, `fit_info.json`, `stats.json`, `<arm>/F<k>/scorecard*.json`.

## Self-checks: all passed (259/259)
- Map `shape` matches the cache grid. Map `gt` matches the cache label at `ix`, and there is no label outside `ix`.
- The D-019 rule (WT 200; NET 100, ET 100, CC 50, ED 400) applied to `raw` reproduces `post`. It also reproduces P0 `pred_post`.
- Identity arm: P0 labels sent through my writer and scored by evaluate.py give a fold-0 `scorecard.json` and `scorecard_brats2025.json` byte-identical to `runs/P0F0`.
- Pooled P0 matches `results/P0.txt`. WT is exactly equal in every arm.
- T = `raw > 0`; the float16 argmax disagrees on 179 of 12.7M voxels. In `rel`, 4,339 voxels hit the 1e-3·hi floor.

## Scores (pooled out-of-fold, 259 cases, strict; global Dice / global NSD)

| arm | rare | checkpoint | ET | CC | ED | CC false-alarm cases |
|---|---|---|---|---|---|---|
| P0 as scored | 0.2772 | 0.4897 | 0.535 / 0.322 | 0.225 / 0.138 | 0.161 / 0.065 | 43 |
| S-net | 0.2676 | 0.4841 | 0.521 / 0.286 | 0.221 / 0.136 | 0.156 / 0.062 | 53 |
| S-net+raw | 0.2684 | 0.4845 | 0.522 / 0.289 | 0.226 / 0.144 | 0.151 / 0.061 | 52 |
| S-net+raw+rel | 0.2617 | 0.4815 | 0.523 / 0.290 | 0.220 / 0.142 | 0.143 / 0.055 | 56 |

WT global Dice is 0.884 in every arm. NET and TC are in `stats.json`.

## Contrasts (paired patient bootstrap, 2000 resamples, 95% CI)

| contrast | rare | checkpoint |
|---|---|---|
| **S-net+raw+rel − S-net (primary)** | −0.0059 [−0.0145, +0.0018] | −0.0026 [−0.0071, +0.0014] |
| S-net+raw − S-net | +0.0008 [−0.0050, +0.0062] | +0.0005 [−0.0024, +0.0032] |
| S-net+raw+rel − S-net+raw | −0.0067 [−0.0135, −0.0006] | −0.0030 [−0.0065, +0.0002] |
| S-net − P0 | −0.0096 [−0.0171, −0.0023] | −0.0056 [−0.0095, −0.0020] |

## Reading
- The tumour-relative channels give no scored gain, and the primary point estimate is negative.
- Adding rel on top of raw loses rare score; the CI excludes 0. It also costs ED (global Dice 0.151 to 0.143) and adds CC false alarms (52 to 56).
- The raw channels add nothing over log p.
- Refitting the decision alone loses to P0 and adds 10 CC false-alarm cases.

Caveat (estimate): the fitting design, not the features, likely causes part of the loss. The fit caps each patient at 3000 voxels per tissue, so it over-weights rare tissue relative to its real share of T. Inside T, the refit predicts more ET (1.40M to 1.65M voxels) and more CC (0.52M to 0.60–0.63M); GT has 1.41M and 0.54M. The shift is shared by all three arms, so the arm-vs-arm contrasts are fair. S-net − P0 overstates what a refit with the prior corrected would cost; that variant was not run.

Nothing failed or was skipped. The HGB secondary and the GT-tumour region belong to the AUC part.
