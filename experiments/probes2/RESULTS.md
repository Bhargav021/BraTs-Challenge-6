# Probe round 2 results (2026-12-24)

Rules: `BraTS/docs/PROBE-PROTOCOL-2.md`, frozen before the first run, no amendments. Scores: `evaluate.py`, strict scorecard, 39 val
cases, last epoch, D-019 post-processing. All six runs valid: 12 epochs, at least 5,277 of 5,280 updates, at most 3 skipped steps,
no load errors, 39 of 39 cases, one code hash, one start-weight hash. Kernels `probes-2a` (138 min) and `probes-2b` (143 min).
Files: `results/R.json`, `results/R.txt`, `runs/`.

## Verdicts: B FAIL, T FAIL

Both arms are worse than the control, not merely unproven.

| Contrast | `rare_score` effect | 95% CI | Holm p | CC false-alarm cases (limit +2) | Verdict |
|---|---|---|---|---|---|
| B - C0 (naming loss) | -0.0510 | [-0.0975, -0.0045] | 0.041 | +4 | FAIL |
| T - C0 (naming loss + cyst transplant) | -0.0613 | [-0.1099, -0.0127] | 0.041 | +11 | FAIL |
| T - B (transplant alone) | -0.0103 | [-0.0459, +0.0253] | secondary | +7 | none |

| Run | Arm | `rare_score` | Checkpoint score |
|---|---|---|---|
| R1, R4 | C0 | 0.272, 0.280 | 0.511, 0.514 |
| R2, R5 | B | 0.218, 0.232 | 0.471, 0.476 |
| R3, R6 | T | 0.214, 0.215 | 0.469, 0.466 |

ep095 itself: 0.286 and 0.516. The other guardrails held (WT -0.008 and -0.008, TC -0.010 and -0.007, ED -0.012 and -0.035).

## Where the score was lost (arm means, C0 / B / T)

| Tissue | F1-ckpt | Global Dice | Global NSD |
|---|---|---|---|
| ET | 0.591 / 0.477 / 0.483 | 0.499 / 0.430 / 0.428 | 0.319 / 0.231 / 0.246 |
| CC | 0.165 / 0.156 / 0.125 | 0.112 / 0.129 / 0.101 | 0.093 / 0.094 / 0.055 |
| ED | 0.424 / 0.266 / 0.276 | 0.183 / 0.171 / 0.148 | 0.100 / 0.073 / 0.073 |

ET carries the largest loss. WT NSD also fell, from 0.443 to 0.381 (B) and 0.387 (T), so the outer outline got worse as well.

## Naming readout (secondary, fixed in advance; explains, never decides)

| Val, C0 / B / T | AUC | Recall | NET kept |
|---|---|---|---|
| ET | 0.924 / 0.949 / 0.944 | 0.61 / 0.78 / 0.78 | 0.959 / 0.936 / 0.942 |
| CC | 0.858 / 0.886 / 0.889 | 0.29 / 0.45 / 0.49 | 0.988 / 0.972 / 0.935 |
| ED | 0.860 / 0.894 / 0.864 | 0.32 / 0.37 / 0.38 | 0.977 / 0.975 / 0.975 |

By the fixed reading table: the cut moved toward the rare tissues (recall up, NET kept down) and ranking on new patients rose. The
transplant did not clearly help generalisation: the CC train minus val AUC gap is 0.087 in B and 0.081 in T, the recall gap 0.33 in both.

## Audit A9 (exploratory, written after the verdicts; decides nothing)

- **Ranking gain:** AUC change with a case bootstrap: ET B +0.026 [+0.007, +0.049], T +0.021 [+0.005, +0.040]. All CC and ED
  intervals include 0. With each run's cut set to keep as much NET as C0, CC recall is 0.30 (B) and 0.29 (T) against 0.27. So most
  of the CC recall gain is the moved cut.
- **Too much rare tissue:** predicted over true volume, C0 / B / T: ET 0.97 / 1.18 / 1.11; CC 0.74 / 1.63 / 2.07. NET makes up
  9% of predicted ET in C0, 22% in B, 19% in T.
- **Large cysts did improve:** case 00089 CC Dice 0.24 to 0.78, case 00019 0.16 to 0.64 (B). In the other nine cases with more
  than 10 CC voxels, B changes CC Dice by 0.08 or less, in either direction. Two patients are no basis for a decision.

**Interpretation, not proven:** `naming_loss` counts every tissue equally, so it teaches the network that ET, CC and ED are as common as NET. On
real cases that prior is wrong. The gain in ranking is smaller than the cost of the extra false tissue and rougher outlines. The
runs do not separate this prior shift from the disturbance of a new loss with larger gradients (logged norm, median 1.0 in B against 0.3 in C0).

## Audit A10 (exploratory, 2026-12-25): what is amount control worth?

Voxel Dice before post-processing, C0 maps. With the true amount per patient and the same ranking: ET +0.043 [+0.020, +0.072], CC +0.089 [+0.008, +0.204],
ED +0.150 [+0.049, +0.263]. With the network's own expected amount: +0.002, +0.005, +0.011. B with a train-fitted offset: CC +0.036 [-0.045, +0.135], ET -0.020 [-0.049, +0.003].
Files: `audits/a10_*`, `audits/b1_*` (cyst anatomy, train only), `audits/b2_*` (decision maths).

## Consequence

The pre-registered rule applies: no arm passes, so no 5-fold run and no more loss changes. This includes a corrected version of B.
Next is a pretrained encoder (option E), with its own protocol.

## Limits

11 val cases with more than 10 CC voxels (17 with any), 7 with ED (12 with any). Two seeds per arm. D-019 thresholds were tuned on the
C0 loss, which may handicap B and T. The transplant covered cysts only, not edema. The per-epoch patch score on case 00089 rose in
B and T while the 39-case score fell: one patient is no guide.
