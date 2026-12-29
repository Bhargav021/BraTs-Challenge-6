# Probe results (2026-12-24)

Rules: `BraTS/docs/PROBE-PROTOCOL.md`, frozen before the first run (`PROTOCOL.sha256`). Scores: `evaluate.py`, strict
scorecard, 39 val cases, last epoch, D-019 post-processing. All 8 factorial runs valid: 12 epochs, at least 5,278 of 5,280
updates, one code hash, one start-weight hash. Kernels: `probes-a`, `probes-b`, `probes-g`. Files: `results/`, `runs/`.

## Factorial (checkpoint score; ep095 = 0.5164)

| Factor | Effect | 95% CI | Holm p | Hallucinated | Missed | Verdict |
|---|---|---|---|---|---|---|
| S hard-negative sampling | -0.0081 | [-0.025, +0.009] | 0.56 | 0.00 | +0.75 | DROP |
| L absent-class Dice | -0.0016 | [-0.018, +0.014] | 0.79 | -1.00 | +0.25 | DROP |
| P presence head | -0.0099 | [-0.027, +0.007] | 0.56 | +4.50 | -1.25 | DROP |

Run scores: F1 0.507, F2 0.504, F3 0.517, F4 0.502, F5 0.501, F6 0.501, F7 0.501, F8 0.488.
Secondary, N1 gate on the P runs: -0.006, +0.004, +0.003, +0.001; no CI above 0. It halves CC false alarms and adds 1 to 2 misses.

## Single probes on ep095

| Probe | Result | Verdict |
|---|---|---|
| G1 presence from pooled bottleneck | AUC 0.589 vs 0.866 for predicted volume, diff CI [-0.44, -0.13]; gate 0.516 to 0.464 | fail |
| G2 tissue separability | best stage CC vs NET 0.900, ED vs NET 0.902 (voxel AUC, val) | separable: P3 not justified |
| G3 modality | largest falls: T1C (ET -0.60, CC -0.21, ED -0.34), FLAIR (ED -0.40, NET -0.18) | reported |
| G3 context (N2) | ED -0.153 [-0.262, -0.030] at +8; +8 minus +32 -0.090 [-0.190, +0.031], n = 7 | not supported |
| G4 mirror TTA | +0.0061 [-0.0026, +0.0166] | not adopted |
| G5 memorisation | CC 0.923, ED 0.905 global Dice on the 8 train cases | pass: P4 not justified |

## Capability of ep095 (audit A5, descriptive, not a verdict)

- Dice on val cases with more than 10 voxels of the class (train in brackets): ET 0.61 (0.74), NET 0.83 (0.88), CC 0.26 (0.64),
  ED 0.44 (0.61). Cases: ET 26, NET 39, CC 11, ED 7.
- True CC voxels on val: 32% CC, 54% NET, 10% ET, 4% background. On train 82% are CC.
- Checkpoint score with one error type repaired from GT: tissue names inside the found tumour 0.743; outline 0.603; absent
  classes removed 0.548.

## Why naming fails (audits A6 and A7, exploratory, sampled voxels, estimates)

- CC vs NET margin: AUC 0.981 train, 0.859 val. Recall at the model's own cut 0.72 train, 0.38 val.
- A cut fitted on train lifts estimated CC Dice on val from 0.38 to 0.52, and CC false alarms from 2 to 8 of 22 CC-free cases.
- Brightness and position cues alone rank CC like the network (0.895), and ED worse (0.848 vs 0.920). Adding them to the network
  gave no better estimated CC Dice than moving the cut.
- Tumour is 1.03% of train voxels; inside it NET 72.9%, ET 11.5%, ED 10.5%, CC 5.2%. Effective number of patients, (Σn)²/Σn²
  over voxels: CC 16 of 75, ED 21 of 52, ET 46 of 149.

## Option D: presence from predicted volume (audit A8, exploratory)

The N1 gate, driven by the predicted volume of each class instead of the bottleneck, cross-fitted in 5 val folds. Change in
checkpoint score: ep095 -0.0128; the eight factorial runs -0.0084 to +0.0023, mean -0.0011. No bootstrap CI
lies above 0. The gate removes at most a few CC false alarms and adds misses.

## Limits

11 CC and 7 ED val cases. A 12-epoch fine-tune can understate changes that matter early in training. In a dry run on old B0
snapshots, two of three factors were labelled PROMISING although no change was applied, so that label is weak.
