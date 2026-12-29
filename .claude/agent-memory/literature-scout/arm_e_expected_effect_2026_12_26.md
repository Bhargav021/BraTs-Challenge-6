---
name: arm-e-expected-effect
description: Evidence on how big the gain of the OpenMind MAE ResEnc-L encoder (arm E) should be on rare classes, schedule fit, pediatric transfer, frozen-probe validity; verdict and gotchas
metadata:
  type: project
---

Full note: /home/bhargav/BraTS2025/BraTS/docs/literature/2026-12-26-arm-e-expected-effect.md (written 2026-12-27).

Findings worth keeping (do not re-research):
- OpenMind (2412.17041): no glioma/BraTS/pediatric downstream set. Gain over same-network scratch: +2.47 Dice points at 150 epochs, +1.16 at 1000 (12 datasets). Biggest on brain-mets sets (+8.1 SBM, +5.7 YBM). No per-class or small-structure analysis. Transfer lr 1e-3, warm-up 10%+10% (Sawtooth). Gain shrinks with longer fine-tuning.
- Arm E config (configs/probes3/EF0.yaml) already matches the recipe: peak lr 1e-3, 72x416 = 29,952 updates (80% of 37,500), 7+7 warm-up epochs. The coordinator's "lr 0.01 for E" was wrong; 0.01 is P0.
- Best pediatric anchor: Wang et al. Front Neurol 2026 (PMC13891690), adult supervised init, matched, n=257: ET all +0.027, ED all -0.021 (CI excludes 0), WT +0.006, TC +0.008, CC ns. Low-trust MAE-on-PEDs paper: MDPI Electronics 2026 15(2) 329.
- Frozen-encoder probe is NOT a valid proxy: HF card says not for feature extraction; OpenMind Table 4 frozen schedule loses ~20 Dice points and re-orders methods; MAE paper says linear probe and fine-tune are largely uncorrelated.
- PROBE-PROTOCOL-3 forbids scoring E before all 5 folds finish, so a one-fold early read needs an amendment.
- Checkpoint exists under both MIC-DKFZ/ and AnonRes/ on HF; the protocol's sha256 pins it.

**Why:** the user asked whether to spend ~26 GPU-h on arm E; literature centre (+0.01) is a quarter to a third of the detectable effect (+0.037 to +0.05).
**How to apply:** if asked again about E, cite this and the note; only search for new papers published after 2026-12-27 or for the unverified BraTS_METS_020 (resection cavity, Triad init) numbers.
