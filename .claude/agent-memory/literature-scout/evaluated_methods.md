---
name: evaluated-methods
description: Methods already researched for BraTS-PEDs, with verdict and note path; check before re-searching
metadata:
  type: project
---

Full note for everything below: /home/bhargav/BraTS2025/BraTS/docs/literature/2026-12-17-rare-class-and-novelty.md (dated 2026-12-17).

Verdicts (our model v18: custom 3D U-Net, dual head WT-gated, rare-class collapse + FP fragments at epoch 8):
- CC size filtering + per-class threshold calibration on saved prob maps (CPU): TRY NOW. Evidence 2402.17317, 2512.14648, 2511.00449, 2512.14937.
- Factorised CLS head (4-way softmax inside GT tumour) + FP penalty theta=0.1 (2511.00449): TRY NOW after the CPU step. Structure from 2411.01390 and 2410.14020; combination untested.
- CC-DiceCE (2511.17146, multi-class 2604.24276) / blob loss (2205.08209): TRY LATER; they raise recall, hurt precision, our problem is FPs.
- Region-based sigmoid (Isensee 2011.00848): SKIP, v15 already tried six sigmoid heads and collapsed.
- FG oversampling: v18 already at 0.67 (nnU-Net 0.33); only a config tweak.
- nnU-Net ResEnc M, MedNeXt-M: TRY LATER as strong baseline (tied on 2025 PED val, 2512.14648). Swin UNETR, STU-Net: SKIP (2404.09556). BrainSegFounder / adult-GLI pretrain: TRY LATER, needs stock architecture.
- arXiv 2302.03868 (Generalized Surface Loss): read; useful as a how-NOT-to example (no stat tests).
- Arm E, OpenMind MAE ResEnc-L encoder init (2412.17041), 2026-12-27: TRY LATER / low priority. Expected effect on rare_score about +0.01 (estimate, range -0.02 to +0.04), below the +0.037 the 5-fold test can detect. Full note: BraTS/docs/literature/2026-12-26-arm-e-expected-effect.md; summary in [arm_e_expected_effect_2026_12_26.md](arm_e_expected_effect_2026_12_26.md). Do not re-research.

**Why:** avoid re-researching; the user wants a decision-ready novelty path for the project.
**How to apply:** grep this file before any new search; extend rather than duplicate.

Gotchas found:
- v18 design cites Mulvany 2410.14020, but that paper is a cascade (4-class -> ET/NET and CC/ED refiners), NOT WT-gating. Closest prior art to WT-gating is 2411.01390 ("A New Logic").
- Lesion-wise Dice scores empty-GT + empty-pred as 1, so ED/CC validation numbers (0.95+) are inflated by predicting nothing on absent cases.
- 2509.19353 lists skull stripping in preprocessing and has text/table label mismatches; do not adopt.
- Page fetches are summarised by a small model; verify numbers against PDFs before they go in reports.
