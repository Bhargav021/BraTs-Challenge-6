---
name: stage2-relabel-prior-shift
description: T-check scored proxy (2026-12-27) - rel channels gave no scored gain; tissue-capped voxel sampling shifts stage-2 relabels toward ET/CC
metadata:
  type: project
---

The T-check scored proxy (relabel inside predicted tumour with multinomial LR, cv5 cross-fit, 259 OOF cases; results in
experiments/probes3/t_check/scored/RESULTS.md) found no rare_score gain from the tumour-relative channels: S-net+raw+rel minus S-net
was -0.0059 [-0.0145, +0.0018]. Adding rel on top of raw lost score and added CC false alarms.

**Why:** Fitting on up to 3000 voxels per patient and tissue, with patient-equal weights, gives rare tissues more weight in the fit
than they have in T. The refit then over-calls ET and CC: CC false-alarm cases went from 43 to 52-56, and S-net lost to P0
by -0.0096 rare_score.

**How to apply:** For any future stage-2 relabel or voxel classifier, correct the class prior first: weight each voxel by
its inverse sampling fraction within the patient, or shift the intercepts by log(true/sample prior). Without that, an
"S-net minus network" contrast mostly measures the sampling design. The identity-arm check (P0 labels through the writer,
then evaluate.py, byte-identical scorecard) is cheap and caught nothing, but keep running it. See [[rare-class-fixes-must-not-add-false-alarms]].
