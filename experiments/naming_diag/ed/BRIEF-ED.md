# ED (edema) brief, 2026-12-30
The user: "There has to be some fix for the problems ED representation the model faces, maybe a smaller model for it that we can attach to the U-Net?" They feel ED was neglected in favour of CC.
Work here is design plus small CPU checks. The output is an addition to a plan, not project changes.

## Read
- Ledger: /home/bhargav/BraTS2025/BraTS/docs/FINDINGS.md (every ED line, "Closed levers"), MAP.md in that folder.
- Plan: /home/bhargav/BraTS2025/BraTS/docs/superpowers/plans/2026-12-30-cc-ed-naming-failure.md (Task 5 is a general second-stage network; an ED fix must say how it relates to it).
- Earlier brief and debate: /home/bhargav/BraTS2025/BraTs-Challenge-6/experiments/naming_diag/ (debate/BRIEF.md, logs, scripts to reuse: adapter.py, texture.py, bundle.py, layer_fit.py).
- Audits: /home/bhargav/BraTS2025/BraTs-Challenge-6/experiments/probes3/audits/a13*.txt.

## Known about ED
1. P0 out-of-fold, 259 patients: ED Dice 0.161 strict; 0.326 in patients who have ED. 59 patients have more than 10 ED voxels, about 47 per training fold. 29 false-alarm cases. 14 of 59 missed; in those 84% of true ED is called NET.
2. Raw brightness: ED vs NET AUC 0.49 to 0.60. Frequency bands and tumour-relative brightness add nothing on top of the network.
3. Layer readout (within-patient AUC): raw 0.59, enc3 0.68, bottleneck 0.53, dec2 0.755, output 0.765. In features.npz/texture.py's sample the network's own within-patient AUC is 0.83.
4. Margin shift per patient: best cut 10th/50th/90th percentile -10.9/-5.7/+1.6 logits. Oracle cut worth +0.158 voxel Dice (n = 7). One global ED offset +0.0048 [-0.0010, +0.0118], false alarms up.
5. Memorisation reaches train ED 0.905, so capacity is not missing. Voxel readout saturates with patients (0.791; last doubling +0.010).
6. Tiny second-stage pilot (17-voxel view, all tissues, 700 steps): ED Dice 0.161 to 0.165, no gain; training loss barely beat P0's.
7. Contrast stretch on T2W does nothing for ED. Piece rules (size, contact, classifier) are closed. "More context for ED" (N2) not supported in round 1, yet keeping only 32 voxels around the tumour costs ED 0.062 Dice (G3).
8. Published OOF ED is 0.15 to 0.18 for everyone; near 0 on 2026 official validation for every team.
9. Anatomy: edema spreads finger-like along white matter, usually OUTSIDE the solid tumour; labels are part opinion. No diffusion images. T1C, T1N, T2W, FLAIR only.

## Open, never measured (examples, not a list to follow)
- Geometry: does depth from the outer tumour surface, distance to ET/CC/core, side (outer rim or interior), symmetry with the other half of the brain, or white-matter location name ED beyond P0's output? (texture.py tried only depth from the predicted surface: +0.002.)
- How much of the ED loss is ED called NET, ED called background, NET called ED; how much of the reachable Dice sits in how few patients?
- Would an ED-only small network with large context, coarse resolution, and P0's maps as input beat P0 when trained only on the patients that hold the signal? What would it learn that P0 did not?

## Data and code
- P0 maps: BraTs-Challenge-6/experiments/probes3/runs/P0F{0..4}/maps/*.npz (ix, shape, p[5], gt, raw, post, spacing), each patient scored by a network that never saw it. cv5 folds in configs/cv5.
- Images: /home/bhargav/BraTS2025/cache_v2/base/<id>.pt via src.data.preprocess.load_case, normalize.
- Voxel table: experiments/naming_diag/texture.npy (columns described in texture.py). Cut-out tumour regions with 8-voxel margin: /tmp/claude-1000/s/401049168869/scratchpad/roi/ (made by adapter.py).
- Python: BraTs-Challenge-6/.venv-eval/bin/python, run from BraTs-Challenge-6 with PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/Evals.

## Limits
- Laptop: another job is running. ONE process, OMP_NUM_THREADS=1, nice -n 19, each script about a minute where that gives a reliable answer. No GPU. No network training on the laptop beyond a few minutes.
- Never read half-data scores (experiments/half_data runs, HF0 to HF4). Change nothing in the project: write only in /tmp/claude-1000/s/401049168869/scratchpad/ed/. No git.
- Patient-level folds; nothing chosen on scored patients. Label every number as an estimate with its n and interval.
- Detectable: about +0.01 rare_score for add-ons on fixed P0 maps, that is about +0.03 ED Dice; five retrained folds need +0.037 or more.
- Lean build: smallest complete path; reuse what exists; no new modes, options or dependencies unless the acceptance rule needs them.
