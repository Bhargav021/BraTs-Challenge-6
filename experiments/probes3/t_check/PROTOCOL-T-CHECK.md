# T check: does the tumour-relative signal add information the trained network does not already use? (frozen 2026-12-26, before any result)

Exploratory CPU check that decides whether arm T (tumour-relative input channels) is worth a GPU run. It is not a verdict on T and it does not touch protocol 3.

## Data
- 259 out-of-fold softmax maps `experiments/probes3/runs/P0F{0..4}/maps/*.npz` (keys `ix, shape, p, gt, raw, post, spacing`; `p` over voxels `ix` of a volume of `shape`).
  Each case is predicted by the P0 fold model that never trained on it. Folds: `configs/cv5/fold{k}.json` (`val_ids`).
- Images: cache v2 base, `src/data/preprocess.py` `load_case`, channels `MODS = (t1c, t1n, t2f, t2w)`; `normalize` gives the z-scored input the network saw.
- Self-checks (stop if one fails): map `gt` equals the cache label at `ix`; `shape` equals the image grid; postprocess of `raw` reproduces `post`.
- Renormalise `p` to sum 1 (it sums below 1 within 7 voxels of the volume edge).

## Region and features
- Predicted tumour T = voxels with argmax(p) in {1, 2, 3, 4}. Primary analysis on T (what inference sees). Secondary: GT tumour (upper bound, like the old test).
- raw: the 4 z-scored channels. rel: log(x_m / median of x_m over T) for m in t1c, t2f, t2w, from clamped raw intensities (the 3 channels arm T adds). net: log p (5 values).
- Feature sets: raw; raw+rel; net; net+raw; net+raw+rel.

## Tests
- Tasks: CC vs NET (primary), ED vs NET, ET vs NET (secondary). Voxels of T whose GT is one of the two tissues.
- Sampling: up to 3000 voxels per patient and tissue, seed 0. Patient-equal weights in fitting and in AUC.
- Model: logistic regression on standardised features, cross-fitted by the cv5 folds (fit on 4 folds, predict the fifth). Secondary: HistGradientBoosting.
- Primary contrast: AUC(net+raw+rel) - AUC(net+raw), pooled held-out voxels, patient-weighted. Control contrast: AUC(raw+rel) - AUC(raw).
- CI: patient-cluster bootstrap, 2000 resamples, paired (same patients for both models).

## Reading, fixed now
- Confirmed: primary contrast lower 95% bound > 0 for CC. Weak: point > 0, CI includes 0. Refuted: point <= 0.
- Scored proxy (stage-2 relabel inside T; arms S-net, S-net+raw, S-net+raw+rel; D-019 post-processing; `evaluate.py` strict): rare_score of S-net+raw+rel minus S-net,
  paired patient bootstrap on 259 cases, CC false-alarm cases reported. WT is unchanged by construction.
- Any number not produced by `evaluate.py` is an estimate and is labelled so.
