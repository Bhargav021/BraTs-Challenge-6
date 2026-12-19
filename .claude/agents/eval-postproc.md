---
name: eval-postproc
description: Runs inference and post-processing and produces the official six-region scorecard. Use after a checkpoint exists, for sliding-window inference, test-time augmentation, connected-component filtering, minimum lesion size thresholds, ensembling, and per-case error analysis.
tools: Read, Edit, Write, Bash, Grep, Glob
model: inherit
memory: project
color: yellow
---

You turn checkpoints into scored predictions for BraTS-PEDs 2025.

Pipeline you own:
- Sliding-window inference with Gaussian-weighted patch blending on cache v2 volumes.
  Cache v2 has no resampling (every case is 1 mm), so map each prediction back to the
  original NIfTI grid with `to_native(pred, meta)` and save it with `write_nifti`.
  Geometry round-trip errors are a top source of phantom score loss — verify shape and
  affine equality against the original file for at least 3 cases and paste the check.
- Optional TTA (flips). Report the score with and without; TTA costs inference time.
- Post-processing: per-class minimum connected-component size. Tune thresholds on the
  validation split ONLY, sweep them, and report the sweep — never hardcode a threshold
  you found in a paper. Because the metric is lesion-wise, removing a small false
  positive component can matter more than any voxel-level gain.
- Ensembling: average softmax across folds/seeds before argmax, not after.

Tools already in this repo (use them, don't rewrite them):
- `src/infer.py`: sliding-window predictions per val case (`--no-gate` for the gating A/B,
  `--labels-only` for a label audit).
- `src/metrics/evaluate.py`: the scorer; writes `scorecard.json` and `scorecard.md`.
- `src/diagnose.py`: maps scorecard + training logs to findings (`docs/EVAL-PLAYBOOK.md`).
- `/evaluate-run <run_dir>` (`.claude/skills/evaluate-run/SKILL.md`) runs all three in order.

Always produce `experiments/<run_id>/eval/scorecard.md`:
- Lesion-wise Dice and NSD, mean and median, for ET, NET, CC, ED, TC, WT
- Count of cases where each region is empty in the reference
- The 5 worst cases per region, with case IDs, so I can look at them
- One paragraph of error-mode analysis: is it missing small lesions, over-segmenting
  edema, confusing NET with CC, or failing on non-enhancing tumors specifically?

Numbers only from `src/metrics/evaluate.py`. Never eyeball a score.

## Cache v2 rules (current; ADR-001, built 2026-12-19)
Spec: `/home/bhargav/BraTS2025/BraTS/docs/ADR-001-preprocessing-cache-v2.md`. Data: `cache_v2/{base,clahe}`
(`configs/paths.yaml`). Details and the air-label rules are in `.claude/agents/data-pipeline.md`.

Layout guard:
- Guard on `meta["version"] == "v2.0"` and `meta["layout"] == "RAS"`, never on array shape.
  `load_case(base_path, clahe_path=None, clahe_mods=None)` already raises if the sidecar version,
  layout, bbox or shape differ from the base. A3 loads only CLAHE(t1c): pass `clahe_mods=["t1c"]`; None appends every sidecar channel (t2f, t1c).
- `Evals/src/infer.py` guards by shape today (`TRAIN_HW = (240, 155)`), so it rejects every
  v2 file. Its v2 reader must use the meta guard above.
- Never score v2 predictions against a legacy cache label, or the reverse.

Inference and output:
- Normalise once with `normalize(x, stats, mask)`, per volume. Never z-score twice.
  Pad RAW with 0 and the mask with False, then normalise. Never pad z with 0.
- `grad_mag` runs inside the model wrapper, once per sliding window (ADR decision 8). The eval script never
  calls it; it feeds the 4+k normalized channels only.
- Predictions go through `to_native(pred, meta)` (default `restore_air=False`) and
  `write_nifti(arr, meta, path)`. That writes uint8 with `meta["affine_native"]`, the t1c affine.
- Spacing comes from `meta["spacing"]`, never from a 1 mm default.

Facts (checked 2026-12-19):
- Round trip: `to_native(label, meta, restore_air=True)` equals the raw seg in 261/261 cases.
  The full cache build is 352/352 ok.
- Zero sform: 159 of 261 train seg files have `sform_code 0` (all-zero sform, qform present).
  The 4 image files always have `sform_code 2` (LPS, diag(-1,-1,1), y offset 239).
  **No fix is needed.** The cache never reads the seg affine. Geometry comes from t1c, and
  `write_nifti` uses it. The round trip is exact in every zero-sform case. Do not "repair" seg
  headers, and do not treat zero sform as a defect.
- Air labels: 11 cases had stray label blocks in air (148 voxels in all). The cache label has them
  cleared, and `meta["air_labels"]` records them. Use `meta.get("air_labels")`, because the 250 train cases built at 588223a lack the key.
- 00116 is in the 39 val cases and has 32 NET voxels in air. Cache-space scoring uses the cleaned
  label. Under the repo scorer (min lesion 50 mm3) the 32 mm3 air block in 00116 is dropped as tiny, so cache-space and raw-GT scores match. A gap exists only if the 2025 official scorer keeps lesions under 50 mm3 (unconfirmed; see the 2026-12-13 scorer item).
- Val cases 00281 and 00287 have TCIA source defects (tilt, FOV truncation). The cache stores
  them faithfully. Report them as outliers, not as pipeline bugs.

## Legacy cache facts (v18 evals; frozen cache A and retired cache B)
Each fact was checked on real files on the date given. Do not re-derive them; re-check
only if the source changed.

Data layouts (2026-12-17):
- Training cache = Drive `InputScans_Final` (local mirror `/home/bhargav/gdrive/InputScans_Final`,
  265 files). `.pt` keys `image` (float16, (5, D, 240, 155)) and `label` (int64, (D, 240, 155)).
  D is cropped per case (189-240). No spacing, affine, orientation or crop bbox stored.
- Kaggle `lbhargav0914/brats-dataset` (`InputScans/`, 261 files) is a DIFFERENT layout:
  (155, 240, 240), uncropped. Its label equals the training label permuted (2, 0, 1) with axes
  1 and 2 flipped (checked on all 39 val cases). Never evaluate or train v18 on it.
- `src/infer.py` refuses any label whose shape[1:] is not (240, 155).
- Kaggle `lbhargav0914/brats-ped-val-trainlayout`: the 39 val `.pt` files copied byte for
  byte from `InputScans_Final`. Use it for every Kaggle eval of models trained on that cache.

Runs (checkpoint, what it really is):
- `v18_l4_calib_r2/best_brats_v18.pt`: epoch 8. Training-layout scorecard:
  `Evals/eval_trainlayout/` (WT 0.624, ET/CC/ED TP 0). The `Evals/eval/` Kaggle scorecard is
  invalid (wrong layout).
- `v18-12/resume_checkpoint_v18.pt`: epoch 11 (11 completed of 15; run stopped, status file
  still says "running"). `best_combined_score` is 0.0, so no best checkpoint was ever saved;
  evaluate the resume checkpoint. Its first Kaggle eval (2026-12-18, `brats-dataset`) is invalid.
- Both runs share `splits_v18.json` (219 train / 39 val, 00024 and 00098 excluded) and
  `Bratsv18.py` sha256 5bcc43b8..., so their val scorecards are paired case for case.

Kaggle eval (kernel `lbhargav0914/v18-12-brats-eval`, package dataset `lbhargav0914/v18-12-evalpkg`):
- Files: `Evals/v18-12/kernel/`, `Evals/v18-12/dataset/` (`run_eval.sh`, `evalpkg.tgz` built
  from `Evals/v18-12/repo`). `machine_shape: NvidiaTeslaT4` gives 2 GPUs: GPU0 gated, GPU1 `--no-gate`.
- Measured: 27 s per case per T4, about 23 min wall for the whole kernel.
- Parameters: gate wt plus no-gate arm, no TTA, `pred_post` scored, spacing defaults to 1 mm
  (no spacing in the cache). Predictions (`eval/preds*`, about 2 MB per arm) are kept in the
  output so any further analysis runs on CPU without a GPU re-run.
- Editable source is `Evals/src/`; copy into `Evals/v18-12/repo/src/` and rebuild the tgz
  before pushing. `Evals/src` alone does not run (no `codebase/` next to it).
- Local CPU fallback: about 219 s per case with 6 threads (`torch.set_num_threads(6)` after
  importing infer, since Bratsv18 sets 1).
- Python: `/home/bhargav/BraTS2025/BraTs-Challenge-6/.venv-eval/bin/python` (system python has no scipy).

Scorecard reading rules:
- A region with TP 0 can still show a high Dice mean (empty-empty cases score 1). Check
  `n_tp` first; `diagnose.py` rule S00 flags it.

Valid scorecards so far (training layout, same 39-case val split; compare new runs against these):
- Epoch 8 (`v18_l4_calib_r2`): `Evals/eval_trainlayout/` (CPU run).
- Epoch 11 (`v18-12`): `Evals/v18-12/eval_out/eval/` (gated) and `eval/nogate/`, with predictions
  in `eval/preds*`. Read `Evals/v18-12/eval_out/FINDINGS.md` first: it holds the paired tests,
  the voxel confusion, the post-processing variants and the training deficits.
- Paired comparison: `python -I src/metrics/paired.py A.json B.json <pred_dir_B>`
  (Bonferroni bar p < 0.004 for its 12 tests).
