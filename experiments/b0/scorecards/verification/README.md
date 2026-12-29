# Verification record: B0 scorecards and the D-016 scorer (2026-12-21)

Run every command from `BraTs-Challenge-6/` with `PYTHONPATH=.:Evals` and `.venv-eval/bin/python`.
Predictions: `experiments/b0/eval_kaggle/eval/<ckpt>/preds/*.npz` (val, 39 cases) and
`experiments/b0/eval_kaggle_train/eval/train/preds/*.npz` (train, 220 cases). Both come from the Kaggle eval kernels.

## Where the results are

| What | File |
|---|---|
| Strict scorecard (BraTS 2026 PED, the development objective) | `../<split>_<ckpt>_<post\|raw>/scorecard.{json,md}` |
| 2025 scorecard (leaderboard comparison only) | `../<split>_<ckpt>_<post\|raw>/scorecard_brats2025.{json,md}` |
| Scoring logs | `../<split>_<ckpt>_<post\|raw>.log` |
| Check 1: strict scorer vs official 2026 evaluator | `parity_2026.txt` |
| Check 2: 2025 scorer vs official 2025 scorer | `parity_2025.txt` |
| Check 3: 2025 numbers unchanged by the D-016 split | `invariance_2025.txt` |
| Check 4: trainer checkpoint score = evaluate.py | `trainer_vs_evaluate.txt` |
| D-018 snapshot selection (ep095) and D-019 post-processing tuning, with their checks | `../../selection_d018/README.md` |
| Check 5: full unit and integration test suite | `pytest_full.log` (one line per test, PASSED/FAILED) |

The `scorecard.md` files are the readable ones. The strict one has the per-region table, a "Where it fails" section
(every false-positive and missed instance, specks counted apart, fragmentation, case presence) and the 5 worst cases
per region.

## Checks: what each one proves

| # | Check | Designed to catch | Inputs and script | Result |
|---|---|---|---|---|
| 1 | Our strict scorer vs the official BraTS 2026 PED evaluator (`BraTS_evaluation` 0.0.8, `configs/config_ped.yaml`, Panoptica) | Our "strict" rules being our own reading of the 2026 rules instead of the challenge's code: wrong instance split, wrong matching, wrong edge cases, wrong surface tolerance | `run_panoptica.py <config_ped.yaml> <pred_dir> pred_post <out.json>` runs Panoptica (needs a venv with `panoptica`), giving `pan_ep090_post.json`. `compare.py pan_ep090_post.json <pred_dir> pred_post` scores the same cases with ours | ep90 val, 39 cases × 6 regions: TP/FP/FN identical; F1, matched-lesion Dice/NSD/HD95 and global Dice/NSD/HD95 differ by ≤ 2.2e-16 |
| 2 | Our 2025 scorer vs the official 2025 scorer (`metrics_PED.py`, BraTS-2024-Metrics @ 9e8879a, image `lesionwise-evaluation:2025-v1.1.1`) | The 2025 leaderboard number being wrong (dilation, size cutoffs, NSD formula) | `official_run.py <pred_dir> <out.json> pred_post` (edit its `sys.path` line to a BraTS-2024-Metrics checkout at 9e8879a) gives `off_ep090_post.json`; `compare_2025.py off_ep090_post.json ../val_ep090_post/scorecard_brats2025.json` | TP/FP identical; Dice identical; NSD ≤ 5e-9; HD95 ≤ 1.25 mm (known: we use voxel surfaces, the official code uses surfel-weighted distances; open, low priority) |
| 3 | 2025 numbers before vs after the scorecard split | The D-016 rewrite silently changing the leaderboard scorecard | `invariance_2025.py <pred_dir> pred_post` compares `evaluate_pre_split.py` (the code just before the split) with the current `lesion_scores` | ep90 and ep100 val: 1,872 values each (39 × 6 × 8 fields), 0 differ |
| 4 | Trainer checkpoint score vs `evaluate.py` on the same real predictions | The trainer choosing checkpoints with a number that differs from the one we report (the pre-I1 bug: logged 0.358 while the scorer gave 0.733) | `trainer_vs_eval.py <pred_dir> pred_post ../val_<ckpt>_post/scorecard.json` runs `Bratsv18._eval_single_case_metrics` → `_aggregate_case_metrics` → `combined_score` | ep90 0.444676 vs 0.444676, ep100 0.438279 vs 0.438279: difference 0.0 |
| 5 | `pytest -v eval-tests/` | Regressions anywhere in the scorer, trainer, inference and Kaggle paths | see the test map below | 217 passed, 1 skipped (`test_real_cache_v2_smoke`: needs `BRATS_REAL_CACHE`, the 23 GB cache), 2026-12-21; per-test lines in `pytest_full.log` |

## Test map (`eval-tests/`)

### Scorer tests written or changed for D-016

`test_evaluate_strict.py`: the strict (2026) rules on hand-built volumes, where the right answer can be worked out by hand.

| Test | What it pins down |
|---|---|
| `test_speck_next_to_lesion_is_fp_under_strict_but_not_2025` | The motivating failure: a stray speck next to a lesion is a false positive under strict and is hidden by the 2025 grouping |
| `test_one_pred_spanning_two_gt_matches_only_one` | One-to-one matching: one prediction covering two GT lesions matches one, the other is missed (F1 2/3) |
| `test_two_preds_on_one_gt_one_is_fp_and_counts_as_fragment` | Two predictions on one GT lesion: one matches, the other is a false positive, the lesion is counted as fragmented |
| `test_one_voxel_gt_counts_and_its_miss_is_a_speck_fn` | A 1-voxel GT lesion counts (no size cutoff) and its miss is counted as a speck miss |
| `test_both_empty_and_absent_class_fp` | Both empty is not scored (None); predicting a class the case lacks scores 0 |
| `test_matched_pair_surface_metrics_use_spacing` | Matched-lesion HD95/NSD use the voxel spacing |
| `test_score_case_records_where_each_fp_sits` | Each false positive records the GT label under it and whether it is inside the tumour |
| `test_score_run_aggregates_failure_counts_and_md_shows_them` | Per-case failure counts add up in the run summary and appear in the markdown |
| `test_cli_writes_strict_and_2025_scorecards` | The CLI writes both scorecards, each with only its own fields |
| `test_global_metrics_follow_2026_edge_cases` | Global Dice/NSD/HD95 edge cases as Panoptica does them, including no overlap = HD95 373 |
| `test_score_run_reports_case_presence_confusion` | Case-level presence TP/FP/FN/TN and the scored-case count |
| `test_checkpoint_score_hand_computed` | `checkpoint_score` on hand-computed values; nothing scored gives None |
| `test_score_run_summary_uses_checkpoint_score` | The scorecard summary is exactly `checkpoint_score` |

`test_evaluate.py`: the 2025 rules (dilation 5 grouping, 10 mm³ / 10-voxel cutoffs, both empty = 1, HD95 374, NSD as
the mean of the two directed fractions), plus CLI and robustness: empty or interrupted runs, NaN in metadata,
well-formed markdown for both scorecards. Now called with `rules="brats2025"`.

`test_paired.py`: the 2025 "Explain" table in `paired.py`: the buckets add up to the Dice change.

`test_diagnose.py`: `diagnose.py` rules on the real v18 ep1–8 logs and a synthetic 2025 scorecard.

### Trainer tests written or changed for D-016 (`test_bratsv18.py`, `test_bratsv18_v2.py`)

| Test | What it pins down |
|---|---|
| `test_trainer_lesion_metric_is_the_official_scorer` | The trainer's per-region F1 / global Dice / global NSD / global HD95 come from `evaluate.instance_scores`; both empty = -1 (not scored), a miss gives HD95 373 |
| `test_calculate_metrics_6_regions_lesion_wise_per_case` | Per-case metrics for all 6 regions and their case means, with not-scored cases skipped |
| `test_trainer_checkpoint_score_equals_evaluate_on_same_predictions` | On 4 synthetic cases with NET specks and a CC false positive, the trainer path equals `score_run(...).summary.checkpoint_score` to 1e-12 (check 4 is the same on real data) |
| `test_resume_drops_a_best_score_from_another_definition` | Resuming a run whose best score came from an older definition resets it, keeps the old best file as `*_pre_d016.pt`, and the new best carries `score_def` |
| `test_combined_score_and_floor_ok_contracts` | `combined_score` = mean over regions of mean(F1, gDice, gNSD); a false positive on an absent class counts; nothing scored = -1.0 (never a best) |
| `test_early_stopping_triggers_when_patience_reached` | Early stopping on a flat strict score |
| `test_snapshots_every_n` | Snapshots are written every N epochs and carry `score_def` |

### Other test files (unchanged by D-016)

| File | Purpose |
|---|---|
| `test_bratsv18.py` (rest) | Trainer CLI, splits and locking, staging, failure handling (OOM, non-finite loss, zero-update epochs), atomic checkpoints, normalisation, augmentation, sampling, post-processing, validation cadence, architecture contract |
| `test_bratsv18_v2.py` (rest) | Cache v2 path: config files, input specs, CLAHE channels, cache readers, resume guards, status file on every exit, `src.train` entry point |
| `test_bratsv18_pure_python.py` | Static checks on `Bratsv18.py` and the floor and ECE helpers |
| `test_b0.py` | B0 recipe (D-014): PlainUNet matches the nnU-Net plan, soft Dice, deep supervision, poly LR, class sampler, refusing cache v1 and other recipes |
| `test_infer.py` | `infer.py`: npz and meta output, failed cases recorded, gating flag, resume-checkpoint layout, cache-space vs native NIfTI, float16 probabilities |
| `test_bratsv18_ddp.py` | Kaggle 2×T4 DDP path replayed on CPU with 2 processes: rank faults, OOM handling, shard sampler, rank 0 owns logs and checkpoints, resume across Colab and Kaggle layouts |
