# B0 checkpoint selection (D-018) and post-processing tuning (D-019), 2026-12-21

Score: strict 2026 PED checkpoint score, `SCORE_DEF` d018 (mean over 6 regions of mean(F1 ckpt, global Dice,
global NSD); F1 ckpt treats GT specks <= 10 voxels as ignore regions). All numbers from `Evals/src/metrics/evaluate.py`.

| Path | What it is |
|---|---|
| `b0-snapshot-select.log` | Kaggle kernel `lbhargav0914/b0-snapshot-select` log (T4 x2) |
| `sel/ep050..ep100/` | val (39) inference + both scorecards per snapshot, B0-as-trained post-processing (`pred_post`) |
| `sel/selection.json` | argmax of the checkpoint score: ep095 |
| `sel/train/` | ep095 on the 220 train cases (two halves, merged), both scorecards |
| `pp_d019/` | tuner run 1 (adopted): `pp_tune.json` (rule, curves train/val, search log, 5-fold val CV), `pp_tune.log` |
| `pp_d019/val_ep095/` | ep095 val with the D-019 rule (`pred_tuned`), both scorecards; `paired_vs_current.txt` |
| `pp_d019_ext/` | tuner run 2, extended grids (ED 800, WT 400): rejected, loses on val; same files |

## Checks (`verification/`)

| File | Check | Result |
|---|---|---|
| `rescore_vs_kaggle.txt` (`rescore_sel.py`) | local `evaluate.py` re-score of all 11 snapshots vs Kaggle scorecards | diff 0.0, argmax ep095 |
| `tuner_vs_eval.py` | `pp_tune` objective with the current rule vs `evaluate.py` | diff 0.0 |
| `paired_winner_vs_others.txt` | ep095 vs each snapshot, case-bootstrap CI of the checkpoint-score difference | vs ep090 +0.0115 [+0.0014, +0.0221]; no single region significant |
| `rerank_under_tuned_pp.txt` | all 11 snapshots re-scored under the D-019 rule | all gain (+0.006 to +0.023); ep095 still top |
| `production_pp_equals_tuned.txt` | `Bratsv18.postprocess` (D-019 constants) vs the tuner's `pred_tuned` | 0 voxels differ, 39 cases |
| `pytest_by_file.log` | eval-tests, one file at a time, throttled | see file |

Not corrected for picking the best of 11 snapshots. Train predictions are in-sample (see D-019).
