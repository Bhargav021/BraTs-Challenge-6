# Code outline

Made with graphify (code only) on 2026-12-29. Refresh the graph with `graphify update .`; ask it with `graphify callers NAME`, `graphify def NAME`, `graphify outline FILE`.
The graph (`graphify-out/`) is local and not in git. `.graphifyignore` leaves out archives, notebooks and results.

## The live path, in running order
| Step | File | Entry points |
|---|---|---|
| Build the cache | `src/data/preprocess.py` | `build_case`, `load_case`, `normalize`, `to_native` |
| Folds | `src/data/cv_folds.py`, `configs/cv5/` | `make` |
| Train | `src/train.py` runs `codebase/Bratsv18.py` | `main`, `run_training`, `CacheV2Dataset`, `_ShardSampler` |
| Network | `src/models/plain_unet.py` (P0), `resenc_unet.py` (parked) | `PlainUNet` |
| Predict | `Evals/src/infer.py` | `main`; uses the trainer's sliding window and `postprocess_labels` |
| Score | `Evals/src/metrics/evaluate.py` | `rare_score`, `checkpoint_score` |
| Compare | `Evals/src/probe3_stats.py`, `experiments/half_data/stats.py` | `analyse` |
| Kaggle | `scripts/kaggle/accounts.py` (quota, launch), `push_probes3.sh` (package, push), `probes3.py` (runs on Kaggle) | |

## Change with care
- `codebase/Bratsv18.py`, `Evals/src/infer.py` and **any `.py` under `src/`** are in P0's code hash. A change there makes new runs not comparable with P0. New study code goes in `experiments/<name>/`.
- `load_case` and `normalize` are among the most connected functions: training, inference, audits and tests all use them.
- `scripts/kaggle/probes3.py` is outside the code hash, but inside the freeze of `experiments/half_data/`.
- `Bratsv8.py` to `Bratsv16.py`, `3DdensTransModel.py`, `legacy/` and the notebooks are history. Nothing live imports them.

## Studies on fixed P0 maps (CPU, no training)
- `experiments/naming_diag/`: where CC and ED naming fails; `ed/` holds the ED part. Exploratory scripts, kept as evidence.
- `experiments/cut_fix/` (failed), `experiments/t2_stretch/` (failed), `experiments/offset_check/` (frozen; its `half` step waits for the half-data verdict), `experiments/cyst_reader/` (parked).
- `offset_check` and `t2_stretch` reuse `cut_fix.py` and `naming_diag/c_full.py`. `offset_check/DEPS.sha256` freezes those files: do not edit them before that check has run.

## Tests
`.venv-eval/bin/pytest`. Half-data: `eval-tests/test_half_data.py`. Trainer: `test_b0.py`, `test_bratsv18*.py`. Kaggle kernel: `test_probes3_infer.py`. Scorer: `test_evaluate*.py`.
