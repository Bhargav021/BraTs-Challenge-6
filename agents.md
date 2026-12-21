# Codebase Agent Guide & Calibration Run Tracker

Directory: `BraTs-Challenge-6/codebase/`

## Purpose
This directory holds the flat training script lineage (`Bratsv8.py`–`Bratsv18.py`), with `Bratsv18.py` as the active BraTS-PEDs 2025 training & evaluation script.

Rules when modifying or running scripts here:
- Do **not** alter `UNet3D` or auxiliary architecture definitions unless explicitly requested; verify architectural invariance with `tests/test_bratsv18_pure_python.py`.
- Always verify syntax (`python3 -m py_compile codebase/Bratsv18.py`) and run `tests/test_bratsv18_pure_python.py` locally (and `tests/test_bratsv18.py` + `--alignment-check-only` on the PyTorch/GPU runtime).
- Store every run's `train.log`, `splits_v18.json`, `metrics_v18.jsonl`, `status_v18.json`, checkpoints, `prob_maps_v18/`, and `viz_v18/` inside its own dedicated Drive folder `/content/drive/MyDrive/brats_runs/<run_id>/` via `--output-dir`.
- Log every new calibration/training run in the **Calibration & Run History** table below with exact observed metrics (never estimate or carry over unverified numbers).

---

## Standard 15-Epoch L4 Calibration Run Protocol

1. **Upload script** from repo root parent (`~/BraTS2025`):
   ```bash
   colab upload -s <session> BraTs-Challenge-6/codebase/Bratsv18.py /content/Bratsv18.py
   ```
2. **Launch in background** (all outputs & `train.log` under `MyDrive/brats_runs/<run_id>`):
   ```bash
   echo 'import os, subprocess; out="/content/drive/MyDrive/brats_runs/<run_id>"; os.makedirs(out, exist_ok=True); log=open(f"{out}/train.log", "w", buffering=1); p=subprocess.Popen(["python3", "-u", "/content/Bratsv18.py", "--data-dir", "/content/drive/MyDrive/InputScans_Final", "--output-dir", out, "--local-ckpt-dir", "/content", "--stage-local", "--calibrate-l4", "--no-resume"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True); print("Started PID:", p.pid)' | colab exec -s <session>
   ```
3. **Tail log**:
   ```bash
   echo 'print("".join(open("/content/drive/MyDrive/brats_runs/<run_id>/train.log").readlines()[-50:]))' | colab exec -s <session>
   ```

---

## Calibration & Run History

| Run ID / Date | Script & Config | GPU / Data | Status | Key Observed Results | Notes / Action |
|---|---|---|---|---|---|
| `v15` / `v16` (pre-2026-08-22) | `Bratsv16.py` (historical Drive checkpoints `best_brats_v15.pt`, `best_brats_v16.pt`) | Colab (legacy) | Historical baseline (unverified metrics) | No local metrics file preserved; old `ET_LABEL=3` / `TC_LABELS=(1,3,4)` bug and `MIN_C1_DICE_TO_SAVE=0.0` | Superseded by `D-003` label fix; needs eval before numerical comparison |
| `v17` (2026-08-31) | `Bratsv17.py` (`BATCH_SIZE=7`, `ACCUM_STEPS=7`, `INIT_FILTERS=24`) | Colab L4 (`Untitled1.ipynb`) | Failed (0 updates) | 126/126 epoch-1 batches raised `CUDA out of memory`; session cut off at ep1 HD95 | Root-caused in `D-005`; weights invalid |
| `v18` launch attempt 1 (2026-09-02) | `Bratsv18.py` (`BATCH_SIZE=2`, `ACCUM_STEPS=3`) | Colab L4 (`v18`) | Blocked pre-training | `colab drivemount` timed out (`ValueError: mount failed`) in non-TTY agent | `D-007`: Drive must be mounted interactively before launching |
| `v18` early L4 test (2026-10-04) | `Bratsv18.py` (`BATCH_SIZE=2`, `ACCUM_STEPS=3`, Drive-FUSE direct) | Colab L4 | Partial (ep1 stopped at 29/442 batches) | Passed `ALIGN-CHECK v18`; 0 OOMs; `gn=2.27`, `ema=2.09`; `24.1 sec/it` (I/O bound); `[CacheRAM] 100.0→35.1 GB` | Confirmed L4 memory fit; motivated `--stage-local` + RAM telemetry |
| `v18_l4_calibRev_r2` (2026-12-12) | `codebase/Bratsv18.py` (`--stage-local --calibrate-l4 --no-resume`, `--local-ckpt-dir /content`, 6-region lesion Dice/NSD `combined_score`, zero-BG norm, lesion-centered sampling, present-class Dice + focal CE, whole-tumor `postprocess`) | Colab L4 (`v18`), 219 train / 39 val (`00024` & `00098` excluded), `37.18 GB` staged in `1215.0s`, cache `18.644 GB / 35.3 GB` (`0` evictions) | **In progress** (Ep 1 observed) | **Ep 1**: `seg_loss=2.2956` (`3.3226→2.3718`), `val_loss=1.8424`, `train=1588.5s`, `total=2549.3s (42.49m)`; `FULL-VAL (n=39)`: `CombScore=0.1186`, `Floor=✗` (`WT_rec=0.631`), `WT LesDice=0.2835 / LesNSD=0.2132 / VoxDice=0.5820 / HD95=50.7mm`, `TC LesDice=0.2701 / LesNSD=0.2052 / VoxDice=0.5771`, `c2/NET LesDice=0.2476 / LesNSD=0.2043 / VoxDice=0.5052`; `c1/ET=0.0000` (`fn_miss=30`), `c3/CC=0.0000` (`fn_miss=17`), `c4/ED=0.0000` (`fn_miss=12`); `[CC audit] N=346 p10=4`, `[ET audit] N=624`; `HNM=0` | All scoring, caching, and sampling fixes verified live. Watch Ep 3/6/9/12/15 `FULL-VAL` to confirm `c1/ET`, `c3/CC`, `c4/ED` wake up and ep2+ train time drops with warm cache (`misses=0`). Minor follow-up: update stale startup banner prints in `run_training` (`CombScore=...`, `c1/c2/c3`). |
