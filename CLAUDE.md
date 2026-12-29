# BraTS-PEDs 2025 — Project Instructions

## What this project is
Pediatric brain tumor segmentation for the BraTS-PEDs 2025 challenge (MICCAI/Synapse).
4 input MRI modalities: T1N, T1C, T2W, T2F. Data is **defaced but NOT skull-stripped** —
validation/test data is also not skull-stripped, so **never train on skull-stripped inputs.**

Labels (voxel-wise, 4 classes + background):
- 1 = ET  (enhancing tumor)
- 2 = NET (non-enhancing tumor)
- 3 = CC  (cystic component)
- 4 = ED  (peritumoral edema)
Derived regions: TC = 1+2+3, WT = 1+2+3+4.

Official metrics: **lesion-wise Dice** and **Normalized Surface Distance (NSD)** over
six regions (ET, NET, CC, ED, TC, WT). Plain voxel-wise Dice is a proxy only — never
report it as if it were the challenge score.

## Repository layout
- `configs/*.yaml` — one file per experiment; never hardcode hyperparameters in code
- `docs/` — PROGRESS.md, DECISIONS.md, OPEN-QUESTIONS.md, MODEL-REFERENCE.md, ADR-001, literature/. The docs now live in the
  vault, `/home/bhargav/BraTS2025/BraTS/docs/`. The repo's own `docs/` is deleted; do not restore it.
- `legacy/preprocessing/` — retired preprocessing code, provenance only

### Research state (updated 2026-12-27)
- **Read `/home/bhargav/BraTS2025/BraTS/docs/FINDINGS.md` before researching, testing or proposing anything.** It is the ledger of settled
  results (baselines, where the score is lost, closed levers, power facts), with one evidence path per line. Add a line whenever a result lands.
- Current baseline: plain nnU-Net recipe (B0 / P0, `--recipe b0`). Round 3 (`docs/PROBE-PROTOCOL-3.md`): P0 has 5 valid folds; arm E is not started.
  The T check (tumour-relative channels, CPU) is in `experiments/probes3/t_check/`. Pending user decisions are at the top of `OPEN-QUESTIONS.md`.

### Current state (2026-12-19)
- **Data path: built (cache v2, ADR-001).** `src/data/preprocess.py` builds the cache and holds
  `load_case(base_path, clahe_path=None, clahe_mods=None)`, `normalize`, `grad_mag`, `to_native` and
  `write_nifti`. A3 loads only CLAHE(t1c): pass `clahe_mods=["t1c"]`; None appends every sidecar channel (t2f, t1c). `src/data/proxy.py` is the
  CLAHE proxy. The cache is verified (352/352 cases ok, 261/261 exact round trips to the raw seg).
  It lives in `/home/bhargav/BraTS2025/cache_v2/` and on Drive in `MyDrive/cache_v2/` (23 GB).
  Every new run reads cache v2. The legacy caches A, B and C never mix with it.
- **Trainer (user decision, 2026-12-19):** cache v2 support goes into `codebase/Bratsv18.py`, edited in
  place. The old code stays on GitHub. `src/train.py` is the rule 3 entry point; it runs `codebase/Bratsv18.py` `main()`. There is no Bratsv19. Plan:
  `/home/bhargav/BraTS2025/BraTS/docs/superpowers/plans/2026-12-19-bratsv18-cache-v2-training.md`.
- **Legacy preprocessing is retired.** `PreprocessingScans.py`, `nyul_standardization.py`,
  `Preprocessing-Scans.ipynb` and `BraTS_OPtimizations.ipynb` moved to `legacy/preprocessing/`.
  Its README maps each file to the cache it wrote. They are provenance only, and nothing imports them.
- **Still flat at the repo root:** `3DdensTransModel.py`, `ScansVisualization.ipynb` and the DenseTrans
  notebooks. Do not restructure the rest into `src/` until that is explicitly decided
  (see `OPEN-QUESTIONS.md`) — explain the tradeoff first.
- Google Drive also holds real run artifacts from prior work outside this repo
  (`best_brats_v15.pt`, `best_brats_v16.pt`, `prob_maps_v16/`). That history predates
  `experiments/` and isn't reconstructable from git alone; ask before assuming what a given
  checkpoint version represents.

## Non-negotiable rules
1. **No skull-stripping** anywhere in the training or inference pipeline.
2. **Patient-level splits only.** Never split by patch, slice, or augmented copy.
   The split file `configs/splits.json` is generated once and committed; do not regenerate it silently.
3. **Every experiment gets a config file and a run ID.** `python -m src.train --config configs/<name>.yaml`
   must be the only way training starts.
4. **Never report a number that was not produced by `src/metrics/evaluate.py`.**
   If you estimate, label it as an estimate.
5. **Never claim a training run succeeded unless you have read the log.** Read
   `experiments/<run_id>/train.log` or the Drive mirror before reporting results.
6. Do not delete or overwrite files under `experiments/` or the preprocessed data directory.
7. Prefer editing existing modules over creating parallel copies. No `train_v2_final_FIXED.py`.

## Machine and paths
- Local dev machine: Linux, no GPU, no local Google Drive mount. Code editing, CPU-only
  tests, and log/metric analysis only. GPU training happens on Colab.
- The Google account for Colab is **blimbasi@usc.edu** — see `configs/paths.yaml`.
- Colab bridge (CLI, live notebook, Drive fallback): see the `colab-bridge` skill.

## Working agreements with me (the human)
- Explain before you implement anything architectural. Give me the tradeoff, not just the code.
- When a decision needs my input, append it to `docs/OPEN-QUESTIONS.md` and tell me — don't guess.
- After any substantive session, update `docs/PROGRESS.md` and `docs/DECISIONS.md`.
- I want to learn this domain, not just ship it. Flag papers/concepts I should read in
  `docs/OPEN-QUESTIONS.md` under "Reading for me".

## Delegation policy
Use subagents for anything that generates volume you won't reference again — literature
searches, log parsing, full-repo scans, ablation sweeps. Return summaries, not transcripts.
See `.claude/agents/` for the specialist roster.
