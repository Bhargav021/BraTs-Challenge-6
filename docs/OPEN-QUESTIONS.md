# Open questions

## Blocking me
_Questions Claude cannot answer alone. Each has options and a recommendation._

- **NEW 2026-12-13 — Where are the v18 epoch-9–12 artifacts?** The Drive run dir
  `brats_runs/v18_l4_calib_r1/` only has logs, metrics and checkpoints up to epoch 8
  (status file still says "running"); you said training died at epoch 12. If newer logs or
  a newer `best_brats_v18.pt` exist (Colab VM, another Drive folder), point
  `/evaluate-run` at them; otherwise the epoch-8 best checkpoint is what gets scored.
- **NEW 2026-12-13 — BraTS 2025 scorer parameters are unconfirmed.** `src/metrics/evaluate.py`
  uses the BraTS-2023 reference PED values (dilation 3, 50 mm³ threshold) and NSD at
  1.0 mm. The 2025 Synapse page did not load and the 2023 code has no NSD. Recommendation:
  check the official 2025 evaluation code or forum before the final submission; the
  values are one constant each in `CONVENTIONS`.
- **NEW 2026-12-13 — v19 fixes surfaced by the v18 review (not applied, they change
  training):** (1) `logits_to_probs` gated background `bg = 1 − wt_p·(1−cls_bg)` blocks any
  foreground where `wt_p ≤ 0.5` (the `/evaluate-run` gating A/B measures the cost);
  (2) in-training lesion metrics exclude both-empty cases (`-1`) instead of scoring 1;
  (3) `floor_ok` uses `> 0`, which eps-smoothed values pass; (4) the sampler never targets
  ED (label 4) as a rare class but does target NET, the dominant class; (5) whether
  `codebase/Bratsv18.py` should import `src/metrics/evaluate.py` so training and
  evaluation share one definition. Recommendation: decide after the first scorecard.
- **NEW 2026-12-13 — CLAUDE.md says this machine has no local Drive mount.** `~/gdrive`
  is now an rclone mount (`configs/paths.yaml` updated). CLAUDE.md's "Machine and paths"
  section was left as-is because it is your file; update it if the mount is permanent.
- **NEW 2026-12-13 — `tests/test_bratsv18.py` cannot run.** It imports `Bratsv18.py` from
  the repo root, which is staged-deleted (the script now lives in `codebase/`).

- **[CLOSED 2026-10-05] Verify the official label mapping against the actual raw `.pt`
  label tensors.** Two real preprocessed files (`BraTS-PED-00008-000.pt`,
  `BraTS-PED-00009-000.pt`, downloaded directly to local disk, bypassing the Drive MCP
  cap below) were loaded and inspected directly: `label` is `int64`, values confined to
  `{0,1,2,4}` and `{0,1,2,3,4}` respectively — nothing outside the official 0–4
  BG/ET/NET/CC/ED range. This doesn't re-derive *which* label means ET vs CC from first
  principles (that would need a spatial/visual check against T1C enhancement), but it
  does confirm nothing in the save pipeline produces out-of-spec label values that would
  contradict D-003's relabeling fix. See D-008.
- **[CLOSED 2026-10-05] Identity of `Bratsv18.py`'s 5th input channel (`IN_CHANNELS=5`).**
  Confirmed from the same two `.pt` files plus `PreprocessingScans.py` lines 273-279:
  channels 0-3 are `t1c, t1n, t2f, t2w` (8-bit CLAHE-enhanced, range 0-255); channel 4 is
  `get_gradient_magnitude(image_enhanced[0])` — the gradient magnitude of the enhanced
  t1c channel, range ~0-93, not integer-quantized. It is an engineered feature, not a
  5th MRI modality. Channel order also matches `Bratsv18.py`'s own viz code (lines
  1624-1625, which reads channel 0 as t1c and channel 2 as t2f) — internally consistent,
  not a bug. See D-008.
- **Google Drive MCP `download_file_content` has a hard 10MB cap** — the preprocessed
  `.pt` files (~150MB each) exceed it, so Drive-based tensor inspection is blocked.
  Browser-download and local-credential fallbacks were both correctly denied by the
  permission classifier; not worth pursuing further as workarounds. (Worked around once
  by downloading two sample files directly to local disk outside the MCP — see D-008 —
  but that isn't a repeatable bulk-inspection path.) Recommendation: do any future
  large-file inspection natively on Colab (already has Drive mounted via
  `drive.mount()`, no MCP/size limit involved) rather than through this machine.
- **NEW — no exclusion list for the 4 known-bad cases TCIA documents, and no
  `configs/splits.json` exists yet.** The official collection doc
  (`docs/literature/collection-brats-peds-facts.md`) lists `BraTS-PED-00024-000`
  (training, skull-stripped), `BraTS-PED-00098-000` (training, t1c skull-stripped),
  `BraTS-PED-00281-000` / `BraTS-PED-00287-000` (validation, orientation/tilt issues).
  `PreprocessingScans.py` has no filter for these IDs. If any are present in whatever
  local `BraTS-PEDs2024_Training` snapshot `data_root` points at, training on `00024`/
  `00098` as-is would silently violate CLAUDE.md rule 1 (no skull-stripped inputs). Not
  confirmed either way yet — the two inspected samples (`00008`/`00009`) aren't among
  the 4 flagged IDs. Recommendation: grep the local/Drive-mirrored `InputScans_Final`
  (or its processed-patients log) for these 4 IDs before the next training launch; if
  present, exclude them when `configs/splits.json` is finally generated.
- **NEW — local preprocessing ran against `BraTS-PEDs2024_Training` (line 26 of
  `PreprocessingScans.py`), not confirmed identical to the updated 457-patient
  2025/12/19 TCIA release now documented in `collection-brats-peds-facts.md`.** Likely
  overlapping but not verified identical (patient counts, QC fixes may differ). Doesn't
  block current work but should be a caveat on any claim that this project's `.pt` files
  are "the" BraTS-PEDs 2025 dataset.
- **v16's real baseline score is still unknown.** No metrics/log file was found
  alongside `best_brats_v16.pt`/`prob_maps_v16/`/`viz_v16/` on Drive, and the user
  doesn't recall the number. Needs an actual eval pass (load the checkpoint, run
  inference on the held-out split) before "v18 beat v16" can be claimed with a number
  attached — currently there's nothing to numerically compare v18 against yet. (v17 is
  also not a usable comparison point: it never completed a real training step — see
  D-005 — so it has no dice number either, just the OOM-diagnosis it's kept for.)
- **A100 vs L4 for v18 — try L4 first, revisit with real numbers.** D-005: v17's 100%
  OOM was a batch-size bug (`BATCH_SIZE=7` on an L4), not evidence that L4 itself is
  underpowered. v18 reverts to `BATCH_SIZE=2`/`ACCUM_STEPS=3`, which should fit L4's 24GB
  comfortably. Recommendation: launch v18 on L4 (cheaper per compute-unit-hour), read the
  real per-epoch wall-clock time from `colab status`/the training log, and only move to
  A100 if that number makes 120 epochs impractical within realistic session-length/budget
  constraints — at that point A100's ~2-3x raw throughput is worth its higher unit cost,
  now that memory is no longer the blocking failure mode. Don't spend the A100 upgrade on
  a problem (OOM) that a hyperparameter revert already fixes.
  **[PARTIALLY CLOSED 2026-10-04]** First real v18 log confirms the memory half of this
  question: `ALIGN-CHECK v18` passed all 8 checks (dual-head I/O, loss finite, gradient
  flow, etc.), and epoch 1 ran 29/442 batches with no OOM and healthy GradNorm
  (gn=2.27, ema=2.09, in the 1.1–2.8 "normal" band from D-00x/[V13-1]). So
  `BATCH_SIZE=2`/`ACCUM_STEPS=3` does fit L4 24GB in practice, not just in theory —
  that sub-question is closed. **Still open:** the actual per-epoch wall-clock number
  needed to decide A100-vs-L4. Observed rate was 24.1 sec/it, 442 batches/epoch →
  ~3h for epoch 1's train loop alone — but this is almost certainly I/O-bound (cold
  Drive-FUSE reads into a not-yet-warm cache, see the new cache-size item below), not
  a compute-bound number, so it can't be used directly to size A100 benefit yet. Need
  an epoch 2+ `sec/it` reading (post cache-warm) before this decision is answerable.
- **NEW — `CACHE_SIZE_GB=100` is not what v18 actually gets at runtime.** The v18 log
  shows `[CacheRAM] capped 100.0→35.1 GB (70% of 50.2 GB free)` — this Colab instance
  only has 50.2GB free system RAM, so `_safe_cache_limit()` caps the requested 100GB
  cache down to 35.1GB. The `[V17-5]` docstring's claim that "the entire ~40GB dataset
  should fit in the cache with no further Drive reads" is now in question: 35.1GB <
  ~40GB means some scans will evict and reload every epoch, not just warm once on
  epoch 1. This directly affects whether per-epoch time drops after epoch 1 (see
  above) and wasn't previously flagged as a risk. Recommendation: on the next launch,
  log actual cache hit/evict counts (or just watch whether epoch 2's `sec/it` drops
  toward a compute-bound rate) before assuming the persistent-cache fix delivers the
  speedup it was designed for; if it doesn't, options are a higher-RAM Colab tier or
  shrinking the on-disk/in-cache footprint (e.g. the existing fp16 `img16` cache
  storage is already a partial mitigation, see `ImprovedBraTSDataset._load`).
- **Gradient/activation checkpointing (`torch.utils.checkpoint`) — next lever if
  `BATCH_SIZE=2` still isn't enough.** Not implemented in v18 (kept to a single-variable
  revert). Would let batch size grow again without the full memory cost, at ~20-30% more
  compute per batch (recompute-on-backward tradeoff) — pure training-loop mechanics, not
  an architecture change (same weights, same forward math, same outputs). Only worth
  adding if v18's real GPU-memory headroom turns out to be tighter than the batch=2/accum=3
  revert alone can comfortably support.
- **`colab drivemount` cannot be completed by an agent at all — confirmed structural
  blocker, not a timing issue (2026-09-02, D-007).** Two live launch attempts of v18
  both failed the same way: `colab drivemount -s v18` prints a real, correct consent URL
  (`drive_auth_needed`, scoped to `blimbasi@usc.edu`), but the CLI's local gate — a
  `tty.readline()` meant to pause until a human presses Enter after clicking — returns
  immediately (no process left running, no genuine wait) because a background agent has
  no controlling TTY attached. The kernel-side `drive.mount()` then burns its own
  internal ~120s timeout waiting for a "credentials ready" signal that never arrives and
  raises `ValueError: mount failed`. This reproduced identically on a second attempt
  *after* the user had genuinely clicked "Allow" on the first URL — confirming it's not
  a race, and that each `colab drivemount` invocation mints a fresh single-use
  credential nonce (the earlier click doesn't carry over to a retry). Net effect: **no
  script that hardcodes `/content/drive/MyDrive/...` paths (every `BratsvNN.py` so far)
  can be launched by an agent through the `colab` CLI today** — Drive access has to be
  established by a human in a real terminal, or avoided entirely.
  Options: (a) the user runs `colab drivemount -s <run_id>` themselves via the `!`-prefixed
  command (a genuine TTY, so the Enter-press is real) once per session, before handing off
  to the agent for everything else; (b) use channel 2 (`colab-mcp`, a notebook already open
  in the user's own browser) where `drive.mount()` shows a real interactive popup, sidestepping
  the CLI/TTY gap entirely; (c) move `BratsvNN.py`'s checkpoint/prob-map/viz/data paths off
  Drive to local VM paths (`/content/...`), with `colab-runner` pulling artifacts back via
  `colab download`/pushing via `colab upload` — no Drive/OAuth involved at all, fully
  headless, but touches the training script's I/O and (for `data_root`) means re-copying
  ~40GB of preprocessed data onto each fresh VM instead of reading it from an already-mounted
  Drive. Recommendation: (a) for the next attempt (cheapest, zero script changes); revisit
  (c) if this needs to happen unattended/repeatedly enough that the one manual step becomes
  the real bottleneck. Not decided — needs your call before the next launch attempt.
  Evidence: `.claude/agent-memory/colab-runner/colab_drivemount_oauth.md` (both attempts'
  full diagnosis); `colab log -s v18` timestamps (`drive_auth_needed` → `automation_result`
  failure, ~120s apart, matching `google.colab.drive.mount()`'s own default timeout).

## Reading for me
_Papers and concepts, each with why it matters here and how long it takes._

- **BraTS lesion-wise metrics** (BraTS-2023-Metrics README and `metrics.py`,
  github.com/rachitsaluja/BraTS-2023-Metrics) — exactly how lesions are matched, why
  dilation merges nearby fragments, and why a missed small lesion costs as much as a
  missed large one. This is the scoring rule our `src/metrics/evaluate.py` copies. ~20 min.
- **Nikolov et al. 2021, "Clinically applicable segmentation of head and neck anatomy…"**
  (the surface Dice / NSD paper) — what NSD measures that Dice does not (boundary
  agreement within a tolerance), and how the tolerance choice changes the number. ~30 min
  for the method section.
- **nnU-Net (Isensee et al. 2021), sections on loss and sampling** — the baseline answer
  to "a rare class is never predicted": Dice + CE and foreground oversampling, before any
  class weights. Relevant because v18's ET/CC/ED never get predicted. ~30 min.

- **Mulvany et al., arXiv 2410.14020** (BraTS-PED 2024 cascade) — cited in `Bratsv16.py`'s
  own docstring as the source for the dual-head/cascaded design rationale (splitting an
  easy binary task from a harder multi-class task to avoid decoder feature collapse).
  Worth reading directly rather than trusting the docstring's paraphrase, especially
  since the v16 docstring's own "proof" of collapse (an embedding cosine-similarity
  audit) had a measurement bug in the version that motivated the rewrite (see D-003's
  sibling finding on the v14 `save_embedding_analysis` set-inclusion artifact, full
  detail in the Bratsv14/v16 diff-review agent's report from 2026-08-27). ~20-30 min.
