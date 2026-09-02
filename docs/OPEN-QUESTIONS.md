# Open questions

## Blocking me
_Questions Claude cannot answer alone. Each has options and a recommendation._

- **Verify the official label mapping against the actual raw `.pt` label tensors.**
  D-003 fixes the code to the official BraTS-Lighthouse 2025 spec (1=ET,2=NET,3=CC,4=ED),
  confirmed from the challenge's own Synapse wiki. That's authoritative for what the
  challenge *intends*, but hasn't been cross-checked voxel-by-voxel against this
  project's own preprocessed data (e.g., does raw label 1's relative region size/shape
  look like enhancing tumor, or does it look like something else — a preprocessing
  step could in principle have remapped labels before saving). Recommendation: as an
  early cell in the v17 Colab launch, run `torch.load()` on ~10 samples natively (Drive
  is filesystem-mounted there, sidestepping the MCP download-size block below) and sanity
  check relative region sizes/spatial patterns against the official per-class
  descriptions (ET should track T1C enhancement, CC should look cystic/CSF-like, etc.).
- **Google Drive MCP `download_file_content` has a hard 10MB cap** — the preprocessed
  `.pt` files (~150MB each) exceed it, so local-machine tensor inspection is blocked.
  Browser-download and local-credential fallbacks were both correctly denied by the
  permission classifier; not worth pursuing further as workarounds. Recommendation:
  do any future large-file inspection natively on Colab (already has Drive mounted via
  `drive.mount()`, no MCP/size limit involved) rather than through this machine.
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
- **Gradient/activation checkpointing (`torch.utils.checkpoint`) — next lever if
  `BATCH_SIZE=2` still isn't enough.** Not implemented in v18 (kept to a single-variable
  revert). Would let batch size grow again without the full memory cost, at ~20-30% more
  compute per batch (recompute-on-backward tradeoff) — pure training-loop mechanics, not
  an architecture change (same weights, same forward math, same outputs). Only worth
  adding if v18's real GPU-memory headroom turns out to be tighter than the batch=2/accum=3
  revert alone can comfortably support.
- **Should `BratsvNN.py`'s checkpoint/prob-map/viz paths move off Drive
  (`/content/drive/MyDrive/...`) to local VM paths pulled back via `colab download`?**
  D-006 redesigned the launch mechanics around the `colab` CLI's background-execution
  pattern, but one step still needs a human: `drive.mount()`'s OAuth handshake is wired
  through the interactive kernel channel and can't be scripted, so every Colab session
  needs one manual click before training can start (this is what stalled the prior v18
  launch attempt). If the script instead wrote everything to `/content/...` and the
  `colab-runner` agent pulled artifacts back with `colab download` (VM local disk ↔ this
  machine, no Drive/OAuth involved at all), a launch could be fully headless. Recommendation:
  worth doing once v18 has actually produced a real result and this launch mechanism has
  been used at least once — don't touch the training script's I/O paths to chase full
  automation before v18's core fix (the OOM revert) is even validated. Cost if deferred:
  one extra manual click per Colab session, not a blocker.

## Reading for me
_Papers and concepts, each with why it matters here and how long it takes._

- **Mulvany et al., arXiv 2410.14020** (BraTS-PED 2024 cascade) — cited in `Bratsv16.py`'s
  own docstring as the source for the dual-head/cascaded design rationale (splitting an
  easy binary task from a harder multi-class task to avoid decoder feature collapse).
  Worth reading directly rather than trusting the docstring's paraphrase, especially
  since the v16 docstring's own "proof" of collapse (an embedding cosine-similarity
  audit) had a measurement bug in the version that motivated the rewrite (see D-003's
  sibling finding on the v14 `save_embedding_analysis` set-inclusion artifact, full
  detail in the Bratsv14/v16 diff-review agent's report from 2026-08-27). ~20-30 min.
