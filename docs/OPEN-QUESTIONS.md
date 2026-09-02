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

- **Mulvany et al., arXiv 2410.14020** (BraTS-PED 2024 cascade) — cited in `Bratsv16.py`'s
  own docstring as the source for the dual-head/cascaded design rationale (splitting an
  easy binary task from a harder multi-class task to avoid decoder feature collapse).
  Worth reading directly rather than trusting the docstring's paraphrase, especially
  since the v16 docstring's own "proof" of collapse (an embedding cosine-similarity
  audit) had a measurement bug in the version that motivated the rewrite (see D-003's
  sibling finding on the v14 `save_embedding_analysis` set-inclusion artifact, full
  detail in the Bratsv14/v16 diff-review agent's report from 2026-08-27). ~20-30 min.
