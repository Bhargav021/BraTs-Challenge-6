# Decision record

One entry per real decision. Never edit an accepted entry — supersede it.

## D-001: Evaluate with the official lesion-wise metrics from day one (YYYY-MM-DD)
Status: accepted
Context: BraTS-PEDs 2025 scores lesion-wise Dice and NSD over six regions. Voxel-wise
Dice on a validation split systematically overstates performance, especially for
multifocal disease, and would make every downstream comparison misleading.
Options: (a) start with voxel Dice for speed, swap later; (b) build the official
harness first.
Decision: (b). `src/metrics/evaluate.py` is the only source of reported numbers.
Consequences: slower start; every result is comparable to the leaderboard from run 1.
Evidence: challenge evaluation description.

## D-002: Colab bridge uses the official `colab` CLI + `colab-mcp`, not a manual SSH tunnel (2026-08-22)
Status: accepted
Context: initial setup used a cloudflared quick tunnel (`scripts/colab_ssh_setup.md`) so
Claude could get a shell on the Colab VM. It failed in practice — Cloudflare error 1033
within minutes of setup, on two separate tunnel attempts. Root cause: Colab's ToS
disallows unmanaged remote-control shells on free tier and kills them without warning.
Options: (a) keep debugging the cloudflared tunnel; (b) adopt Google's official
`google-colab-cli` (headless `colab new`/`exec`/`run`/`log`/`download`, built-in
keep-alive) and `colab-mcp` (MCP server bridging to a notebook already open in the
browser, lists Claude Code as a supported client) — both shipped June 2026.
Decision: (b), both tools. `colab` CLI is the primary path for launching/polling runs
from this machine; `colab-mcp` is for live debugging of a notebook the human is running
by hand. The git + Drive-mirror + manual-cell-paste bridge is kept as a documented
fallback only (`.claude/agents/colab-runner.md`, `scripts/colab_bootstrap.py`).
Consequences: one-time interactive OAuth login required for the `colab` CLI
(`--auth oauth2`, account `blimbasi@usc.edu`); GPU tier availability still depends on
the account's Colab subscription/compute-unit balance (`colab pay`).
Evidence: `scripts/colab_ssh_setup.md` superseded-notice; googlecolab/google-colab-cli
and googlecolab/colab-mcp READMEs on GitHub.

## D-003: Corrected the raw label→class mapping to the official BraTS-PEDs 2025 spec (2026-08-27)
Status: accepted
Context: `Bratsv14.py`/`Bratsv16.py` hardcoded `ET_LABEL=3, TC_LABELS=(1,3,4)`,
`_CLASS_NAMES=['BG','NETC','ED','ET','CC']`, justified by an inline comment as "verified
for THIS dataset" from an internal 40-case sample (relative region-size heuristic).
CLAUDE.md states the opposite: `1=ET, 2=NET, 3=CC, 4=ED`. The two could not both be
right, and getting this wrong would mean every "ET Dice" ever logged was scoring the
wrong region.
Options: (a) trust the script's internal heuristic; (b) trust CLAUDE.md; (c) check the
raw NIfTI label values directly against the dataset's own documentation; (d) check the
official BraTS-PEDs 2025 challenge task page.
Decision: (d). Fetched the official BraTS-Lighthouse 2025 Synapse wiki (Task 6,
"Multi-Consortium International Pediatric Brain Tumor Segmentation" →
"Label Description", `synapse.org/Synapse:syn64153130/wiki/631455`, provided by the
user) via browser automation (WebFetch could not render the page's JS-loaded content).
It states explicitly and authoritatively:
    Enhancing tumor (ET; label 1) · Nonenhancing tumor (NET; label 2) ·
    Cystic component (CC; label 3) · Peritumoral edema (ED; label 4) ·
    TC = 1+2+3 · WT = 1+2+3+4
This matches CLAUDE.md exactly and contradicts the v14/v16 scripts. `Bratsv17.py` fixes
`ET_LABEL=1, NET_LABEL=2, CC_LABEL=3, ED_LABEL=4, TC_LABELS=(1,2,3)` and every downstream
consumer (sampler rare-class targeting, `calculate_metrics`, `combined_score`'s raw-key
wiring, visualization labels, embedding-collapse audit buckets) — full list in the
Bratsv17.py module docstring (V17-1 through V17-6).
Consequences (the important part): every historical "ET Dice" figure from v14/v15/v16
was actually scoring raw label 3, i.e. CC, not ET. TC was computed as ET+CC+ED
(1+3+4) instead of ET+NET+CC (1+2+3) — it silently included edema and excluded NET the
entire time. WT is order-invariant (any nonzero label) so WT numbers were NOT affected
by this bug. The previously-reported "ET Dice = 0.00 on 3 held-out test scans" (an old
checkpoint, `best_brats_stage1_fixed.pt`) should be read as "CC Dice = 0.00" — true ET's
real performance under its correct name has never been directly reported before v17.
The sampler also silently boosted ED (raw 4, ~1.93M voxels in a 50-scan sample — the
single most common foreground label) as a "rare target" while never specifically
targeting NET (raw 2, ~274K voxels, a genuine minority class) at all — fixed in v17 to
target {ET, NET, CC} (raw 1,2,3) instead of the old {1,3,4}.
Not yet independently re-verified: the official spec is authoritative for what the
challenge INTENDS each label to mean, but was not cross-checked voxel-by-voxel against
this project's actual preprocessed `.pt` label tensors (that verification step is queued
in `docs/OPEN-QUESTIONS.md` — blocked locally by a Google Drive MCP 10MB download-size
limit; doable natively on Colab where Drive is filesystem-mounted, no MCP involved).
Evidence: BraTS-Lighthouse 2025 Synapse wiki (official, user-provided URL); CLAUDE.md
(independently states the same mapping); `Bratsv16.py` lines 402-412 (the now-superseded
internal heuristic, for contrast).

## D-004: v17 is a bug-fix-only pass — no new mechanism bundled with the label fix (2026-08-27)
Status: accepted
Context: scrutiny of `Bratsv16.py` (via three parallel Explore-agent reviews) surfaced
six concrete, independent-of-each-other bugs: the label mapping (D-003), a DataLoader
`persistent_workers` gap that silently discards the LRU scan cache every epoch (same
"stalls waiting for the next data slice" symptom as the older `3DdensTransModel.py`, via
a different code path), a checkpoint "best" selection gate with no floor for ET/NET/CC
(`MIN_C1_DICE_TO_SAVE` was explicitly left at 0.0 in v16 with the comment "don't gate on
c1 floor yet" — an author-flagged, deliberately incomplete gate), plus two smaller
knock-on/cosmetic issues. Separately, `ClassAwareHardNegativeMiner` is fully implemented
and collects hard patches every validation pass, but `.sample()` is never called from
the training sampler — a real, cheap, already-built lever for minority-class learning
that's currently dead code.
Options: (a) bundle the bug fixes and the hard-negative-mining wire-up into one v17 run;
(b) bug fixes only in v17, defer the new mechanism to v18.
Decision: (b), per the user's explicit choice and this project's own one-variable-at-a-
time rule (`.claude/agents/model-architect.md`: "Do not change the model and the loss
and the sampling in the same commit... or the ablation is worthless"). v17 isolates
whether the plumbing bugs alone were suppressing minority-class Dice before any new idea
is layered on top.
Consequences: v17 vs v16 is a clean bug-fix comparison. If v17 alone recovers
substantial ET/NET/CC signal, that's a strong, cheap result. If it doesn't, the next
experiment (v18: wire up hard-negative-mining `.sample()`) starts from a trustworthy,
correctly-labeled baseline instead of stacking a new idea on top of unverified bugs.
Evidence: `Bratsv17.py` module docstring V17-1..V17-6; user's answer to the "v17 scope"
AskUserQuestion in this session.

## D-005: v18 reverts BATCH_SIZE/ACCUM_STEPS after v17 OOM'd on every batch of epoch 1 (2026-08-31)
Status: accepted
Context: v17 was launched on Colab (L4, `Untitled1.ipynb`, run dated 2026-08-31). Pulled
the notebook from Drive (170KB, under the 10MB MCP cap) and read its stored cell output
directly, since no local session/log existed and the Colab CLI reported no active
sessions. The log shows **all 126/126 batches of epoch 1 raised
`torch.cuda.OutOfMemoryError`** and were skipped by the existing per-batch try/except in
`train_epoch` (`Bratsv17.py:1872-1875`) — zero gradient updates happened at any point in
the run. The loop still "completed" epoch 1 (tqdm hit 100%, ~49 minutes wall-clock spent
retrying an identically-failing allocation), then fell through to the epoch-1 HD95 sanity
eval (`or epoch==1` in the eval-interval check), where the stored log cuts off — most
likely a Colab session disconnect (consistent with free-tier/Pro session limits noted in
D-002), possibly compounded by allocator/driver state left ragged by 126 consecutive
OOM/`empty_cache()` cycles. `sliding_window_inference` itself is not a likely cause — it
already processes one 1×5×128³ patch at a time and keeps accumulators on CPU, so it isn't
memory-hungry by design.
Root cause: `BATCH_SIZE=7` / `ACCUM_STEPS=7` in `Bratsv17.py`, both carrying trailing
comments `#2` / `#3` — i.e. the code itself recorded a prior config that someone bumped
3.5x/2.3x without re-validating on-GPU. `INIT_FILTERS` was also bumped 20→24 in the same
lineage ("offset by removed aux modules"). At `PATCH_SIZE=128³`, `IN_CHANNELS=5`, a batch
of 7 full-resolution volumes through this dual-head 3D UNet does not fit an L4's 24GB even
under AMP autocast — confirmed empirically, not estimated.
Options: (a) keep BATCH_SIZE=7 and add gradient/activation checkpointing
(`torch.utils.checkpoint`) to make it fit; (b) revert to the values the code's own
comments point to (2/3); (c) reduce PATCH_SIZE instead of batch size; (d) move to a
larger-VRAM GPU tier (A100) and keep BATCH_SIZE=7.
Decision: (b), and only (b), in v18. It's the cheapest, most directly evidenced fix (the
code told us what the safe value was), keeps this an isolated one-variable change per the
project's ablation discipline, and — most importantly — no dice-score comparison of any
kind is possible until *some* version actually completes real training steps, so getting
that working is strictly higher priority than any throughput optimization. (a)/(c)/(d) are
documented as next levers in `docs/OPEN-QUESTIONS.md` rather than bundled in speculatively,
since we don't yet know whether the batch/accum revert alone is sufficient.
On the A100-vs-L4 question the user asked directly: recommend staying on L4 for this v18
run (batch=2/accum=3 should fit comfortably now, and L4 costs meaningfully fewer Colab
compute units/hour). Revisit A100 only if v18's real per-epoch wall-clock time (unknown
until run) makes 120 epochs impractical within the session-length/compute-budget
available — at that point A100's extra throughput is worth the higher unit cost, now that
memory is no longer the blocking failure mode.
Consequences: v17's `best_brats_v17.pt` (if it exists on Drive at all) holds
untrained/random weights and must not be resumed from or compared against — v18 uses
fresh, v18-versioned checkpoint/prob-map/viz paths and does not touch v17's or v16's
artifacts. v16's real baseline score is still unestablished (unchanged from D-003/D-004).
Evidence: `Untitled1.ipynb` (Drive, owner blimbasi@usc.edu, modified 2026-09-01, pulled via
`mcp__claude_ai_Google_Drive__download_file_content`); cell 2 stream output, 126 `[OOM]`
lines counted via grep; `Bratsv18.py` module docstring V18-1.

## D-006: Colab launches go through the `colab` CLI's background-execution pattern, not a blocking `colab exec` (2026-09-02)
Status: accepted
Context: the previous v18 launch attempt stalled indefinitely on a Drive-mount OAuth
consent step and was eventually killed with nothing having run. Investigating why,
against the CLI's own bundled docs (`colab skill`, matching the upstream
googlecolab/google-colab-cli project) surfaced two facts the prior `colab-runner.md`
didn't account for: (1) the CLI's own oauth2 auth (`blimbasi@usc.edu`, confirmed live via
`colab whoami`) is entirely separate from the *VM-side* `drive.mount()` OAuth handshake
that `BratsvNN.py` needs for its hardcoded `/content/drive/MyDrive/...` checkpoint/prob-
map/viz paths — the latter is wired through the interactive kernel's frontend channel and
cannot be scripted or pre-authorized; (2) `colab exec` is designed to be fire-and-forget
(each call authenticates, does one thing, and exits) — blocking a single `exec` call on an
entire multi-hour training run fights that design and is fragile against local network
blips, sleep, or a websocket timeout.
Options: (a) keep trying to script past the Drive-mount prompt; (b) block a long-running
`colab exec --timeout <huge>` call on the whole run; (c) mount Drive once via a
human-in-the-loop click (surfaced, not clicked, by the agent), then hand the actual
training off to a detached background subprocess on the VM (`subprocess.Popen(...)`
writing to a VM-local log file), polling that log file via short, fast `colab exec`
snippets from the outside.
Decision: (c). Rewrote `.claude/agents/colab-runner.md`,
`.claude/skills/launch-run/SKILL.md`, and `.claude/skills/check-run/SKILL.md` around this
pattern. Also formalized GPU selection (default `L4`; validate the `--gpu` string before
calling `colab new`, since an unrecognized value silently falls back to the most expensive
tier, `A100`) and replaced the launch skill's `configs/<run_id>.yaml`/
`experiments/<run_id>/hypothesis.md` gate (never matched this repo's actual flat-script
convention) with a git-clean + script-resolution gate that fits how the project actually
runs today.
Consequences: every future launch has exactly one unavoidable human step (the Drive-mount
click, once per Colab session) instead of zero — but everything before and after that step
is now scriptable and pollable in the background, which is what actually failed last time.
The open question this doesn't resolve: whether it's worth changing `BratsvNN.py`'s
checkpoint/log paths from Drive to local VM paths (pulled back via `colab download`
instead) to remove that one remaining human step entirely — flagged in
`docs/OPEN-QUESTIONS.md` rather than decided here, since it touches the training script.
Evidence: `colab skill` / `colab whoami` output (this session); `~/.config/colab-cli/
history/brats-v18.jsonl` (the actual `drive_auth_needed` event and URL from the stalled
attempt); `colab -h`/`colab new -h`/`colab exec -h`/etc. (real flag surface, this session).

## D-007: `colab drivemount` cannot be completed by an agent — confirmed a hard blocker, launch attempt abandoned for now (2026-09-02)
Status: accepted (as a known limitation; not yet resolved)
Context: acting on D-006's redesigned launch pattern, actually attempted to launch v18
(`colab new -s v18 --gpu L4` succeeded, real L4 confirmed via `colab status`; script
uploaded; requirements installed). The Drive-mount step then failed twice in a row:
attempt 1 printed a consent URL, the user confirmed clicking it, a retry printed a
*second, different* consent URL (each `colab drivemount` call mints a fresh single-use
`dfs_ephemeral` nonce — an earlier click doesn't carry forward to a later invocation) and
also failed with `ValueError: mount failed` after ~120s. `colab log -s v18` timestamps
show `drive_auth_needed` → the failure exactly ~120s apart on both attempts — matching
`google.colab.drive.mount()`'s own internal timeout, not a race against how fast a human
could click. Diagnosis: the CLI's local gate for this flow is a blocking `tty.readline()`
meant to pause until a human presses Enter after clicking the link; a background agent
(no controlling TTY) has that read return immediately instead of genuinely waiting, so the
"credentials ready" signal Google's backend needs is never sent, and the kernel-side mount
just times out. This is structural to running `colab drivemount` from an agent's sandboxed
process, not something a longer timeout or another retry fixes.
Options: (a) keep retrying blindly — rejected, already falsified twice; (b) user runs
`colab drivemount -s <run_id>` themselves via a `!`-prefixed command (real TTY in their own
terminal, so the Enter-press is genuine); (c) route Drive access through `colab-mcp`
instead (a notebook already open in the user's browser gets a real interactive popup,
no CLI/TTY gap); (d) stop depending on Drive mount at all — move checkpoint/data paths to
local VM paths (`/content/...`) with `colab download`/`colab upload` bridging artifacts,
fully headless but touches every `BratsvNN.py` script's I/O and means re-copying ~40GB of
preprocessed data per fresh VM instead of reading an already-mounted Drive.
Decision: none yet — logged as a known, reproduced-twice blocker rather than guessed
around a third time. Per the user's explicit instruction, killed the stray `colab exec`
process left over from the failed attempts and stopped the `v18` Colab session (idle VMs
burn compute units) rather than leaving anything running while this is unresolved. (b)/(c)/(d)
are recorded as live options in `docs/OPEN-QUESTIONS.md` — needs a decision before the next
launch attempt, not a repeat of the same automated attempt.
Consequences: no training run has happened yet under any version (v16 has no recorded
score, v17 never trained, v18 never got past Drive mount). The `colab-runner` agent and
`launch-run`/`check-run` skills from D-006 are otherwise validated as far as they got
(provisioning, upload, install, GPU confirmation all worked cleanly) — only the Drive-mount
step needs a different approach next time.
Evidence: `.claude/agent-memory/colab-runner/colab_drivemount_oauth.md` (full diagnosis,
both attempts); `colab log -s v18` (timestamps); `colab sessions`/`ps aux` (confirmed clean
teardown — no stray processes, no active session — after this session's cleanup).

## D-008: Preprocessing pipeline is a deliberate custom augmentation of the official release, not a reproduction of it (2026-10-05)
Status: accepted
Context: user updated `docs/literature/collection-brats-peds-facts.md` with the official
TCIA BraTS-PEDs page (updated 2025/12/19, 457 patients) and asked for the preprocessing
pipeline to be reconciled against it, plus two real preprocessed samples
(`BraTS-PED-00008-000.pt`, `BraTS-PED-00009-000.pt`) downloaded directly to local disk
(sidestepping the Drive MCP's 10MB cap — these came from the user's own download, not
through that connector). Loaded both with `torch.load` and inspected directly.
Findings:
- `image`: `float16`, `[5, D, H, W]` (D/H/W vary per patient — brain-bounding-box crop,
  not a fixed grid). Channels 0-3 are `t1c, t1n, t2f, t2w` in that order (matches
  `modalities` list, `PreprocessingScans.py:27`), range 0-255, integer-quantized —
  this is 8-bit CLAHE output, not raw or Nyul-continuous intensities. Channel 4 is the
  gradient magnitude of the enhanced t1c channel (`get_gradient_magnitude`, range
  ~0-93, not quantized) — an engineered feature, not a 5th MRI modality. Channel order
  matches `Bratsv18.py`'s own viz code (lines 1624-1625) — internally consistent.
- `label`: `int64`, values confined to `{0,1,2,3,4}` across both samples — nothing
  outside the official BG/ET/NET/CC/ED spec, consistent with (doesn't contradict) D-003.
- The official release's documented preprocessing is "intensity normalization and
  co-registration" only, on defaced-but-not-skull-stripped images.
  `PreprocessingScans.py` does meaningfully more: resample/reorient to a dynamic median
  spacing, N4 bias correction + anisotropic diffusion, Nyul histogram standardization,
  **per-slice 2D CLAHE** (the step that collapses everything to 8-bit 0-255 and can
  introduce slice-to-slice discontinuities in an otherwise-3D volume), a derived
  gradient-magnitude channel, and a brain-bounding-box crop. The crop only tightens the
  field of view — it does not zero out or remove skull/scalp voxels, so CLAUDE.md rule 1
  (no skull-stripping) is intact.
Options: (a) treat the custom pipeline as a bug/deviation to roll back toward the
official minimal preprocessing; (b) treat it as a deliberate, documented augmentation
and keep it, since it's not the no-skull-strip rule being violated — just a different
intensity-processing choice than the bare released data.
Decision: (b). Nothing inspected contradicts a non-negotiable rule or the D-003 label
fix; CLAHE/gradient-channel is a legitimate modeling choice already baked into every
`BratsvNN.py` version trained so far, consistently. Record it explicitly rather than
leaving it as an implicit, undocumented assumption — this matters if a future
experiment ever wants to compare against the raw released intensities directly (that
would require a separate preprocessing variant, not reusing `InputScans_Final` as-is).
Consequences: this project's `.pt` files are not a faithful reproduction of the TCIA
release's own intensities — they're the release's images run through this project's own
denoise/normalize/enhance/feature-engineer chain. Any apples-to-apples comparison against
another group's BraTS-PEDs results needs this caveat. Separately surfaced (not yet
resolved): no exclusion list exists for the 4 known-bad cases TCIA documents
(`00024`/`00098`/`00281`/`00287`), and `data_root` in `PreprocessingScans.py` points at
`BraTS-PEDs2024_Training`, not confirmed identical to the 2025/12/19 457-patient release —
both logged as new items in `OPEN-QUESTIONS.md`, not decided here.
Evidence: direct `torch.load()` inspection of `BraTS-PED-00008-000.pt` and
`BraTS-PED-00009-000.pt` (this session); `PreprocessingScans.py` lines 26-27, 203-317;
`docs/literature/collection-brats-peds-facts.md` (official TCIA page, user-updated);
`Bratsv18.py` lines 1624-1625 (viz channel-order cross-check).

## D-009: Post-run evaluation pipeline and official scorer conventions (2026-12-13)
Status: accepted
Context: v18 (`v18_l4_calib_r1`) logged eight epochs whose metrics came from the committed
`Bratsv18.py` (eps-smoothed Dice, weighted CombScore, 5-volume HD95), while the metric
fixes live only in `codebase/Bratsv18.py`. Even the fixed in-training metrics differ from
the BraTS reference: no GT dilation, no 50 mm³ lesion threshold, both-empty cases excluded
instead of scored 1, HD95 ignoring misses. ET/CC/ED were never predicted in any epoch yet
the checkpoint floor gate passed. There was no repeatable way to score a checkpoint.
Options: (a) add an `--eval-only` mode inside `Bratsv18.py`; (b) a wrapper script importing
Bratsv18's metric functions; (c) a standalone scorer at `src/metrics/evaluate.py` that
follows the BraTS reference, plus a prediction writer and a log/scorecard diagnoser.
Decision: (c), chosen by the user. `src/metrics/evaluate.py` is the only source of
reported numbers (rule 4, D-001). Conventions: BraTS-2023-Metrics `metrics.py` PED entry
(dilation 3, 26-connectivity, GT lesions ≤ 50 mm³ dropped, FP lesions in the denominator,
both-empty = 1, HD95 penalty 374), NSD at 1.0 mm per lesion. Bratsv18's in-training
metrics are fast proxies only. Evaluation runs on local CPU by default through the
`~/gdrive` rclone mount (no Colab Drive-mount click, D-007); `--device cuda` stays available.
No TTA in evaluation. The gating A/B (`--no-gate`) is part of every evaluation because
gating is inference-only and its cost is measurable without retraining.
Consequences: `/evaluate-run <run_dir>` (skill) runs infer → evaluate → diagnose → critic.
The rule catalogue in `docs/EVAL-PLAYBOOK.md` maps each scorecard/log symptom to a bucket,
code symbols and a next experiment. Bratsv18 still computes its own proxy metrics; making
it import from `src/metrics` is a v19 decision, not done here.
Evidence: `docs/superpowers/plans/2026-12-13-post-run-eval-pipeline.md`;
`tests/test_evaluate.py`, `tests/test_infer.py`, `tests/test_diagnose.py`.
