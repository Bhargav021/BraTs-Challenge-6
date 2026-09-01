%%writefile brats_v18.py
"""
BraTS-PED 2025  —  v18  (MEMORY/THROUGHPUT FIX PASS — same architecture as v17)

WHAT'S NEW IN v18 (vs v17) — one fix, no new mechanism, no architecture/loss/sampling
redesign. v17 was launched on Colab (L4, Untitled1.ipynb, 2026-08-31) and never trained
a single batch: all 126/126 batches of epoch 1 raised torch.cuda.OutOfMemoryError and
were skipped by the existing per-batch try/except (see train_epoch). The run then burned
~49 minutes retrying an identically-failing allocation before falling through to the
epoch-1 HD95 sanity eval, where the log cuts off (most likely a Colab session disconnect,
plausibly compounded by GPU/allocator state left ragged by 126 back-to-back OOM/empty_cache
cycles — see docs/DECISIONS.md D-005 for the full trace).

  [V18-1] BATCH_SIZE/ACCUM_STEPS REVERTED TO THE VALUES THE CODE ITSELF FLAGGED
          BATCH_SIZE and ACCUM_STEPS were both set to 7, with trailing comments
          "#2" and "#3" — i.e. the code carried its own record of a prior, presumably
          validated, config that someone bumped 3.5x/2.3x without re-testing on-GPU.
          At PATCH_SIZE=128^3, IN_CHANNELS=5, INIT_FILTERS=24 (also bumped from 20),
          batch=7 does not fit an L4's 24GB even under AMP — confirmed empirically,
          not just estimated. Fixed: BATCH_SIZE=2, ACCUM_STEPS=3 (effective batch 6,
          vs the never-actually-realized effective batch 49). This is the only change
          in this pass: no dice-score number from v16 or v17 can be trusted or compared
          against, because neither has completed a single real training step yet. Making
          v18 actually train is the precondition for every other planned optimization
          (gradient checkpointing, patch-size tuning, A100 vs L4) — those are documented
          as next levers in docs/OPEN-QUESTIONS.md rather than spent speculatively here.

═══════════════════════════════════════════════════════════════════════════════════
PRIOR CONTEXT — v17 docstring (kept for history):
═══════════════════════════════════════════════════════════════════════════════════

WHAT'S NEW IN v17 (vs v16) — bug fixes only, no new mechanism, no architecture/loss/
sampling redesign. This isolates whether v16's minority-class collapse was partly a
plumbing problem before any new experimental idea is layered on top. See
docs/DECISIONS.md for the full writeup of each fix and its evidence.

  [V17-1] LABEL-INDEX MAPPING CORRECTED TO OFFICIAL BraTS-PEDs 2025 CONVENTION
          v16 used ET_LABEL=3, TC_LABELS=(1,3,4), _CLASS_NAMES=['BG','NETC','ED','ET','CC'],
          justified by an inline comment as "verified for THIS dataset" from a 40-case
          sample. This directly contradicts the OFFICIAL label spec confirmed 2026-08-27
          from the BraTS-Lighthouse 2025 Synapse wiki (Task 6, "Label Description"):
              label 1 = ET (enhancing tumor)
              label 2 = NET (non-enhancing tumor)
              label 3 = CC (cystic component)
              label 4 = ED (peritumoral edema)
              TC = 1+2+3, WT = 1+2+3+4
          Fixed: ET_LABEL=1, added NET_LABEL=2/CC_LABEL=3/ED_LABEL=4, TC_LABELS=(1,2,3).
          CONSEQUENCE OF THE OLD BUG: every "ET Dice" ever logged by v14/v15/v16 was
          actually scoring CC (raw label 3); TC was computed as 1+3+4 (ET+CC+ED) instead
          of 1+2+3 (ET+NET+CC) — it silently included ED and excluded NET. WT is order-
          invariant (any nonzero label) so WT numbers were NOT affected. The previously
          reported "ET Dice = 0.00" finding on an old checkpoint was therefore a CC=0.00
          finding; true ET's real performance under its correct name has never been
          directly reported before v17.
          The per-raw-index CE class weights (CLS_CE_WEIGHTS) and combined_score weights
          are UNCHANGED in value — they already operated on raw label indices, not on the
          (wrong) semantic names, so they don't need reweighting for this fix alone. Only
          the *reporting/decoding/sampling* logic that referenced ET_LABEL/TC_LABELS by
          name was wrong; see V17-2/V17-3 for the two knock-on fixes this required.

  [V17-2] SAMPLER RARE-CLASS TARGETING FIXED
          v16's patch sampler biased 70% of foreground patches toward whichever of
          {raw 1, ET_LABEL(=3), raw 4} was present — i.e. raw indices {1, 3, 4}, skipping
          raw label 2 entirely. Per the label fix above, raw label 2 = NET, and per the
          user's own 50-scan voxel-frequency sample, NET (274K voxels) is a genuine
          minority class — rarer than the raw-4 slot (which is ED, ~1.93M voxels, by far
          the most common foreground label and was being wastefully treated as "rare").
          Fixed: rare_targets now checks raw indices {1, 2, 3} (ET, NET, CC — the three
          true tumor-core sub-classes), and no longer includes ED. This directly targets
          the user's original complaint that minority classes aren't being sampled enough.

  [V17-3] combined_score DECOUPLED FROM THE ET_LABEL ALIAS
          combined_score previously read cd['ET'] (via ET_LABEL, which pointed at raw
          label 3) as one of its four per-class terms. Simply fixing ET_LABEL to 1 without
          touching combined_score would have made cd['ET'] silently duplicate cd['c1'] —
          collapsing two of the four weighted terms into one and dropping raw label 3
          (true CC) out of the score entirely. Fixed: combined_score now reads the raw-
          indexed keys directly (c1, c2, c3, c4) so the four weights {0.20, 0.15, 0.10,
          0.15} still land on four distinct classes, unchanged in total effect from v16's
          actual (if mislabeled) behavior. A genuinely-correct 'ET' key (raw label 1, via
          the fixed ET_LABEL) is still computed and logged for human-readable reporting —
          it just isn't double-counted in the score anymore.

  [V17-4] PER-CLASS FLOOR ADDED TO "BEST CHECKPOINT" GATE
          v16's floor_ok() only required WT_recall >= 0.6 before accepting a new "best"
          checkpoint (MIN_C1_DICE_TO_SAVE was explicitly left at 0.0 with the comment
          "don't gate on c1 floor yet" — an author-flagged, deliberately incomplete gate).
          Structurally, this meant a checkpoint could improve combined_score purely via
          WT/TC/CC gains and get saved as "best" while ET/NET Dice sat at 0.0 the whole
          time — a plausible mechanistic explanation for the previously observed
          ET(=CC)=0.00 checkpoint. Fixed: floor_ok() now also requires raw c1/c2/c3 Dice
          each > 0 whenever that class is present in the validation batch (a minimal
          "must not be dead" floor, not a demanding target — deliberately lenient so it
          doesn't block legitimate early-training checkpoints, just excludes checkpoints
          where a class never fires at all).

  [V17-5] DATALOADER PERSISTENT_WORKERS FIX (stall/cold-cache-every-epoch bug)
          v16 built its LRU scan cache once (correctly, outside the epoch loop) but never
          set persistent_workers=True on either DataLoader, and forces multiprocessing
          start_method='spawn'. Net effect: every `for batch in loader` in train_epoch/
          validate tears down and respawns the DataLoader worker process, and the LRU
          cache lives in that worker's private memory — so it's silently rebuilt from an
          empty cache every single epoch, forcing a fresh cold Drive-FUSE read of whatever
          patches are needed. This is the same "hangs waiting for the next data slice"
          symptom as the older 3DdensTransModel.py script, just via a different code path.
          Fixed: persistent_workers=True (when NUM_WORKERS>0) so the worker process — and
          its cache — survives across epochs. Dataset is ~40GB (261 patients, confirmed via
          Drive metadata) and CACHE_SIZE_GB=100, so once the cache warms up over epoch 1 the
          entire dataset should fit in the RAM-backed LRU cache with no further Drive reads.
          Also fixed a matching pin_memory=False / non_blocking=True mismatch (pin_memory
          is now True, matching the non_blocking transfers already in train/validate).

  [V17-6] COSMETIC: local "best" checkpoint save path was hardcoded to
          /content/best_brats_v13.pt (a stale filename from three versions back) even
          though MODEL_SAVE_PATH is correctly versioned. Now derived from MODEL_SAVE_PATH.

Everything else — architecture (dual-head cascaded UNet3D), loss formula, sampling
fraction/ratios, learning rate schedule, patch/batch size, deep supervision — is
UNCHANGED from v16. This run is meant to isolate the effect of the six fixes above
against the v16 baseline before any new experimental mechanism (e.g. wiring up the
already-built but currently-dead ClassAwareHardNegativeMiner.sample()) is tried in v18.

═══════════════════════════════════════════════════════════════════════════════════
LEGACY CONTEXT — v16 docstring (kept for history; label/TC claims below are SUPERSEDED
by V17-1 above, do not trust the "ET_LABEL=3 / verified for BraTS-PEDs 2024" claims):
═══════════════════════════════════════════════════════════════════════════════════

WHAT'S NEW IN v16 (vs v15):
  v15 successfully trained WT to ~0.73 Dice by epoch 6, but EMBED audit at ep6
  showed cosine(WT, c1, ET) = +1.000 — the SAME embedding collapse that killed
  v13, just via a different mechanism:

    • All six v15 region heads (WT, TC, ET, c1, c2, c4) share decoder features
      at d1 (only f=24 channels — limited expression bandwidth).
    • The dominant gradient signal is WT (easiest task, biggest class).
    • Decoder collapses into a single discriminative axis: WT vs BG.
    • Every sub-class head reads from these collapsed features → predicts ~same
      thing → pos_weight differences just bias the hierarchy in ET's favour.
    • Result: c1 Dice = 0, c4 Dice = 0 even at ep6 with WT at 0.72.

  Mulvany et al (arxiv 2410.14020 — BraTS-PED 2024 cascade) confirms this is
  a real failure mode in pediatric BraTS, and proposes the cascaded fix.

v16 ARCHITECTURE — Dual-Head with split refinement:
  Single shared encoder + decoder up to d1 (full resolution). Then SPLIT:
    • WT head: 1×1 Conv3D → 1 channel sigmoid (binary "any tumor?")
    • CLS head: 3×3 Conv3D → f-channel specialist features → 1×1 Conv → 5-class softmax
  The CLS head has its OWN refinement block, so its features can differentiate
  sub-classes without competing for bandwidth with the WT signal.

  Loss = WT_W * (Dice + BCE for WT)  +  CLS_W * (Dice + class-weighted CE for sub-classes)
  Softmax over {BG, c1, c2, c3, c4} FORCES the sub-classes to compete for each
  voxel — they cannot all collapse to "tumor present" (they'd lose CE then).

  Class weights for CE are inverse-frequency from user's verified label distribution:
    BG=0.1 (de-weighted), c1=2.0, c2=1.0, c3=5.0, c4=2.0

  Postprocess: argmax over softmax head, optionally gated by WT mask. Lesion-wise
  component size filter (≥50 voxels per BraTS 2024 rules) still applied.

WHAT WAS IN v15 (kept):
  • ET_LABEL=3, TC_LABELS=(1,3,4) — [SUPERSEDED IN v17, see V17-1 above: this was wrong,
    corrected to ET_LABEL=1, TC_LABELS=(1,2,3) per the official BraTS-PEDs 2025 spec]
  • LR=1e-3, MINI_WARMUP=2 epochs
  • FG-oversampling sampler (67% guaranteed FG)
  • Deep supervision with Isensee weights

LEGACY CONTEXT (v13/v14 history kept for reference):

ROOT-CAUSE ANALYSIS OF v11 LOGS:
  - Epochs 1-8: WT learns (0.05→0.79), c1/NETC barely moves (0→0.02), c3/ET = 0.000
  - Epoch 8: c1 jumps to 0.369 (breakthrough), immediately followed by GradNorm=inf at ep9
  - c3/ET appears at 0.208 at ep9 but this is after weight corruption from inf-gradient step
  - Embedding collapse confirmed at ep6: all cosine sims ≥ 0.998 (fixed by v12 temperature change)
  - Consistency loss = 0.0000 throughout: model predicts BG for ET → MSE(BG,BG)=0, no signal
  - Two-stage schedule suppresses rare class sampling for 18/25 (72%) of mini-mode epochs

v13 FIXES (on top of all v12 fixes):

  [V13-1] GRAD_CLIP 0.5 → 2.0
          v11 logs showed NORMAL GradNorm range was 1.1–2.8. Setting GRAD_CLIP=0.5 (v12)
          clipped every single gradient step — the model was learning DESPITE the clip, not
          because of it. This suppressed the larger gradients needed for rare-class learning.
          Raised to 2.0 to allow normal gradient range. The INF-guard (V12-2) already handles
          true explosions.

  [V13-2] ADAPTIVE GRAD NORM TRACKING
          Track EMA of gradient norms. Skip step if gn > GRAD_NORM_SPIKE_MULT × ema_norm
          (adaptive spike detection). This is more principled than a fixed hard ceiling:
          it allows the model's natural gradient scale to grow as learning accelerates,
          while catching sudden spikes relative to recent history.

  [V13-3] STAGE 1 RARE-CLASS SAMPLING SUPPRESSION REMOVED
          STAGE1_C3_SAMPLE_MUL 0.72 → 1.0 (no suppression)
          STAGE1_C4_SAMPLE_MUL 0.72 → 1.0 (no suppression)
          Suppressing rare class sampling in stage 1 was the primary driver of c3/ET=0.000
          for 8 epochs. The two-stage schedule should protect WT learning ONLY via the
          cascade timing, not by starving rare classes of training signal.

  [V13-4] MINI-MODE PROPORTIONAL STAGE1 AND WARMUP
          MINI_STAGE1_EPOCHS=8 (was effectively 18 of 25 = 72% of run in stage 1).
          MINI_WARMUP_EPOCHS=6 (was 15 of 25 = 60% of run in warmup, LR climbing the
          whole time when c1 breakthrough caused the gradient explosion at ep9).

  [V13-5] FOCAL LOSS FOR RARE CLASSES (c1/NETC, c3/ET, c4/RC)
          Binary CE achieves low loss by predicting all-background for rare classes since
          background voxels numerically dominate BCE. Focal loss (gamma=2.0) down-weights
          easy-to-classify background voxels, forcing the model to attend to rare ET/NETC/RC
          voxels. This is the standard fix for this class-imbalance failure mode.
          Added as FOCAL_LOSS_WEIGHT=0.4 component in SigmoidSegLoss for rare classes only.

  [V13-6] BCE POSITIVE-CLASS WEIGHTING (pos_weight)
          Added pos_weight per class: [15.0, 2.0, 30.0, 10.0] for [c1, c2, c3, c4].
          pos_weight penalises false negatives (missed rare-class voxels) by the given factor
          relative to false positives. c3/ET gets 30× to overcome its near-zero prevalence.
          This is separate from the per-class BCE weight (bce_w) which already existed.

  [V13-7] ET BRANCH LOSS TARGET = 1.0 (remove C3_LABEL_SMOOTH)
          et_branch_loss was using target=0.8 (C3_LABEL_SMOOTH) instead of 1.0.
          This reduced the gradient magnitude of the dedicated ET-learning branch.
          The branch's purpose is to push the network toward ET predictions — using a
          soft target of 0.8 dilutes this and explains why et_b loss plateaued at ~0.50.

  [V13-8] TVERSKY TUNED FOR ET (strong FN penalty)
          c3/ET: alpha=0.25 (less FP penalty), beta=0.75 (more FN penalty).
          This strongly rewards ET recall, countering the natural BCE bias toward background.
          c1/NETC: alpha=0.45, beta=0.55 (mild FN bias).

  [V13-9] ET CURRICULUM STARTS EPOCH 1 (was epoch 5)
          With stage-1 suppression removed, the curriculum boost can start immediately.
          Waiting until epoch 5 with already-suppressed sampling was counterproductive.

  [V13-10] REDUCED COMPETING AUXILIARY LOSS WEIGHTS
           With 8+ auxiliary losses all competing for gradients, the rare-class learning
           signal from the main SigmoidSegLoss was diluted. Reduction:
           META_LOSS_WEIGHT:      0.08 → 0.04
           TOPO_LOSS_WEIGHT:      0.02 → 0.005
           ENTROPY_FOCUS_WEIGHT:  0.05 → 0.02
           STRUCT_ET_LAP_WEIGHT:  0.025→ 0.010
           LESION_FRAG_WEIGHT:    0.030→ 0.010

  [V13-11] STAGE2_C3_SAMPLE_MUL 1.15 → 1.3
           When stage 2 arrives (after STAGE1_EPOCHS), give ET a bigger sampling boost
           since it needs to recover the lost ground.
"""

# ─── stdlib / third-party ────────────────────────────────────────────────────
import argparse, gc, json as _json, math, os, glob, random, warnings
import shutil as _shutil, tempfile as _tempfile
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from scipy import ndimage
from scipy.ndimage import distance_transform_edt, binary_erosion
from scipy.spatial import cKDTree
from sklearn.model_selection import train_test_split
from tqdm import tqdm

try:
    import psutil; _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import ListedColormap
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

warnings.filterwarnings("ignore")

import multiprocessing
try:
    multiprocessing.set_start_method('spawn', force=True)
except RuntimeError:
    pass

os.environ['OMP_NUM_THREADS']  = '1'
os.environ['MKL_NUM_THREADS']  = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.set_num_threads(1)

# ══════════════════════════════════════════════════════════════════════════════
#  PATHS & DEVICE
# ══════════════════════════════════════════════════════════════════════════════
# v18: paths versioned to v18 (not v17) so this run's checkpoints/prob-maps/viz land in
# their own Drive folders and never overwrite v16/v17's artifacts. Starting fresh (not
# resuming from a v17 checkpoint) is deliberate: v17 never completed a single real
# gradient update (all 126/126 epoch-1 batches OOM'd — see V18-1), so any v17 checkpoint
# on Drive holds untrained/random weights and must not be resumed from.
DATA_DIR          = "/content/drive/MyDrive/InputScans_Final"
PROB_MAP_SAVE_DIR = "/content/drive/MyDrive/prob_maps_v18"
VIZ_SAVE_DIR      = "/content/drive/MyDrive/viz_v18"
LOCAL_CKPT_PATH   = "/content/resume_checkpoint_v18.pt"
DRIVE_CKPT_PATH   = "/content/drive/MyDrive/resume_checkpoint_v18.pt"
MODEL_SAVE_PATH   = "/content/drive/MyDrive/best_brats_v18.pt"
RESUME_FROM_CHECKPOINT = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _find_resume_checkpoint():
    for p in [LOCAL_CKPT_PATH, DRIVE_CKPT_PATH]:
        if os.path.exists(p) and os.path.getsize(p) > 1024:
            if p == DRIVE_CKPT_PATH:
                print("  [AUTO-RESUME] Drive → local copy…")
                _shutil.copy2(p, LOCAL_CKPT_PATH)
            else:
                print(f"  [AUTO-RESUME] Local {os.path.getsize(p)/1e6:.1f} MB")
            return LOCAL_CKPT_PATH
    return None

_resume_path = _find_resume_checkpoint()
RESUME_FROM_CHECKPOINT = _resume_path is not None
RESUME_CHECKPOINT_PATH = _resume_path or LOCAL_CKPT_PATH

# ══════════════════════════════════════════════════════════════════════════════
#  MINI / FULL MODE
# ══════════════════════════════════════════════════════════════════════════════
MINI_MODE          = False      # ← set False for full training
MINI_N_SCANS       = 150
MINI_N_VAL         = 20
MINI_EPOCHS        = 25
MINI_PATCHES_TRAIN = 4
MINI_PATCHES_VAL   = 2
MINI_INIT_FILTERS  = 20
MINI_CACHE_GB      = 20.0
MINI_WARMUP_EPOCHS = 2     # v15 — was 6, region heads converge faster
MINI_STAGE1_EPOCHS = 8     # [V13-4] 8/25 = 32% in stage 1 (was 18/25 = 72%)

# ══════════════════════════════════════════════════════════════════════════════
#  v14 — REGION-BASED TRAINING (BraTS 2020 Isensee recipe, adapted for PED)
# ══════════════════════════════════════════════════════════════════════════════
USE_REGION_HEADS    = True       # 6 independent sigmoid heads, no softmax coupling
REGION_NAMES        = ['WT', 'TC', 'ET', 'c1', 'c2', 'c4']  # output channel order
NUM_REGIONS         = len(REGION_NAMES)

# ── v16 DUAL-HEAD CASCADED CONFIG ─────────────────────────────────────────────
# v16 architecture replaces the 6-channel region heads with a TWO-HEAD design:
#   • WT head     : 1-channel sigmoid (binary "any tumor?")  — easy task
#   • CLS head    : 5-channel softmax over {BG, c1, c2, c3, c4} — hard task
# Each head has its OWN refinement block at d1 so they don't compete for
# the same decoder bandwidth (which is what collapsed v15's features).
USE_DUAL_HEAD       = True
CLS_HEAD_HIDDEN     = 24         # intermediate feature channels in CLS head
                                 # (separate from main decoder so sub-class
                                 #  features have dedicated expression capacity)

# Per-class CE weights — inverse frequency from user's verified label distribution
# (40-case sample: c1=15.59% FG, c2=55.05%, c3=5.64%, c4=23.72%)
# BG is de-weighted because it dominates the loss otherwise.
CLS_CE_WEIGHTS      = [0.1, 2.0, 1.0, 5.0, 2.0]   # [BG, c1, c2, c3, c4]
# Loss balance — WT head should not dominate (it's the easy task)
WT_LOSS_WEIGHT      = 0.5
CLS_LOSS_WEIGHT     = 1.0

# Per-region BCE weight (legacy v15 — used only if USE_DUAL_HEAD=False)
REGION_BCE_W        = [1.0, 1.0, 1.5, 1.5, 1.0, 1.5]   # WT, TC, ET, c1, c2, c4
# Per-region positive-class weight (FN penalty).
# v15 fix: WT pos_weight bumped to match ~5% positive class — otherwise BCE
# gradient averages to PUSHING WT logits DOWN at init (because 95% of voxels
# are BG). Same for TC (~3% positive in PED data).
# Rule of thumb: pos_weight ≈ neg/pos ratio for each region.
REGION_POS_W        = [10.0, 12.0, 8.0, 6.0, 2.0, 5.0]   # WT, TC, ET, c1, c2, c4
# Dice/BCE mix per region
DICE_W              = 1.0
BCE_W               = 1.0

# ── core schedule ─────────────────────────────────────────────────────────────
EPOCHS                  = 120
# v18 FIX (V18-1): reverted to the values the trailing "#2 #3" comments had marked
# as the prior config. Evidence: the actual v17 Colab run (Untitled1.ipynb, L4,
# 2026-08-31) OOM'd on ALL 126/126 batches of epoch 1 at BATCH_SIZE=7/ACCUM_STEPS=7 —
# zero gradient updates ever happened; every "skip" print in the log confirms it.
# At PATCH_SIZE=128^3, IN_CHANNELS=5, INIT_FILTERS=24 (bumped from 20), a raw batch
# of 7 full-resolution volumes plus their ResBlock activations does not fit in an
# L4's 24GB even under AMP. BATCH_SIZE=2/ACCUM_STEPS=3 is the config the "#2 #3"
# comments point to as previously validated; effective batch (6) is close enough to
# the untested 49 that convergence dynamics shouldn't need re-tuning from scratch.
# This is the single highest-priority fix in v18: no amount of speed optimization
# matters if literally 0 batches ever train.
BATCH_SIZE              = 2
ACCUM_STEPS             = 3
# v15 fix: LR was 3e-4 → too low for region-based training under the
# warmup schedule. Region heads tolerate (and need) higher LR.
# nnU-Net BraTS uses 1e-2 with SGD; AdamW + 1e-3 is the equivalent.
INITIAL_LR              = 1e-3
WARMUP_EPOCHS           = 3      # was 8 — 8 wastes a third of mini budget
WEIGHT_DECAY            = 3e-5
EARLY_STOPPING_PATIENCE = 30
IN_CHANNELS             = 5
NUM_CLASSES             = 5      # kept for label range (0..4); output is NUM_REGIONS
PATCH_SIZE              = (128, 128, 128)   # cubic — easier shape for L4, less padding waste
PATCHES_PER_SCAN_TRAIN  = 4
PATCHES_PER_SCAN_VAL    = 2
CACHE_SIZE_GB           = 100.0
INIT_FILTERS            = 24      # ↑ from 20 (offset by removed aux modules)
NUM_WORKERS             = 1
GRAD_CLIP               = 1.0     # tighter — single coherent loss now

# ── sampling: foreground-oversampling, nnU-Net style ──────────────────────────
# 33% pure random, 67% guaranteed FG. Within FG, oversample rare regions
# by checking which of {c1, ET, c4} the patch contains.
FG_OVERSAMPLE_FRACTION  = 0.67
RARE_OVERSAMPLE_BOOST   = 2.0    # rare-region patches counted 2x for sampling

# ── postprocessing (per BraTS 2024 lesion-wise rules) ─────────────────────────
# v15: thresholds slightly lowered. With BCE pos_weight correctly tuned + WT
# bias init, predictions concentrate in tumor regions reasonably fast; the
# lower thresholds catch borderline voxels in early training without flooding
# BG (which is held in check by the WT gate at 0.5).
REGION_THRESHOLDS  = dict(WT=0.5, TC=0.45, ET=0.4, c1=0.4, c2=0.5, c4=0.4)
# Min component size (BraTS lesion-wise eval already drops <50 voxels)
MIN_COMPONENT_VOXELS = 50
# WT-conditional: c1/ET/c4 predictions outside WT mask are removed
WT_CONDITIONAL_GATING = True

# ── deep supervision (Isensee weights) ────────────────────────────────────────
DS_WEIGHTS = [0.5333, 0.2667, 0.1333, 0.0667]   # main, /2, /4, /8 — sum=1
DS_ANNEALING_EPOCH = 999   # don't anneal — DS is a pure structural prior here

# ── what we KEEP from v13 (mostly OFF — region-based makes them unnecessary) ──
USE_SIGMOID_HEADS    = True   # back-compat flag — region heads ARE sigmoid
USE_TWO_STAGE_SCHED  = False  # region-based makes staging unnecessary
USE_ET_CURRICULUM    = False  # FG-oversample already gives ET its share
USE_CONSISTENCY      = False  # source of gradient noise; rejoin later if needed
USE_ET_BRANCH        = False  # redundant — we have an ET head now
USE_CASCADE_REFINE   = False
USE_TTA              = True
TTA_START            = 50
STAGE1_EPOCHS        = 8      # ignored (USE_TWO_STAGE_SCHED=False) — back-compat

# ── auxiliary loss weights — ALL OFF (caused embedding collapse) ──────────────
META_LOSS_WEIGHT, SUPCON_LOSS_WEIGHT, TOPO_LOSS_WEIGHT       = 0., 0., 0.
ENTROPY_FOCUS_WEIGHT, STRUCT_ET_LAP_WEIGHT, LESION_FRAG_WEIGHT = 0., 0., 0.
SPEC_REG_WEIGHT, ET_BRANCH_WEIGHT, CONSISTENCY_WEIGHT         = 0., 0., 0.
C3_CONSISTENCY_WEIGHT = 0.
AUX_WARMUP_EPOCHS     = 0
AUX_LR_SCALE          = 1.0

# ── kept-but-mostly-unused legacy constants (don't delete — back-compat) ──────
PROB_THRESHOLDS = dict(c1=0.45, c2=0.5, c3=0.45, c4=0.45)
MIN_CLASS_VOXELS_C4 = 200; MIN_CLASS_VOXELS_C3 = 150
MIN_TUMOR_FRACTION = 0.05; MAX_SAMPLING_ATTEMPTS = 20
SAMPLING_ADAPTATION_EPOCH = 999
LR_PLATEAU_THRESHOLD = 8; LR_PLATEAU_MIN_DELTA = 0.005; LR_REDUCTION_FACTOR = 0.7
ECE_N_BINS = 10
MIN_WT_RECALL_TO_SAVE = 0.6
# v17: now actually enforced by floor_ok() for c1/c2/c3 (ET/NET/CC) whenever present in
# the validation batch — see V17-4 in the module docstring. Kept at 0.0 ("just don't be
# exactly zero") rather than a demanding target, so this doesn't block legitimate early
# checkpoints; raise it later once a working baseline exists and floor_ok is trusted.
MIN_C1_DICE_TO_SAVE = 0.0
HD95_EVAL_INTERVAL = 5; HD95_EVAL_N_CASES = 5; HD95_SLIDING_OVERLAP = 0.5
ENTROPY_THRESHOLD = 0.5
PROB_MAP_INTERVAL = 5; PROB_MAP_NUM_CASES = 3
EMBED_ANALYSIS_EVERY = 6; EMBED_MAX_VOXELS = 4096; TSNE_PERPLEXITY = 30
PROTO_DIM = 128; PROTO_K_BANK = 5; PROTO_EMA_MOMENTUM = 0.90
SUPCON_TEMPERATURE = 0.15; SUPCON_MAX_VOXELS = 64
META_N_EPISODES = 4; META_K_SHOT = 10; META_MAX_VOXELS = 128; PROTO_EPISODE_FREQ = 6
TVERSKY_GAMMA = 1.0; C4_LABEL_SMOOTH = 0.85
PER_CLASS_TVERSKY_ALPHA = {1:0.5, 2:0.5, 3:0.5, 4:0.5}
PER_CLASS_TVERSKY_BETA  = {1:0.5, 2:0.5, 3:0.5, 4:0.5}
GRAD_NORM_EMA_ALPHA = 0.97; GRAD_NORM_SPIKE_MULT = 6.0
FOCAL_GAMMA = 2.0; FOCAL_LOSS_WEIGHT = 0.0
BCE_POS_WEIGHT = REGION_POS_W[2:]   # back-compat only
ADAPTIVE_VOXEL_FRACTION = 0.15; MIN_ADAPTIVE_FLOOR_C4 = 50; MIN_ADAPTIVE_FLOOR_C3 = 50
ET_CURRICULUM_START = 1; ET_CURRICULUM_BOOST = 1.0
STAGE1_C3_SAMPLE_MUL = 1.0; STAGE1_C4_SAMPLE_MUL = 1.0; STAGE2_C3_SAMPLE_MUL = 1.0
CONSISTENCY_NOISE_STD = 0.05; CONSISTENCY_ON_SYNC_ONLY = True; CONSISTENCY_LEGACY_EVERY = 4

# ── mini-mode overrides (used by main() if MINI_MODE=True) ────────────────────
# (the MINI_* constants above this block still control mini mode)
MINI_WARMUP_EPOCHS = 2     # v15 — was 6, region heads converge faster
MINI_STAGE1_EPOCHS = 8

# ── experiment harness (unchanged) ────────────────────────────────────────────
EXPERIMENT_MODE    = False
EXP_PHASE1_EPOCHS  = 3
EXP_PHASE2_EPOCHS  = 3
EXP_PHASE3_EPOCHS  = 6

# ── back-compat: legacy sampling-strategy dicts referenced by old code paths ──
SAMPLING_STRATEGY = dict(background_prob=0.15, c4_prob=0.12, c3_prob=0.12,
                         c1_prob=0.12, tc_prob=0.24, wt_prob=0.50, hard_neg_prob=0.10)
ADAPTED_SAMPLING  = dict(background_prob=0.10, c4_prob=0.10, c3_prob=0.10,
                         c1_prob=0.10, tc_prob=0.22, wt_prob=0.45, hard_neg_prob=0.10)

# ── colours / names for visualisation ─────────────────────────────────────────
# v17: label identity corrected to the OFFICIAL BraTS-PEDs 2025 convention (confirmed
# 2026-08-27 from the BraTS-Lighthouse 2025 Synapse wiki, Task 6 "Label Description"):
#   label 1 = ET (enhancing tumor)      label 3 = CC (cystic component)
#   label 2 = NET (non-enhancing tumor) label 4 = ED (peritumoral edema)
# v16 had this reversed/permuted (ET_LABEL=3, TC_LABELS=(1,3,4)) based on an internal
# "verified for THIS dataset" heuristic that was never checked against the official spec.
_CLASS_COLORS = np.array([
    [0,   0,   0,   0  ],   # 0 BG
    [255, 220,  50, 220],   # 1 ET  (enhancing tumor)
    [255, 100, 100, 200],   # 2 NET (non-enhancing tumor)
    [ 50, 150, 255, 200],   # 3 CC  (cystic component)
    [100, 255, 100, 200],   # 4 ED  (peritumoral edema, the biggest shell)
], dtype=np.float32) / 255.0
_CLASS_NAMES = ['BG', 'ET', 'NET', 'CC', 'ED']    # v17: official BraTS-PEDs 2025 mapping

def get_training_stage(epoch, total_epochs):
    if not USE_TWO_STAGE_SCHED: return 2
    if total_epochs and total_epochs < STAGE1_EPOCHS:
        return 1 if epoch <= max(1, total_epochs // 2) else 2
    return 1 if epoch <= STAGE1_EPOCHS else 2

# ══════════════════════════════════════════════════════════════════════════════
#  NORMALISATION
# ══════════════════════════════════════════════════════════════════════════════
def nnunet_normalization(image):
    for c in range(image.shape[0]):
        ch = image[c]; mask = ch > 0
        if mask.sum() > 10:
            vals = ch[mask]
            p005 = torch.quantile(vals, 0.005); p995 = torch.quantile(vals, 0.995)
            ch   = torch.clamp(ch, p005, p995)
            vals = ch[mask]; mean, std = vals.mean(), vals.std()
            if std > 1e-8: ch[mask] = (ch[mask] - mean) / std
        image[c] = ch
    return image

# ══════════════════════════════════════════════════════════════════════════════
#  LABEL → REGION CONVERSION (the core of v14 region-based training)
# ══════════════════════════════════════════════════════════════════════════════
# Input:  raw label tensor with values in {0,1,2,3,4}
# Output: (B, NUM_REGIONS, D, H, W) binary tensor — overlapping regions
#
# v17: OFFICIAL BraTS-PEDs 2025 convention (confirmed 2026-08-27 from the BraTS-Lighthouse
# 2025 Synapse wiki, syn64153130/wiki/631455, Task 6 "Label Description" — authoritative,
# supersedes the v16 "40-case verify-cell" heuristic which had this permuted):
#   raw label 1 → ET  (enhancing tumor)
#   raw label 2 → NET (non-enhancing tumor)
#   raw label 3 → CC  (cystic component)
#   raw label 4 → ED  (peritumoral edema)
#   WT = any nonzero label (1+2+3+4) — order-invariant, unaffected by this fix
#   TC = ET + NET + CC = (1, 2, 3)   ← EXCLUDES ED/label-4
#   ET = label 1
#
# v16 had ET_LABEL=3 and TC_LABELS=(1,3,4) — i.e. it silently scored CC's Dice under the
# name "ET", and computed "TC" as ET+CC+ED (including edema, excluding NET). See V17-1 in
# the module docstring for the full consequence chain. If a future label audit on THIS
# specific dataset ever contradicts the official spec, edit only the four lines below.
ET_LABEL  = 1
NET_LABEL = 2
CC_LABEL  = 3
ED_LABEL  = 4
TC_LABELS = (1, 2, 3)
# ──────────────────────────────────────────────────────────────────────────────

def labels_to_regions(label):
    """label: (B, D, H, W) long. Returns (B, NUM_REGIONS, D, H, W) float."""
    B = label.shape[0]
    out = torch.zeros((B, NUM_REGIONS) + label.shape[1:],
                      dtype=torch.float32, device=label.device)
    out[:, 0] = (label > 0).float()                                # WT
    tc_mask = torch.zeros_like(label, dtype=torch.bool)
    for lv in TC_LABELS: tc_mask |= (label == lv)
    out[:, 1] = tc_mask.float()                                    # TC
    out[:, 2] = (label == ET_LABEL).float()                        # ET
    out[:, 3] = (label == 1).float()                               # c1 raw
    out[:, 4] = (label == 2).float()                               # c2 raw
    out[:, 5] = (label == 4).float()                               # c4 raw
    return out

def regions_to_labels(region_probs, thresholds=None):
    """
    Hierarchical decoding of region probabilities → single argmax label map.
    region_probs: (B, NUM_REGIONS, D, H, W) sigmoid outputs in [0,1].
    Returns (B, D, H, W) long with values in {0,1,2,3,4}.
    """
    if thresholds is None:
        thresholds = REGION_THRESHOLDS
    th_WT = thresholds['WT']; th_TC = thresholds['TC']; th_ET = thresholds['ET']
    th_c1 = thresholds['c1']; th_c2 = thresholds['c2']; th_c4 = thresholds['c4']
    wt = region_probs[:, 0] > th_WT
    tc = (region_probs[:, 1] > th_TC) & wt
    et = (region_probs[:, 2] > th_ET) & tc
    c1 = (region_probs[:, 3] > th_c1) & tc & ~et
    c4 = (region_probs[:, 5] > th_c4) & tc & ~et & ~c1
    # c2 = whatever is in WT but not in TC (edema-like shell)
    c2 = wt & ~tc
    out = torch.zeros_like(region_probs[:, 0], dtype=torch.long)
    out[c2] = 2
    out[c1] = 1
    out[c4] = 4
    out[et] = ET_LABEL
    return out

# ══════════════════════════════════════════════════════════════════════════════
#  INTENSITY AUGMENTATION
# ══════════════════════════════════════════════════════════════════════════════
class IntensityAugmentation:
    def __init__(self, p=0.3): self.p = p
    def __call__(self, img):
        if torch.rand(1) < self.p:
            g = torch.FloatTensor(1).uniform_(0.7, 1.5).item()
            img = torch.sign(img) * torch.pow(torch.abs(img), g)
        if torch.rand(1) < self.p:
            C,D,H,W = img.shape
            z = torch.linspace(-1,1,D); y = torch.linspace(-1,1,H); x = torch.linspace(-1,1,W)
            b = 1.0 + 0.3*torch.rand(1).item()*torch.ger(z,y).unsqueeze(-1).expand(D,H,W)
            img = img * b.unsqueeze(0)
        if torch.rand(1) < self.p:
            img = img + torch.randn_like(img) * 0.05
        return img

# ══════════════════════════════════════════════════════════════════════════════
#  HARD NEGATIVE MINER
# ══════════════════════════════════════════════════════════════════════════════
class ClassAwareHardNegativeMiner:
    MIN_C1 = 100
    def __init__(self, mx_neg=200, mx_pos=100):
        self.mx_neg=mx_neg; self.mx_pos=mx_pos
        self.neg_patches=[]; self.neg_scores=[]
        self.c1_patches=[]; self.c3_patches=[]; self.c4_patches=[]
    def __len__(self): return sum(len(x) for x in [self.neg_patches,self.c1_patches,self.c3_patches,self.c4_patches])
    def _push(self, pool, e):
        if len(pool)<self.mx_pos: pool.append(e)
        else: pool[random.randint(0,self.mx_pos-1)]=e
    def update(self, img, lbl, fp):
        e=(img.cpu(), lbl.cpu())
        if (lbl==4).sum().item()>=MIN_CLASS_VOXELS_C4: self._push(self.c4_patches,e); return
        if (lbl==3).sum().item()>=MIN_CLASS_VOXELS_C3: self._push(self.c3_patches,e); return
        if (lbl==1).sum().item()>=self.MIN_C1:         self._push(self.c1_patches,e); return
        if fp==0: return
        if len(self.neg_patches)<self.mx_neg: self.neg_patches.append(e); self.neg_scores.append(fp)
        else:
            mi=int(np.argmin(self.neg_scores))
            if fp>self.neg_scores[mi]: self.neg_patches[mi]=e; self.neg_scores[mi]=fp
    def sample(self, prefer=None):
        if prefer=='c4' and self.c4_patches: return random.choice(self.c4_patches)
        if prefer=='c3' and self.c3_patches: return random.choice(self.c3_patches)
        if prefer=='c1' and self.c1_patches: return random.choice(self.c1_patches)
        if self.neg_patches: return random.choice(self.neg_patches)
        return None
    def state_dict(self):
        return {k:getattr(self,k) for k in ['neg_patches','neg_scores','c1_patches','c3_patches','c4_patches']}
    def load_state_dict(self, s):
        for k in ['neg_patches','neg_scores','c1_patches','c3_patches','c4_patches']:
            setattr(self, k, s.get(k,[]))
    def reset(self):
        self.neg_patches=[]; self.neg_scores=[]; self.c1_patches=[]; self.c3_patches=[]; self.c4_patches=[]

hard_negative_miner = ClassAwareHardNegativeMiner()

# ══════════════════════════════════════════════════════════════════════════════
#  RAM-EFFICIENT DATASET
# ══════════════════════════════════════════════════════════════════════════════
def _safe_cache_limit(req_gb):
    if _HAS_PSUTIL:
        free = psutil.virtual_memory().available / 1024**3
        lim  = min(req_gb, 0.70*free)
        if lim < req_gb:
            print(f"  [CacheRAM] capped {req_gb:.1f}→{lim:.1f} GB (70% of {free:.1f} GB free)")
        return lim
    return req_gb

class ImprovedBraTSDataset(Dataset):
    def __init__(self, files, patch_size, patches_per_scan=4, is_training=True, max_cache_gb=12.0):
        self.files=files; self.psize=patch_size; self.pps=patches_per_scan
        self.is_train=is_training
        self.max_bytes=int(_safe_cache_limit(max_cache_gb)*1024**3)
        self.epoch=0; self.strat={}; self.aug=IntensityAugmentation(0.3)
        self.cache=OrderedDict(); self.cache_bytes=0
        self._c4h=[]; self._c1h=[]
        print(f"Dataset: {len(files)} scans, {len(self)} patches"); self._ps()
    def _ps(self):
        # v14: simple FG-oversampling — no per-class probability juggling
        print(f"  Sampling — FG_oversample={FG_OVERSAMPLE_FRACTION*100:.0f}%  rare_boost=on  "
              f"(rare_targets per-patch chosen from ET={ET_LABEL}/NET={NET_LABEL}/CC={CC_LABEL} when present)")
    def set_epoch(self, epoch, curriculum=False, training_stage=2):
        # v14: stateless w.r.t. epoch (no stage/curriculum) — kept for back-compat call sites
        self.epoch=epoch; self._c4h=[]; self._c1h=[]
    def get_histograms(self):
        c4h,c1h=list(self._c4h),list(self._c1h); self._c4h=[]; self._c1h=[]; return c4h,c1h
    def __len__(self): return len(self.files)*self.pps
    def _nb(self, a, b): return a.nbytes+b.nbytes
    def _load(self, path):
        if path in self.cache:
            self.cache.move_to_end(path); img16,lbl=self.cache[path]; return img16.float(),lbl
        try:
            raw=torch.load(path,map_location='cpu',weights_only=False)
            img=raw['image'].float(); lbl=raw['label'].long(); del raw; gc.collect()
            img,lbl=self._pad(img,lbl); img=nnunet_normalization(img); img16=img.half()
            nb=self._nb(img16.numpy(),lbl.numpy())
            while self.cache_bytes+nb>self.max_bytes and self.cache:
                _,(ev,el)=self.cache.popitem(last=False)
                self.cache_bytes-=self._nb(ev.numpy(),el.numpy()); del ev,el; gc.collect()
            self.cache[path]=(img16,lbl); self.cache_bytes+=nb; return img,lbl
        except Exception as e: print(f"[load err] {path}: {e}"); return None
    def _pad(self, img, lbl):
        pad=[]
        for dim,pd in zip(img.shape[1:],self.psize):
            tot=max(0,pd-dim); bef=tot//2; pad.extend([bef,tot-bef])
        if any(p>0 for p in pad):
            fmt=[pad[4],pad[5],pad[2],pad[3],pad[0],pad[1]]
            img=F.pad(img,fmt,value=0); lbl=F.pad(lbl.unsqueeze(0),fmt,value=0).squeeze(0)
        return img,lbl
    def _rc(self, sh):
        D,H,W=sh; pd,ph,pw=self.psize
        return (torch.randint(0,max(1,D-pd+1),(1,)).item() if D>pd else 0,
                torch.randint(0,max(1,H-ph+1),(1,)).item() if H>ph else 0,
                torch.randint(0,max(1,W-pw+1),(1,)).item() if W>pw else 0)
    def _ext(self, img, lbl, d0,h0,w0):
        pd,ph,pw=self.psize; return img[:,d0:d0+pd,h0:h0+ph,w0:w0+pw],lbl[d0:d0+pd,h0:h0+ph,w0:w0+pw]
    def _sample_bg(self, img, lbl):
        for _ in range(MAX_SAMPLING_ATTEMPTS):
            d0,h0,w0=self._rc(lbl.shape); pd,ph,pw=self.psize
            if (lbl[d0:d0+pd,h0:h0+ph,w0:w0+pw]==0).float().mean()>0.95:
                return self._ext(img,lbl,d0,h0,w0)
        return self._ext(img,lbl,*self._rc(lbl.shape))
    def _sample(self, img, lbl):
        """v14: simple 67% guaranteed-FG + rare-region boost (nnU-Net style)."""
        r = random.random()
        # Pure random / background patch
        if r > FG_OVERSAMPLE_FRACTION:
            return self._sample_bg(img, lbl) if random.random() < 0.5 \
                   else self._ext(img, lbl, *self._rc(lbl.shape))

        # Foreground-guaranteed patch.
        # v17: target the three true tumor-core sub-classes {ET=1, NET=2, CC=3} — the
        # official minority classes per the corrected label mapping (V17-1/V17-2). v16
        # targeted raw {1,3,4}, which under the wrong mapping meant it wastefully boosted
        # ED (raw 4, actually the MOST common foreground label, ~1.93M voxels in the
        # 50-scan sample) while never specifically targeting NET (raw 2, a genuine
        # minority class at ~274K voxels) at all. Fall back to any FG if none present.
        pd, ph, pw = self.psize
        best = None; bs = -1
        rare_targets = []
        if (lbl == ET_LABEL).any():  rare_targets.append(ET_LABEL)
        if (lbl == NET_LABEL).any(): rare_targets.append(NET_LABEL)
        if (lbl == CC_LABEL).any():  rare_targets.append(CC_LABEL)
        target_label = random.choice(rare_targets) if rare_targets and random.random() < 0.7 else None

        for _ in range(MAX_SAMPLING_ATTEMPTS):
            d0, h0, w0 = self._rc(lbl.shape)
            patch_lbl = lbl[d0:d0+pd, h0:h0+ph, w0:w0+pw]
            if target_label is not None:
                n_tgt = (patch_lbl == target_label).sum().item()
                if n_tgt > 50:
                    # v17: _c1h/_c4h field names are legacy (kept to avoid touching every
                    # log_epoch call site) but now track ET_LABEL/CC_LABEL respectively —
                    # the true rarest-vs-primary-metric classes — instead of dead raw-1/
                    # raw-4 checks that no longer match the (fixed) rare_targets set.
                    if target_label == ET_LABEL: self._c1h.append(n_tgt)
                    if target_label == CC_LABEL: self._c4h.append(n_tgt)
                    return self._ext(img, lbl, d0, h0, w0)
                if n_tgt > bs:
                    bs = n_tgt; best = (d0, h0, w0)
            else:
                fg = (patch_lbl > 0).float().mean().item()
                if fg >= MIN_TUMOR_FRACTION:
                    return self._ext(img, lbl, d0, h0, w0)
                fg_count = (patch_lbl > 0).sum().item()
                if fg_count > bs:
                    bs = fg_count; best = (d0, h0, w0)

        return self._ext(img, lbl, *(best or self._rc(lbl.shape)))
    def _aug(self, img, lbl):
        for id_,ld_ in [(1,0),(2,1),(3,2)]:
            if torch.rand(1)>0.5: img=torch.flip(img,[id_]); lbl=torch.flip(lbl,[ld_])
        return img,lbl
    def __getitem__(self, idx):
        path=self.files[idx//self.pps]
        try:
            d=self._load(path)
            if d is None: return torch.zeros(IN_CHANNELS,*self.psize),torch.zeros(self.psize,dtype=torch.long)
            img,lbl=d
            if self.is_train: ip,lp=self._sample(img,lbl); ip,lp=self._aug(ip,lp); ip=self.aug(ip)
            else:
                D,H,W=lbl.shape; pd,ph,pw=self.psize
                ip,lp=self._ext(img,lbl,max(0,(D-pd)//2),max(0,(H-ph)//2),max(0,(W-pw)//2))
            return ip,lp
        except Exception as e:
            print(f"[getitem err]: {e}")
            return torch.zeros(IN_CHANNELS,*self.psize),torch.zeros(self.psize,dtype=torch.long)

# ══════════════════════════════════════════════════════════════════════════════
#  MODEL COMPONENTS
# ══════════════════════════════════════════════════════════════════════════════
def get_groups(c, mx=8):
    for g in range(min(mx,c),0,-1):
        if c%g==0: return g
    return 1

class ResBlock(nn.Module):
    def __init__(self, ch, dil=1):
        super().__init__()
        self.c1=nn.Conv3d(ch,ch,3,padding=dil,dilation=dil,bias=False)
        self.n1=nn.GroupNorm(get_groups(ch),ch)
        self.c2=nn.Conv3d(ch,ch,3,padding=1,bias=False)
        self.n2=nn.GroupNorm(get_groups(ch),ch)
        se=max(1,ch//8)
        self.se=nn.Sequential(nn.AdaptiveAvgPool3d(1),nn.Conv3d(ch,se,1),nn.ReLU(True),nn.Conv3d(se,ch,1),nn.Sigmoid())
        self.act=nn.ReLU(True)
    def forward(self,x):
        o=self.act(self.n1(self.c1(x))); o=self.n2(self.c2(o))
        return self.act(o*self.se(o)+x)

class CoarseGating(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.g=nn.Conv3d(1,ch,1,bias=False); nn.init.zeros_(self.g.weight)
        self.a=nn.Parameter(torch.zeros(1))
    def forward(self, feat, c4p): return feat*(1.0+self.a*torch.sigmoid(self.g(c4p)))

class PrototypeBank(nn.Module):
    def __init__(self, dim, K=PROTO_K_BANK, m=PROTO_EMA_MOMENTUM):
        super().__init__()
        self.K=K; self.m=m
        self.register_buffer('p', torch.zeros(K,dim)); self.register_buffer('ok', torch.zeros(1,dtype=torch.bool))
    def _init(self, e):
        K=min(self.K,e.shape[0]); self.p[:K]=F.normalize(e[torch.randperm(e.shape[0])[:K]].detach(),dim=1); self.ok.fill_(True)
    @torch.no_grad()
    def update(self, e):
        if e.shape[0]<2: return
        if not self.ok.item(): self._init(e); return
        en=F.normalize(e.detach(),dim=1); pn=F.normalize(self.p,dim=1); a=(en@pn.T).argmax(dim=1)
        for k in range(self.K):
            c=en[a==k]
            if c.shape[0]>0: self.p[k]=F.normalize(self.m*self.p[k]+(1-self.m)*c.mean(0),dim=0)
    def diversity(self):
        if not self.ok.item(): return 0.0
        pn=F.normalize(self.p,dim=1); s=pn@pn.T
        return 1.0-s[~torch.eye(self.K,dtype=torch.bool,device=pn.device)].mean().item()

# v17 NOTE: MetaPrototypeHead/SupConLoss below are dead code — UNet3D uses _NullProto
# instead (never instantiates these), and META_LOSS_WEIGHT/SUPCON_LOSS_WEIGHT are both 0.
# Their internal `== 3` / `== 4` checks still assume the OLD (wrong) label mapping (v16
# ET_LABEL=3) and were NOT updated for V17-1, since fixing unreachable code is out of
# scope for a bug-fix-only pass. If this is ever revived, update `lb == 3` → `lb ==
# ET_LABEL` (now 1) first — as written it would silently target CC, not ET.
class MetaPrototypeHead(nn.Module):
    MAX_EMBED_SPATIAL = 2048

    def __init__(self, in_ch, dim=PROTO_DIM, n_ep=META_N_EPISODES, k=META_K_SHOT, mv=META_MAX_VOXELS):
        super().__init__()
        self.in_ch=in_ch; self.dim=dim
        self.proj=nn.Linear(in_ch, dim, bias=False)
        self.bank=PrototypeBank(dim); self.n_ep=n_ep; self.k=k; self.mv=mv

    def _embed(self, flat):
        return F.normalize(F.relu(self.proj(flat)), dim=1)

    def forward(self, feat, lbl):
        B, C = feat.shape[:2]
        with torch.no_grad():
            feat_flat = feat.detach().reshape(B, C, -1).permute(0, 2, 1)
            lbl_flat  = lbl.reshape(B, -1)

        losses = []; en_list = []; lb_list = []
        for b in range(B):
            N = feat_flat.shape[1]
            if N > self.MAX_EMBED_SPATIAL:
                ri = torch.randperm(N, device=feat.device)[:self.MAX_EMBED_SPATIAL]
                fb  = feat_flat[b][ri]
                lb  = lbl_flat[b][ri]
            else:
                fb  = feat_flat[b]
                lb  = lbl_flat[b]

            emb = self._embed(fb)
            en_list.append(emb)
            lb_list.append(lb)

            i_et = (lb == 3).nonzero(as_tuple=False).squeeze(1)
            i_rc = (lb == 4).nonzero(as_tuple=False).squeeze(1)
            i0   = (lb == 0).nonzero(as_tuple=False).squeeze(1)
            i_pos = i_et if i_et.shape[0] >= 2 * self.k else i_rc
            if i_pos.shape[0] < 2 * self.k:
                continue
            self.bank.update(emb[i_pos])
            for _ in range(self.n_ep):
                pm = torch.randperm(i_pos.shape[0], device=feat.device)
                sp  = i_pos[pm[:self.k]]
                qp  = i_pos[pm[self.k : self.k + self.mv // 2]]
                pr  = F.normalize(emb[sp].mean(0), dim=0)
                nn_ = min(i0.shape[0], qp.shape[0] * 3, self.mv)
                if nn_ < 2: continue
                ni = torch.randperm(i0.shape[0], device=feat.device)[:nn_]
                losses.append(F.softplus(-((emb[qp] @ pr).mean() - (emb[i0[ni]] @ pr).mean() - 0.3)))

        M = max(e.shape[0] for e in en_list) if en_list else 1
        en = torch.zeros(B, self.dim, M, device=feat.device)
        lbl_align = torch.full((B, M), -1, dtype=torch.long, device=feat.device)
        for b, e in enumerate(en_list):
            mlen = e.shape[0]
            en[b, :, :mlen] = e.T
            lbl_align[b, :mlen] = lb_list[b]

        if not losses:
            return torch.tensor(0., device=feat.device), en, lbl_align
        return torch.stack(losses).mean().clamp(-2, 2), en, lbl_align

class SupConLoss(nn.Module):
    def forward(self, en, lbl, lbl_align=None):
        B, dim, M = en.shape
        losses = []
        for b in range(B):
            emb = en[b].T
            if lbl_align is not None:
                la = lbl_align[b]
                valid = la >= 0
                if valid.sum() < 2:
                    continue
                emb = emb[valid]
                lbl_sub = la[valid]
            else:
                lbl_flat = lbl[b].reshape(-1)
                N = lbl_flat.shape[0]
                if N > M:
                    stride = max(1, N // M)
                    idx = torch.arange(0, N, stride, device=lbl.device)[:M]
                    lbl_sub = lbl_flat[idx]
                else:
                    lbl_sub = lbl_flat

            i_et = (lbl_sub == 3).nonzero(as_tuple=False).squeeze(1)
            i0 = (lbl_sub == 0).nonzero(as_tuple=False).squeeze(1)
            if i_et.shape[0] < 2 or i0.shape[0] < 2:
                continue
            if i_et.shape[0] > SUPCON_MAX_VOXELS:
                i_et = i_et[torch.randperm(i_et.shape[0], device=lbl.device)[:SUPCON_MAX_VOXELS]]
            i0 = i0[torch.randperm(i0.shape[0], device=lbl.device)[:min(i0.shape[0], SUPCON_MAX_VOXELS * 3)]]
            pos_e = emb[i_et]; bge = emb[i0]
            ps = (pos_e @ pos_e.T) / SUPCON_TEMPERATURE
            ps.fill_diagonal_(float('-inf'))
            ns = (pos_e @ bge.T) / SUPCON_TEMPERATURE
            lp = F.log_softmax(torch.cat([ps, ns], dim=1), dim=1)
            losses.append(-lp[:, :pos_e.shape[0] - 1].mean())
        if not losses:
            return torch.tensor(0., device=en.device)
        return SUPCON_LOSS_WEIGHT * torch.stack(losses).mean().clamp(max=5.)

class TopoLoss(nn.Module):
    def forward(self, logits, use_sigmoid):
        probs = logits_to_probs(logits, use_sigmoid)[:, 3:4]
        pad=2; lmax=F.max_pool3d(probs,5,stride=1,padding=pad); lmean=F.avg_pool3d(probs,5,stride=1,padding=pad)
        iso=lmax/(lmean+1e-6); mask=(probs>0.1).float().detach()
        if mask.mean()<1e-6: return torch.tensor(0.,device=logits.device)
        return TOPO_LOSS_WEIGHT*((iso*mask).sum()/(mask.sum()+1e-6))

class ETStructureLoss(nn.Module):
    def forward(self, logits, use_sigmoid):
        p = logits_to_probs(logits, use_sigmoid)[:, 3:4]
        if p.shape[2] < 2 or p.shape[3] < 2 or p.shape[4] < 2:
            return torch.tensor(0., device=logits.device)
        dx = (p[:, :, 1:, :, :] - p[:, :, :-1, :, :]).pow(2).mean()
        dy = (p[:, :, :, 1:, :] - p[:, :, :, :-1, :]).pow(2).mean()
        dz = (p[:, :, :, :, 1:] - p[:, :, :, :, :-1]).pow(2).mean()
        return (dx + dy + dz) / 3.

class SpecificityRegularizationLoss(nn.Module):
    """[V12-5] Penalises FP predictions for rare classes."""
    RARE_CLASSES = [1, 3, 4]

    def forward(self, probs5, t_oh):
        loss = torch.tensor(0., device=probs5.device)
        n_cls = 0
        for cls in self.RARE_CLASSES:
            p  = probs5[:, cls]
            t  = t_oh[:, cls]
            tn = ((1. - p) * (1. - t)).sum()
            fp = (p * (1. - t)).sum()
            spec = (tn + 1e-5) / (tn + fp + 1e-5)
            loss = loss + (1. - spec)
            n_cls += 1
        return loss / max(1, n_cls)

class LesionFragmentationLoss(nn.Module):
    TOP_FRAC = 0.30
    MIN_MASS = 1e-3

    def forward(self, logits, use_sigmoid):
        p = logits_to_probs(logits, use_sigmoid)[:, 3]
        losses = []
        for b in range(p.shape[0]):
            flat = p[b].reshape(-1)
            total_mass = flat.sum()
            if total_mass.item() < self.MIN_MASS:
                continue
            n_top = max(1, int(flat.numel() * self.TOP_FRAC))
            top_vals, _ = flat.topk(n_top)
            peak_mass = top_vals.sum()
            losses.append(1. - peak_mass / (total_mass + 1e-8))
        if not losses:
            return torch.tensor(0., device=logits.device)
        return torch.stack(losses).mean()

class EntropyFocusLoss(nn.Module):
    def forward(self, logits, lbl, use_sigmoid):
        probs=logits_to_probs(logits, use_sigmoid)
        ent=-(probs*torch.log(probs+1e-8)).sum(dim=1); loss=torch.tensor(0.,device=logits.device); nfg=0
        for cls in range(1,NUM_CLASSES):
            m=(lbl==cls).float()
            if m.sum()>0: loss+=(ent*m).sum()/(m.sum()+1e-6); nfg+=1
        return (ENTROPY_FOCUS_WEIGHT*loss/nfg) if nfg>0 else torch.tensor(0.,device=logits.device)

class ETBranch(nn.Module):
    def __init__(self, bn_ch, skip_ch):
        super().__init__()
        mid=max(8,bn_ch//4)
        self.r=nn.Sequential(nn.Conv3d(bn_ch,mid,1,bias=False),nn.GroupNorm(get_groups(mid),mid),nn.ReLU(True))
        self.s=nn.Sequential(nn.Conv3d(skip_ch,mid,1,bias=False),nn.GroupNorm(get_groups(mid),mid),nn.ReLU(True))
        self.f=nn.Sequential(nn.Conv3d(mid*2,mid,3,padding=1,bias=False),nn.GroupNorm(get_groups(mid),mid),nn.ReLU(True),ResBlock(mid))
        self.o=nn.Conv3d(mid,1,1)
    def forward(self, bn, skip):
        u=F.interpolate(self.r(bn),size=skip.shape[2:],mode='trilinear',align_corners=False)
        return self.o(self.f(torch.cat([u,self.s(skip)],dim=1)))

# ══════════════════════════════════════════════════════════════════════════════
#  CANONICAL LOGITS→PROBS CONVERSION
# ══════════════════════════════════════════════════════════════════════════════
def logits_to_probs(logits, use_sigmoid=True):
    """
    v16 dual-head:
        Input is now a tuple (wt_logit, cls_logit) from the model in eval mode.
        We return softmax probabilities over the 5 classes (BG, c1, c2, c3, c4)
        — this is what downstream code (sliding_window_inference, postprocess,
        calculate_metrics) expects as a class-probability tensor.

        WT is implicitly captured by softmax (BG class = NOT WT). The separate
        WT head's contribution: we use it as a soft GATE — multiply non-BG
        probabilities by sigmoid(wt) and renormalise. This sharpens FG/BG
        boundary using the WT head's stronger signal on that task.

    Back-compat: if `logits` is a single tensor (legacy v14/v15), assume it's
    already the class-prob tensor (or sigmoid input) and pass through.
    """
    if isinstance(logits, tuple) and len(logits) == 2:
        wt_logit, cls_logit = logits
        cls_probs = F.softmax(cls_logit, dim=1)                    # (B, 5, ...)
        wt_p = torch.sigmoid(wt_logit)                             # (B, 1, ...)
        # Soft gating: weight non-BG probs by wt_p, BG by (1 - wt_p)
        # then renormalise so probs still sum to 1.
        bg = cls_probs[:, 0:1] * (1.0 - wt_p) + (1.0 - wt_p) * 1e-6
        fg = cls_probs[:, 1:]  * wt_p
        gated = torch.cat([bg, fg], dim=1)
        gated = gated / gated.sum(dim=1, keepdim=True).clamp(min=1e-8)
        return gated
    # Legacy single-tensor path
    return torch.sigmoid(logits)

# ══════════════════════════════════════════════════════════════════════════════
#  U-NET 3D
# ══════════════════════════════════════════════════════════════════════════════
class UNet3D(nn.Module):
    """
    v16: Dual-head cascaded architecture (replaces v15's 6-channel region heads).

    Architecture:
        Encoder (shared) → bottleneck → Decoder (shared up to d1) → SPLIT:
            • WT head:  1×1 Conv → 1 channel    (binary "any tumor?")
            • CLS head: 3×3 Conv → CLS_HEAD_HIDDEN ch → 1×1 Conv → NUM_CLASSES ch
                        (softmax over {BG, c1, c2, c3, c4})

    Why two heads:
        v15 had 6 sigmoid heads sharing f=24 decoder features at d1. The
        decoder collapsed into a single discriminative axis (WT vs BG), and
        EVERY sub-class head ended up predicting essentially the same thing.
        EMBED audit at ep6 confirmed cosine(WT, c1, ET) = +1.000.

        v16 splits the task: WT head soaks up the easy gradient (binary
        FG vs BG), freeing the CLS head to focus on sub-class discrimination.
        The CLS head has its OWN refinement block (CLS_HEAD_HIDDEN intermediate
        channels) so it has dedicated capacity to learn sub-class features.

        Softmax over the 5 classes FORCES competition: BG, c1, c2, c3, c4 must
        ALL look different in feature space, or CE loss won't decrease.

    Deep supervision: applied to CLS head only (3 scales: d1, d2, d3). WT head
    doesn't need DS — the binary task is easy enough.
    """
    def __init__(self, in_ch=IN_CHANNELS, nc=NUM_CLASSES, f=INIT_FILTERS,
                 use_sigmoid=True, use_et_branch=False, use_cascade=None):
        super().__init__()
        # Flags kept for back-compat with run_training / checkpoint loading
        self.use_sigmoid    = True
        self.use_et_branch  = False
        self.use_cascade    = False
        self.training_stage = 2
        self.nc             = nc

        # ── Encoder (unchanged from v15) ──────────────────────────────────────
        self.e1=nn.Sequential(nn.Conv3d(in_ch,f,3,padding=1,bias=False),
                              nn.GroupNorm(get_groups(f),f),nn.ReLU(True),ResBlock(f))
        self.p1=nn.Conv3d(f,f,3,stride=2,padding=1,bias=False)
        self.e2=nn.Sequential(nn.Conv3d(f,f*2,3,padding=1,bias=False),
                              nn.GroupNorm(get_groups(f*2),f*2),nn.ReLU(True),ResBlock(f*2))
        self.p2=nn.Conv3d(f*2,f*2,3,stride=2,padding=1,bias=False)
        self.e3=nn.Sequential(nn.Conv3d(f*2,f*4,3,padding=1,bias=False),
                              nn.GroupNorm(get_groups(f*4),f*4),nn.ReLU(True),
                              ResBlock(f*4),ResBlock(f*4))
        self.p3=nn.Conv3d(f*4,f*4,3,stride=2,padding=1,bias=False)
        self.bot=nn.Sequential(nn.Conv3d(f*4,f*8,3,padding=1,bias=False),
                               nn.GroupNorm(get_groups(f*8),f*8),nn.ReLU(True),
                               ResBlock(f*8,dil=1),ResBlock(f*8,dil=2),ResBlock(f*8,dil=1))

        # ── Decoder (unchanged from v15) ──────────────────────────────────────
        self.u3=nn.Conv3d(f*8,f*4,1,bias=False)
        self.d3=nn.Sequential(nn.Conv3d(f*8,f*4,3,padding=1,bias=False),
                              nn.GroupNorm(get_groups(f*4),f*4),nn.ReLU(True),ResBlock(f*4))
        self.u2=nn.Conv3d(f*4,f*2,1,bias=False)
        self.d2=nn.Sequential(nn.Conv3d(f*4,f*2,3,padding=1,bias=False),
                              nn.GroupNorm(get_groups(f*2),f*2),nn.ReLU(True),ResBlock(f*2))
        self.u1=nn.Conv3d(f*2,f,1,bias=False)
        self.d1=nn.Sequential(nn.Conv3d(f*2,f,3,padding=1,bias=False),
                              nn.GroupNorm(get_groups(f),f),nn.ReLU(True),ResBlock(f))

        # ── v16 DUAL HEADS at full resolution ─────────────────────────────────
        # WT head: lightweight 1×1 conv (binary task, no need for refinement)
        self.wt_head = nn.Conv3d(f, 1, 1)

        # CLS head: 3×3 conv refinement → 5-class output. The intermediate
        # CLS_HEAD_HIDDEN-channel block gives the sub-class task its own
        # specialist features so it doesn't have to share with WT.
        ch = CLS_HEAD_HIDDEN
        self.cls_refine = nn.Sequential(
            nn.Conv3d(f, ch, 3, padding=1, bias=False),
            nn.GroupNorm(get_groups(ch), ch),
            nn.ReLU(True),
            ResBlock(ch),
        )
        self.cls_head = nn.Conv3d(ch, NUM_CLASSES, 1)

        # Deep supervision — CLS head only, at scales d2 and d3
        self.ds_cls_d2 = nn.Conv3d(f * 2, NUM_CLASSES, 1)
        self.ds_cls_d3 = nn.Conv3d(f * 4, NUM_CLASSES, 1)

        # Dummy attributes so checkpoint-loading & run_training don't crash
        self.proto         = _NullProto(f)
        self.et_branch     = None
        self.cascade_head  = None
        self.gate          = nn.Identity()
        # Legacy v15 attribute names kept as dummies so old code paths don't break
        self.final = self.cls_head        # alias — used by some legacy hooks

        self._init_heads()

    def _init_heads(self, std=0.02):
        """v16: small Gaussian init on all final-stage convs. No special bias
        needed (softmax has its own BG class for cold-start)."""
        for m in [self.wt_head, self.cls_head, self.ds_cls_d2, self.ds_cls_d3]:
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        # WT bias slightly positive (kept from v15 — helps WT head start
        # predicting something rather than sitting at sigmoid=0.5 boundary)
        self.wt_head.bias.data.fill_(0.3)

    # Back-compat alias used by some legacy resume paths
    def _apply_small_gaussian_init(self, std=0.02):
        self._init_heads(std=std)

    def _init_region_heads(self, std=0.02):
        """v15 alias — redirects to v16 head init."""
        self._init_heads(std=std)

    def forward(self, x, lbl=None):
        e1=self.e1(x); e2=self.e2(self.p1(e1)); e3=self.e3(self.p2(e2)); b=self.bot(self.p3(e3))
        d3=self.d3(torch.cat([self.u3(F.interpolate(b ,e3.shape[2:],mode='trilinear',align_corners=False)),e3],dim=1))
        d2=self.d2(torch.cat([self.u2(F.interpolate(d3,e2.shape[2:],mode='trilinear',align_corners=False)),e2],dim=1))
        d1=self.d1(torch.cat([self.u1(F.interpolate(d2,e1.shape[2:],mode='trilinear',align_corners=False)),e1],dim=1))

        # ── Dual heads ────────────────────────────────────────────────────────
        wt_logit  = self.wt_head(d1)                       # (B, 1, D, H, W)
        cls_feat  = self.cls_refine(d1)                    # (B, CLS_HIDDEN, ...)
        cls_logit = self.cls_head(cls_feat)                # (B, 5, D, H, W)

        if self.training:
            shp = cls_logit.shape[2:]
            ds_d2 = F.interpolate(self.ds_cls_d2(d2), shp, mode='trilinear', align_corners=False)
            ds_d3 = F.interpolate(self.ds_cls_d3(d3), shp, mode='trilinear', align_corners=False)
            # Return tuple (wt_logit, list_of_cls_logits) — handled by RegionSegLoss/SegLoss
            return (wt_logit, [cls_logit, ds_d2, ds_d3]), {}
        # Eval mode: return packaged tuple (wt_logit, cls_logit_main)
        return (wt_logit, cls_logit)


class _NullProto(nn.Module):
    """Stub so legacy refs (`model.proto.bank.diversity()`) still work."""
    def __init__(self, f):
        super().__init__()
        self.bank = type('B', (), {'diversity': lambda self_: 0.0})()
    def forward(self, *a, **k):
        return torch.tensor(0.), None, None

# ══════════════════════════════════════════════════════════════════════════════
#  SOFT LABEL HELPER (back-compat stub)
# ══════════════════════════════════════════════════════════════════════════════
def soft_onehot(target):
    """v14: back-compat only — not used in region-based pipeline."""
    return F.one_hot(target, NUM_CLASSES).permute(0, 4, 1, 2, 3).float()

# ══════════════════════════════════════════════════════════════════════════════
#  v14 REGION-BASED LOSS (replaces SigmoidSegLoss/SoftmaxSegLoss/Tversky/Focal soup)
# ══════════════════════════════════════════════════════════════════════════════
class DualHeadSegLoss(nn.Module):
    """
    v16 loss for the dual-head architecture.

    Model output (training): tuple (wt_logit, [cls_main, cls_ds2, cls_ds3])
        wt_logit  : (B, 1, D, H, W) — binary WT
        cls_logits: list of (B, NUM_CLASSES, D, H, W) — 5-class softmax logits

    Model output (eval): tuple (wt_logit, cls_logit)

    Loss = WT_W * (Dice_binary + BCE) for WT head
         + CLS_W * (multi-class soft-Dice + weighted CE) for CLS head
                   (with deep supervision weighting across scales)
    """
    def __init__(self):
        super().__init__()
        self.register_buffer('ce_w', torch.tensor(CLS_CE_WEIGHTS, dtype=torch.float32))
        # WT pos_weight from the v15 region config (REGION_POS_W[0] = 10.0)
        self.register_buffer('wt_pos_w', torch.tensor([REGION_POS_W[0]], dtype=torch.float32))

    # ── WT (binary) ───────────────────────────────────────────────────────────
    @staticmethod
    def _wt_dice(logit, tgt, eps=1e-5):
        """logit, tgt: (B, 1, D, H, W). Scalar Dice loss."""
        p = torch.sigmoid(logit)
        dims = (0, 2, 3, 4)
        inter = (p * tgt).sum(dim=dims)
        denom = p.sum(dim=dims) + tgt.sum(dim=dims)
        return (1. - (2 * inter + eps) / (denom + eps)).mean()

    def _wt_loss(self, wt_logit, target):
        wt_tgt = (target > 0).float().unsqueeze(1)               # (B, 1, ...)
        dice = self._wt_dice(wt_logit, wt_tgt)
        pw = self.wt_pos_w.to(wt_logit.device).view(1, -1, 1, 1, 1)
        bce = F.binary_cross_entropy_with_logits(
            wt_logit, wt_tgt, reduction='mean', pos_weight=pw
        )
        return dice + bce

    # ── CLS (5-class softmax) ─────────────────────────────────────────────────
    @staticmethod
    def _cls_dice(logits, target_oh, eps=1e-5):
        """
        logits   : (B, C, D, H, W)
        target_oh: (B, C, D, H, W) one-hot
        Returns mean Dice loss across the non-BG classes (BG dominates and
        gets very high Dice trivially, so we exclude it from this term).
        """
        p = F.softmax(logits, dim=1)
        dims = (0, 2, 3, 4)
        inter = (p * target_oh).sum(dim=dims)
        denom = p.sum(dim=dims) + target_oh.sum(dim=dims)
        dice_per_cls = 1. - (2 * inter + eps) / (denom + eps)     # (C,)
        return dice_per_cls[1:].mean()                            # skip BG

    def _cls_loss_one_scale(self, cls_logits, target):
        # Weighted CE
        ce_w = self.ce_w.to(cls_logits.device)
        ce = F.cross_entropy(cls_logits, target, weight=ce_w, reduction='mean')
        # Multi-class Dice
        tgt_oh = F.one_hot(target, NUM_CLASSES).permute(0, 4, 1, 2, 3).float()
        dice = self._cls_dice(cls_logits, tgt_oh)
        return ce + dice

    def _cls_loss_deep_sup(self, cls_logits_list, target):
        ds_weights = DS_WEIGHTS[:len(cls_logits_list)]
        s = sum(ds_weights); ds_weights = [w / s for w in ds_weights]
        total = 0.
        for i, logits in enumerate(cls_logits_list):
            if logits.shape[2:] != target.shape[1:]:
                # downsample target to match this DS scale
                tgt = F.interpolate(target.unsqueeze(1).float(),
                                    size=logits.shape[2:],
                                    mode='nearest').squeeze(1).long()
            else:
                tgt = target
            total = total + ds_weights[i] * self._cls_loss_one_scale(logits, tgt)
        return total

    def forward(self, outputs, target):
        """
        outputs: either (wt_logit, [cls_main, cls_ds2, cls_ds3])  — training
                 or     (wt_logit, cls_logit)                      — eval
        target : (B, D, H, W) long
        """
        wt_logit, cls_out = outputs
        wt_part = self._wt_loss(wt_logit, target)
        if isinstance(cls_out, (list, tuple)):
            cls_part = self._cls_loss_deep_sup(list(cls_out), target)
        else:
            cls_part = self._cls_loss_one_scale(cls_out, target)
        return WT_LOSS_WEIGHT * wt_part + CLS_LOSS_WEIGHT * cls_part


# ── Back-compat aliases ───────────────────────────────────────────────────────
class RegionSegLoss(DualHeadSegLoss):
    """v15 alias — v16 uses DualHeadSegLoss but keeps the old class name working."""
    pass


class SegLoss(nn.Module):
    """Wrapper kept for back-compat with run_training / checkpoint code paths."""
    def __init__(self, use_sigmoid=True):
        super().__init__()
        self.reg = DualHeadSegLoss()
        self.use_sigmoid = True
    def forward(self, logits, target):
        return self.reg(logits, target)


# Back-compat stubs (so any leftover references don't crash) ─────────────────
class TverskyLoss(nn.Module):
    def forward(self, *a, **k): return torch.tensor(0.)
class TotalVariation3D(nn.Module):
    def forward(self, *a, **k): return torch.tensor(0.)
class FocalBCEWithLogits(nn.Module):
    def __init__(self, *a, **k): super().__init__()
    def forward(self, *a, **k): return torch.tensor(0.)
class SigmoidSegLoss(SegLoss): pass
class SoftmaxSegLoss(SegLoss): pass

def et_branch_loss(et_logit, target):
    """v14 stub — ET branch removed; always returns zero."""
    return torch.tensor(0., device=et_logit.device if hasattr(et_logit,'device') else 'cpu')


# ══════════════════════════════════════════════════════════════════════════════
#  HD95 / SLIDING WINDOW / POSTPROCESSING / METRICS
# ══════════════════════════════════════════════════════════════════════════════
def compute_hd95(pb, gb, spacing=(1.,1.,1.)):
    pp=np.argwhere(pb).astype(np.float64)*np.array(spacing)
    gp=np.argwhere(gb).astype(np.float64)*np.array(spacing)
    if len(pp)==0 and len(gp)==0: return 0.
    if len(pp)==0 or len(gp)==0:  return np.nan
    d1=cKDTree(gp).query(pp,workers=1)[0]; d2=cKDTree(pp).query(gp,workers=1)[0]
    return float(np.percentile(np.concatenate([d1,d2]),95))

def _gaussian_kernel_3d(patch_size, sigma_scale=0.125):
    """[V12-4] 3-D Gaussian importance map for sliding-window inference."""
    sigmas = [max(p * sigma_scale, 1e-3) for p in patch_size]
    coords = [np.arange(p, dtype=np.float32) - (p - 1) / 2.0 for p in patch_size]
    gd = np.exp(-(coords[0][:, None, None] ** 2) / (2 * sigmas[0] ** 2))
    gh = np.exp(-(coords[1][None, :, None] ** 2) / (2 * sigmas[1] ** 2))
    gw = np.exp(-(coords[2][None, None, :] ** 2) / (2 * sigmas[2] ** 2))
    g = (gd * gh * gw).astype(np.float32)
    g = g / g.max()
    return torch.from_numpy(g).unsqueeze(0)

@torch.no_grad()
def sliding_window_inference(model, volume, patch_size=PATCH_SIZE, overlap=HD95_SLIDING_OVERLAP, device=DEVICE):
    model.eval(); C,D,H,W=volume.shape; pd,ph,pw=patch_size
    padD=max(0,pd-D); padH=max(0,ph-H); padW=max(0,pw-W)
    if padD or padH or padW:
        volume=F.pad(volume.unsqueeze(0),[padW//2,padW-padW//2,padH//2,padH-padH//2,padD//2,padD-padD//2]).squeeze(0)
    _,D2,H2,W2=volume.shape; st=tuple(max(1,int(p*(1-overlap))) for p in patch_size)

    # [V12-1] gs() always returns a list
    def gs(dim,p,s):
        starts=list(range(0,dim-p+1,s))
        if not starts or starts[-1]+p<dim:
            starts.append(max(0,dim-p))
        return starts

    gauss = _gaussian_kernel_3d(patch_size)
    # v16: accumulate softmax probs over NUM_CLASSES channels (BG, c1, c2, c3, c4)
    accum=torch.zeros(NUM_CLASSES,D2,H2,W2); weight_sum=torch.zeros(1,D2,H2,W2)
    for d0 in gs(D2,pd,st[0]):
        for h0 in gs(H2,ph,st[1]):
            for w0 in gs(W2,pw,st[2]):
                pat=volume[:,d0:d0+pd,h0:h0+ph,w0:w0+pw].unsqueeze(0).to(device)
                with autocast(device_type=device.type):
                    # logits_to_probs handles the dual-head tuple → (B, NUM_CLASSES, ...)
                    probs=logits_to_probs(model(pat))[0].cpu()
                accum[:,d0:d0+pd,h0:h0+ph,w0:w0+pw]+=probs*gauss
                weight_sum[:,d0:d0+pd,h0:h0+ph,w0:w0+pw]+=gauss
    res=accum/weight_sum.clamp(min=1e-8)
    if padD or padH or padW:
        res=res[:,padD//2:padD//2+D,padH//2:padH//2+H,padW//2:padW//2+W]
    return res

def _to_np(t): return t.cpu().numpy() if isinstance(t,torch.Tensor) else t

def remove_small(mask,sz,conn=3):
    arr=_to_np(mask); st=ndimage.generate_binary_structure(3,conn)
    lb,n=ndimage.label(arr,structure=st)
    if n==0: return mask
    sizes=np.bincount(lb.ravel()); keep=sizes>sz; keep[0]=False; clean=keep[lb]
    return torch.from_numpy(clean.astype(arr.dtype)).to(mask.device) if isinstance(mask,torch.Tensor) else clean

def morph_open(mask):
    arr=_to_np(mask); st=ndimage.generate_binary_structure(3,1)
    r=ndimage.binary_opening(arr,structure=st,iterations=1)
    return torch.from_numpy(r.astype(arr.dtype)).to(mask.device) if isinstance(mask,torch.Tensor) else r

@torch.no_grad()
def postprocess(logits, use_sigmoid=True):
    """
    v16 dual-head postprocess:
        1. logits_to_probs handles the dual-head tuple → returns (B, 5, ...) softmax-gated probs
        2. argmax → class prediction in {0,1,2,3,4}
        3. component-size filter per BraTS lesion-wise rule (<50 voxels removed)
    Returns (pred_label_map, list_of_fp_dicts) — matches v14/v15 signature.
    """
    probs = logits_to_probs(logits)            # (B, 5, ...)
    pred  = torch.argmax(probs, dim=1)         # (B, ...) in {0,1,2,3,4}
    B = pred.shape[0]
    out, fps = [], []
    for b in range(B):
        p = pred[b].clone()
        fp = {}
        for cls in range(1, NUM_CLASSES):
            mask = (p == cls)
            if mask.any():
                cleaned = remove_small(mask, MIN_COMPONENT_VOXELS)
                removed = mask & ~cleaned
                if removed.any():
                    fp[f'c{cls}'] = fp.get(f'c{cls}', 0) + int(removed.sum().item())
                p[removed] = 0
        out.append(p); fps.append(fp)
    return torch.stack(out), fps

def compute_nsd(pb,gb,tol=2):
    st=ndimage.generate_binary_structure(3,1); pb=pb.astype(bool); gb=gb.astype(bool)
    if not pb.any() and not gb.any(): return 1.
    if not pb.any() or not gb.any():  return -1.
    ps=pb&~binary_erosion(pb,structure=st); gs=gb&~binary_erosion(gb,structure=st)
    if not ps.any() or not gs.any(): return -1.
    gd=distance_transform_edt(~gb); pd_=distance_transform_edt(~pb)
    return float(((gd[ps]<=tol).sum()+(pd_[gs]<=tol).sum())/max(1,ps.sum()+gs.sum()))

def brier(p,l): return float(np.mean((p-l.astype(np.float32))**2))
def ece_fn(p,l,nb=ECE_N_BINS):
    bins=np.linspace(0,1,nb+1); e=0.; n=len(p)
    for i in range(nb):
        ib=(p>=bins[i])&(p<bins[i+1])
        if ib.sum()>0: e+=(ib.sum()/n)*abs(l[ib].mean()-p[ib].mean())
    return float(e)

@torch.no_grad()
def calculate_metrics(logits_or_pred, target, already_argmaxed=False, use_sigmoid=True):
    """
    v16: compute Dice/Recall/Precision per class AND per region (WT, TC, ET).
    - If `already_argmaxed`, `logits_or_pred` is a label map (post-processed output).
    - Otherwise it's a tuple (wt_logit, cls_logit) from the dual-head model.
    """
    if already_argmaxed:
        pred  = logits_or_pred
        probs = None
    else:
        probs = logits_to_probs(logits_or_pred)        # (B, 5, ...)  softmax-gated
        pred  = torch.argmax(probs, dim=1)             # (B, ...)

    cd = {}; ds = []
    # Per-raw-class Dice/Recall/Precision
    for cls in range(1, NUM_CLASSES):
        key = f'c{cls}'
        pc = (pred == cls).float(); tc = (target == cls).float()
        if tc.sum() > 0:
            inter = (pc * tc).sum()
            d  = float((2*inter + 1e-5) / (pc.sum() + tc.sum() + 1e-5))
            r  = float((inter + 1e-5)   / (tc.sum() + 1e-5))
            pr = float((inter + 1e-5)   / (pc.sum() + 1e-5)) if pc.sum() > 0 else 0.
            ds.append(d); cd[key] = d
            cd[f'{key}_recall'] = r; cd[f'{key}_precision'] = pr
        else:
            cd[key] = cd[f'{key}_recall'] = cd[f'{key}_precision'] = -1.

    # WT
    pw = (pred > 0).float(); tw = (target > 0).float()
    if tw.sum() > 0:
        inter = (pw * tw).sum()
        cd['WT']           = float((2*inter+1e-5) / (pw.sum()+tw.sum()+1e-5))
        cd['WT_recall']    = float((inter+1e-5)   / (tw.sum()+1e-5))
        cd['WT_precision'] = float((inter+1e-5)   / (pw.sum()+1e-5)) if pw.sum()>0 else 0.
    else:
        cd['WT'] = cd['WT_recall'] = cd['WT_precision'] = -1.

    # TC (using configured TC_LABELS — verified for BraTS-PED 2024)
    tc_pred = torch.zeros_like(pred, dtype=torch.bool)
    tc_tgt  = torch.zeros_like(target, dtype=torch.bool)
    for lv in TC_LABELS:
        tc_pred |= (pred == lv); tc_tgt |= (target == lv)
    pt = tc_pred.float(); tt = tc_tgt.float()
    if tt.sum() > 0:
        inter = (pt * tt).sum()
        cd['TC']           = float((2*inter+1e-5) / (pt.sum()+tt.sum()+1e-5))
        cd['TC_recall']    = float((inter+1e-5)   / (tt.sum()+1e-5))
        cd['TC_precision'] = float((inter+1e-5)   / (pt.sum()+1e-5)) if pt.sum()>0 else 0.
    else:
        cd['TC'] = cd['TC_recall'] = cd['TC_precision'] = -1.

    # ET (using ET_LABEL)
    pe = (pred == ET_LABEL).float(); te = (target == ET_LABEL).float()
    if te.sum() > 0:
        inter = (pe * te).sum()
        cd['ET']        = float((2*inter+1e-5) / (pe.sum()+te.sum()+1e-5))
        cd['ET_recall'] = float((inter+1e-5)   / (te.sum()+1e-5))
    else:
        cd['ET'] = cd['ET_recall'] = -1.

    lm = _lesion_metrics(pred, target, probs, use_sigmoid=True)
    valid_ds = [v for v in ds if v >= 0]
    return float(np.mean(valid_ds)) if valid_ds else 0., cd, lm

def _lesion_metrics(pred, target, probs=None, use_sigmoid=True):
    st=ndimage.generate_binary_structure(3,2); tfp=0; ttp=0; tgt=0
    nsd_v=[]; bwt=[]; ewt=[]; bc3=[]; ec3=[]; bc4=[]; ec4=[]
    sdice={'small':[],'med':[],'large':[]}; ent4m=[]; ent4u=[]
    for b in range(pred.shape[0]):
        pnp=pred[b].cpu().numpy(); tnp=target[b].cpu().numpy()
        pw=(pnp>0); gw=(tnp>0)
        pl,np_=ndimage.label(pw,structure=st); gl,ng=ndimage.label(gw,structure=st)
        tgt+=ng; tfp+=sum(1 for pid in range(1,np_+1) if not ((pl==pid)&gw).any())
        ttp+=sum(1 for gid in range(1,ng+1)  if ((gl==gid)&pw).any())
        for gid in range(1,ng+1):
            gc=gl==gid; sz=gc.sum(); dv=(2*(pw&gc).sum()+1e-5)/(sz+pw[gc].sum()+1e-5)
            sdice['small' if sz<100 else ('med' if sz<1000 else 'large')].append(float(dv))
        ns=compute_nsd(pw,gw)
        if ns>=0: nsd_v.append(ns)
        if probs is not None:
            p5 = probs[b].cpu().numpy()        # (NUM_CLASSES, ...) — softmax-gated probs
            # v17 channel layout: 0=BG, 1=c1(ET), 2=c2(NET), 3=c3(CC), 4=c4(ED)
            wt_p = 1.0 - p5[0]                 # WT prob = 1 - BG prob
            bwt.append(brier(wt_p.flatten(),  gw.flatten().astype(np.float32)))
            ewt.append(ece_fn(wt_p.flatten(), gw.flatten().astype(np.float32)))
            et_p = p5[ET_LABEL]                # ET probability (channel = ET_LABEL)
            bc3.append(brier(et_p.flatten(),  (tnp == ET_LABEL).flatten().astype(np.float32)))
            ec3.append(ece_fn(et_p.flatten(), (tnp == ET_LABEL).flatten().astype(np.float32)))
            c4_p = p5[4]                       # c4 probability (channel 4)
            bc4.append(brier(c4_p.flatten(),  (tnp == 4).flatten().astype(np.float32)))
            ec4.append(ece_fn(c4_p.flatten(), (tnp == 4).flatten().astype(np.float32)))
            # Per-voxel entropy of the softmax (real entropy now, not a stub)
            probs_b = torch.clamp(probs[b], 1e-6, 1 - 1e-6)
            ent = -(probs_b * torch.log(probs_b)).sum(dim=0)
            c4gt = torch.from_numpy(tnp == 4).to(probs.device)
            if c4gt.sum() > 0:
                ev = ent[c4gt]
                ent4m.append(ev.mean().item())
                ent4u.append((ev > ENTROPY_THRESHOLD).float().mean().item())
    m=lambda v: float(np.mean(v)) if v else -1.
    return {'fp_components':tfp/max(1,pred.shape[0]),'lesion_recall':ttp/max(1,tgt),
            'wt_nsd':m(nsd_v),'wt_brier':m(bwt),'wt_ece':m(ewt),
            'c3_brier':m(bc3),'c3_ece':m(ec3),'c4_brier':m(bc4),'c4_ece':m(ec4),
            'dice_small':m(sdice['small']),'dice_med':m(sdice['med']),'dice_large':m(sdice['large']),
            'c4_entropy_mean':m(ent4m),'c4_unc_frac':m(ent4u)}

def combined_score(cd):
    """v17: same four-class weighting as v16, but reads raw-indexed keys (c1..c4)
    directly instead of the 'ET' alias. v16's 'ET' key was ET_LABEL-derived and pointed
    at raw label 3 (see V17-1/V17-3 in the module docstring); now that ET_LABEL correctly
    points at raw label 1, reading cd['ET'] here would silently duplicate cd['c1'] and
    drop raw label 3 out of the score. Using 'c3' directly keeps this formula's actual
    behavior identical to what v16 was really computing (just correctly named now)."""
    def gv(k):
        v = cd.get(k, -1.)
        return max(0., v) if v >= -0.5 else 0.
    return (0.20*gv('WT')      + 0.20*gv('TC')      + 0.20*gv('c3')
          + 0.15*gv('c1')      + 0.10*gv('c2')      + 0.15*gv('c4'))

def floor_ok(cd):
    """v17: WT_recall floor (unchanged from v16) PLUS a minimal per-class 'not dead'
    floor on the three raw tumor sub-classes (c1=ET, c2=NET, c3=CC) whenever present in
    this validation batch. v16 only gated on WT_recall (MIN_C1_DICE_TO_SAVE was explicitly
    left at 0.0, comment: "don't gate on c1 floor yet") — which structurally allowed a
    checkpoint to be marked "best" via WT/TC/CC gains alone while a sub-class sat at
    Dice=0.0 for the whole run. See V17-4 in the module docstring. This floor is
    deliberately lenient (just "not exactly zero", not a target value) and skips any
    class absent from this batch (cd[key]==-1) so it doesn't block legitimate early
    checkpoints on validation-patch coverage gaps."""
    wr = cd.get('WT_recall', -1.)
    if not (wr >= MIN_WT_RECALL_TO_SAVE if wr >= -0.5 else False):
        return False
    for key in ('c1', 'c2', 'c3'):
        v = cd.get(key, -1.)
        if v >= -0.5 and v <= MIN_C1_DICE_TO_SAVE:
            return False
    return True

# ══════════════════════════════════════════════════════════════════════════════
#  VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════
def _overlay(ax, img_slice, seg_slice, alpha=0.45, title=''):
    ax.imshow(img_slice, cmap='gray', vmin=np.percentile(img_slice,2), vmax=np.percentile(img_slice,98))
    rgba=np.zeros((*img_slice.shape,4), dtype=np.float32)
    for cls in range(1,NUM_CLASSES):
        mask=(seg_slice==cls)
        if mask.any(): rgba[mask]=_CLASS_COLORS[cls]
    ax.imshow(rgba, alpha=alpha); ax.set_title(title, fontsize=9, fontweight='bold')
    ax.axis('off')

def save_rich_visualization(model, val_files, epoch, device, n_cases=3, history=None):
    if not _HAS_MPL: return
    os.makedirs(VIZ_SAVE_DIR, exist_ok=True)
    model.eval()

    with torch.no_grad():
        for ci, path in enumerate(val_files[:n_cases]):
            try:
                raw=torch.load(path,map_location='cpu',weights_only=False)
                img_full=raw['image'].float(); gt_full=raw['label'].long(); del raw; gc.collect()
                img_norm=nnunet_normalization(img_full.clone())
                D,H,W=gt_full.shape; pd,ph,pw=PATCH_SIZE
                d0,h0,w0=max(0,(D-pd)//2),max(0,(H-ph)//2),max(0,(W-pw)//2)
                ip=img_norm[:,d0:d0+pd,h0:h0+ph,w0:w0+pw].unsqueeze(0).to(device)
                lp=gt_full[d0:d0+pd,h0:h0+ph,w0:w0+pw].numpy()

                raw_out = model(ip)
                # v16: model returns (wt_logit, cls_logit) tuple in eval mode.
                # logits_to_probs gives softmax-gated (1, NUM_CLASSES, ...) probs.
                probs_cls = logits_to_probs(raw_out)[0].cpu()    # (NUM_CLASSES, D, H, W)
                pred_cls  = torch.argmax(probs_cls, dim=0).numpy()

                tumor_mask=(lp>0)
                z_mid=int(np.argmax(tumor_mask.sum(axis=(1,2)))) if tumor_mask.any() else lp.shape[0]//2
                t1c=img_full[0,d0:d0+pd,h0:h0+ph,w0:w0+pw].numpy()[z_mid]
                t2f=img_full[2,d0:d0+pd,h0:h0+ph,w0:w0+pw].numpy()[z_mid]
                gt_sl=lp[z_mid]; pr_sl=pred_cls[z_mid]
                # ET channel is ET_LABEL (=1, raw label 1) in the softmax output
                et_prob = probs_cls[ET_LABEL].numpy()[z_mid]
                fp_map=((pr_sl>0)&(gt_sl==0)).astype(np.float32)
                fn_map=((gt_sl>0)&(pr_sl==0)).astype(np.float32)

                fig,axes=plt.subplots(2,4,figsize=(20,10))
                fig.suptitle(f"Epoch {epoch}  —  Case {ci+1}: {os.path.basename(path)}",
                             fontsize=11, fontweight='bold')
                fig.patch.set_facecolor('#1a1a2e')
                for ax in axes.flat: ax.set_facecolor('#1a1a2e')

                axes[0,0].imshow(t1c,cmap='gray',vmin=np.percentile(t1c,2),vmax=np.percentile(t1c,98))
                axes[0,0].set_title('T1c',color='white',fontsize=9); axes[0,0].axis('off')
                axes[0,1].imshow(t2f,cmap='gray',vmin=np.percentile(t2f,2),vmax=np.percentile(t2f,98))
                axes[0,1].set_title('T2-FLAIR',color='white',fontsize=9); axes[0,1].axis('off')
                _overlay(axes[0,2],t1c,gt_sl,title='Ground Truth')
                axes[0,2].set_title('Ground Truth',color='white',fontsize=9)
                _overlay(axes[0,3],t1c,pr_sl,title='Prediction')
                axes[0,3].set_title('Prediction',color='white',fontsize=9)

                im=axes[1,0].imshow(et_prob,cmap='hot',vmin=0,vmax=1)
                axes[1,0].set_title('ET/c1 Prob',color='white',fontsize=9)
                axes[1,0].axis('off'); plt.colorbar(im,ax=axes[1,0],fraction=0.046,pad=0.04)

                err=np.zeros((*gt_sl.shape,3),dtype=np.float32)
                err[fp_map>0]=[1,0.2,0.2]; err[fn_map>0]=[0.2,0.2,1]
                axes[1,1].imshow(t1c,cmap='gray',vmin=np.percentile(t1c,2),vmax=np.percentile(t1c,98))
                axes[1,1].imshow(err,alpha=0.6)
                axes[1,1].set_title('Error Map (FP=red FN=blue)',color='white',fontsize=9); axes[1,1].axis('off')

                # v16: softmax channels directly map to classes (ch i = class i)
                prob_rgb=np.zeros((*gt_sl.shape,3),dtype=np.float32)
                for cls in range(1, NUM_CLASSES):
                    p_ch = probs_cls[cls].numpy()[z_mid]
                    prob_rgb += np.stack([p_ch*_CLASS_COLORS[cls,0],
                                          p_ch*_CLASS_COLORS[cls,1],
                                          p_ch*_CLASS_COLORS[cls,2]], axis=-1)
                prob_rgb=np.clip(prob_rgb,0,1)
                axes[1,2].imshow(prob_rgb); axes[1,2].set_title('Multi-class Prob',color='white',fontsize=9); axes[1,2].axis('off')

                patches=[mpatches.Patch(color=_CLASS_COLORS[i,:3],label=_CLASS_NAMES[i]) for i in range(1,NUM_CLASSES)]
                axes[1,3].legend(handles=patches,loc='center',fontsize=10,framealpha=0.3,
                                  facecolor='#1a1a2e',labelcolor='white',title='Classes',title_fontsize=10)
                axes[1,3].set_facecolor('#1a1a2e'); axes[1,3].axis('off')

                for ax in axes.flat: [t.set_color('white') for t in ax.get_xticklabels()+ax.get_yticklabels()]
                plt.tight_layout(rect=[0,0,1,0.95])
                fname=os.path.join(VIZ_SAVE_DIR,f"ep{epoch:03d}_case{ci+1}.png")
                fig.savefig(fname,dpi=120,bbox_inches='tight',facecolor=fig.get_facecolor())
                plt.close(fig)
                print(f"  [VIZ] Saved: {fname}")
            except Exception as e:
                print(f"  [VIZ] Case {ci+1} failed: {e}")

    if history and len(history)>1:
        try:
            eps=[h['epoch'] for h in history]
            seg=[h['seg_loss'] for h in history]
            wt =[max(0.,h['post_wt']) for h in history]
            c3 =[max(0.,h['c3_dice']) for h in history]
            c1 =[max(0.,h['c1_dice']) for h in history]
            sc =[h['score'] for h in history]
            nsd=[max(0.,h.get('wt_nsd',-1)) for h in history]

            fig,axes=plt.subplots(2,3,figsize=(18,9))
            fig.suptitle('BraTS-PED v18 — Training Curves',fontsize=13,fontweight='bold')
            fig.patch.set_facecolor('#0d1117')
            for ax in axes.flat:
                ax.set_facecolor('#161b22'); ax.tick_params(colors='white')
                ax.spines['bottom'].set_color('#30363d'); ax.spines['left'].set_color('#30363d')
                ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

            kw=dict(linewidth=2,marker='o',markersize=3)
            axes[0,0].plot(eps,seg,color='#ff7b72',label='Seg Loss',**kw)
            axes[0,0].set_title('Segmentation Loss',color='white'); axes[0,0].legend(labelcolor='white')
            axes[0,1].plot(eps,wt,color='#79c0ff',label='WT Dice',**kw)
            axes[0,1].plot(eps,c1,color='#ffa657',label='c1/ET',**kw)
            axes[0,1].plot(eps,c3,color='#3fb950',label='c3/CC',**kw)
            axes[0,1].set_ylim(0,1); axes[0,1].set_title('Dice Scores',color='white'); axes[0,1].legend(labelcolor='white')
            axes[0,2].plot(eps,sc,color='#d2a8ff',label='CombScore',**kw)
            axes[0,2].set_ylim(0,1); axes[0,2].set_title('Combined Score',color='white'); axes[0,2].legend(labelcolor='white')
            axes[1,0].plot(eps,nsd,color='#56d364',label='WT NSD',**kw)
            axes[1,0].set_ylim(0,1); axes[1,0].set_title('NSD (WT)',color='white'); axes[1,0].legend(labelcolor='white')
            gn=[h.get('grad_norm',0) for h in history]
            axes[1,1].plot(eps,gn,color='#ff9bce',label='GradNorm (EMA)',**kw)
            axes[1,1].set_title('Gradient Norm EMA',color='white'); axes[1,1].legend(labelcolor='white')
            et_b=[]; con=[]
            for h in history:
                ve=h.get('et_b_loss',-1.); et_b.append(ve if ve>=-0.5 else np.nan)
                vc=h.get('consist_loss',-1.); con.append(vc if vc>=-0.5 else np.nan)
            axes[1,2].plot(eps,et_b,color='#ffd700',label='ET-branch loss',**kw)
            axes[1,2].plot(eps,con,color='#87ceeb',label='Consistency',**kw)
            axes[1,2].set_title('Auxiliary Losses',color='white'); axes[1,2].legend(labelcolor='white')
            for ax in axes.flat:
                ax.set_xlabel('Epoch',color='white')
                [t.set_color('white') for t in ax.get_xticklabels()+ax.get_yticklabels()]
            plt.tight_layout()
            cname=os.path.join(VIZ_SAVE_DIR,f"training_curve_ep{epoch:03d}.png")
            fig.savefig(cname,dpi=120,bbox_inches='tight',facecolor=fig.get_facecolor())
            plt.close(fig)
            print(f"  [VIZ] Training curve: {cname}")
        except Exception as e:
            print(f"  [VIZ] Curve failed: {e}")

@torch.no_grad()
def save_embedding_analysis(model, val_loader, epoch, device):
    if EMBED_ANALYSIS_EVERY<=0 or not _HAS_MPL: return
    try:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
    except Exception as e:
        print(f"  [EMBED] skip (sklearn): {e}"); return
    model.eval()
    # v17: track {BG=0, ET_LABEL, CC_LABEL} — three genuinely distinct raw classes.
    # v16 used (0, 1, ET_LABEL) where ET_LABEL was 3, so this was already 3 distinct
    # buckets; but now that ET_LABEL correctly equals 1, reusing literal `1` here would
    # silently collapse two of the three buckets into one (a real new bug this fix
    # avoids) — CC_LABEL is used instead of the old literal `1` to keep three distinct
    # foreground/background buckets for the collapse audit.
    EMBED_LABELS = (0, ET_LABEL, CC_LABEL)
    buckets = {lab: [] for lab in EMBED_LABELS}
    n_seen=0
    for inputs,targets in val_loader:
        inputs=inputs.to(device); targets=targets.to(device)
        captured=[]
        def _hook(m,inp,out): captured.append(out.detach())
        h=model.d1.register_forward_hook(_hook)
        _=model(inputs)
        h.remove()
        if not captured: continue
        d1=captured[0]; B,cd,dd,hh,ww=d1.shape
        for b in range(B):
            t=targets[b]; fl=d1[b].reshape(cd,-1).T
            flat=t.reshape(-1)
            for lab in EMBED_LABELS:
                # v16 BUGFIX: previously lab=0 used (flat>0) which meant the
                # "BG bucket" actually contained ALL FG voxels — naturally that
                # correlated with c1 and ET (they're subsets!) giving cos ≈ 1.0.
                # Now lab=0 correctly samples BACKGROUND voxels.
                m = (flat == lab)
                ix=m.nonzero(as_tuple=False).squeeze(1)
                if ix.numel()==0: continue
                take=min(ix.numel(),EMBED_MAX_VOXELS//6)
                rp=torch.randperm(ix.numel(),device=device)[:take]
                sel=ix[rp]
                buckets[lab].append(fl[sel].cpu().numpy())
        n_seen+=1
        def _npx(bk): return sum(a.shape[0] for a in bk) if bk else 0
        if sum(_npx(buckets[k]) for k in EMBED_LABELS) >= EMBED_MAX_VOXELS:
            break
    names = {EMBED_LABELS[0]:'BG', EMBED_LABELS[1]:f'ET(={ET_LABEL})', EMBED_LABELS[2]:f'CC(={CC_LABEL})'}
    arrs={}
    for k,v in buckets.items():
        if not v: arrs[k]=None
        else: arrs[k]=np.concatenate(v,0)
    have=[k for k in EMBED_LABELS if arrs[k] is not None and len(arrs[k])>2]
    if len(have)<2:
        print(f"  [EMBED] ep{epoch}: insufficient voxels for analysis"); return
    X_list=[]; y_list=[]
    for k in have:
        X_list.append(arrs[k]); y_list.append(np.full(len(arrs[k]),k,dtype=np.int32))
    X=np.concatenate(X_list,0); y=np.concatenate(y_list,0)
    if len(X)>EMBED_MAX_VOXELS:
        ri=np.random.RandomState(42).choice(len(X),EMBED_MAX_VOXELS,replace=False)
        X,y=X[ri],y[ri]
    means={}
    for k in have:
        means[names[k]]=X[y==k].mean(0)
        means[names[k]]=means[names[k]]/(np.linalg.norm(means[names[k]])+1e-8)
    print(f"\n  [EMBED] ep{epoch}  cosine(mean embeddings, decoder d1):")
    keys=list(means.keys())
    for i,a in enumerate(keys):
        row=[]
        for b in keys:
            va,vb=means[a],means[b]
            row.append(float(np.dot(va,vb)/(np.linalg.norm(va)*np.linalg.norm(vb)+1e-8)))
        print(f"      {a:<12}  "+'  '.join(f'{x:+.3f}' for x in row))
    pca=PCA(n_components=2,random_state=42); Z=pca.fit_transform(X)
    try:
        Zt=TSNE(n_components=2,random_state=42,perplexity=min(TSNE_PERPLEXITY,max(5,len(X)//4))).fit_transform(X) if len(X)<4000 else None
    except Exception:
        Zt=None
    os.makedirs(VIZ_SAVE_DIR,exist_ok=True)
    fig,axes=plt.subplots(1,2 if Zt is not None else 1,figsize=(14,6))
    if Zt is None: axes=[axes]
    cmap_pool = ['#888888','#ff6464','#ffd732']
    cmap = {k: cmap_pool[i] for i, k in enumerate(EMBED_LABELS)}
    for ax,ZZ,ttl in zip(axes,[Z]+([Zt] if Zt is not None else []),['PCA','t-SNE']):
        if ZZ is None: continue
        for k in have:
            m=y==k
            ax.scatter(ZZ[m,0],ZZ[m,1],s=3,alpha=0.35,label=names[k],c=cmap[k])
        ax.set_title(ttl); ax.legend(markerscale=2,fontsize=8)
    fig.suptitle(f'Decoder embedding audit  epoch {epoch}  (n={len(X)})',fontsize=12)
    fn=os.path.join(VIZ_SAVE_DIR,f'embed_audit_ep{epoch:03d}.png')
    fig.savefig(fn,dpi=130,bbox_inches='tight'); plt.close(fig)
    print(f"  [EMBED] saved {fn}")

# ══════════════════════════════════════════════════════════════════════════════
#  TTA / DS WEIGHTS
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def predict_tta(model, inputs):
    """
    v16: model output is a tuple (wt_logit, cls_logit). TTA averages BOTH
    components across 4 flip-axes.
    """
    def _flip_out(out, dim):
        # both tensors in the tuple get flipped along the same spatial axis
        if isinstance(out, tuple):
            return (torch.flip(out[0], [dim]), torch.flip(out[1], [dim]))
        return torch.flip(out, [dim])

    outs = [model(inputs)]
    for d in [2, 3, 4]:
        fl = torch.flip(inputs, [d])
        out_flip = model(fl)
        outs.append(_flip_out(out_flip, d))

    if isinstance(outs[0], tuple):
        wt_avg  = torch.stack([o[0] for o in outs]).mean(0)
        cls_avg = torch.stack([o[1] for o in outs]).mean(0)
        return (wt_avg, cls_avg)
    return torch.stack(outs).mean(0)

def get_ds_weights(epoch):
    return (1.,0.15,0.05) if epoch<DS_ANNEALING_EPOCH else (1.,0.05,0.)

# ══════════════════════════════════════════════════════════════════════════════
#  TRAIN EPOCH
# ══════════════════════════════════════════════════════════════════════════════
def train_epoch(model, loader, optimizer, criterion, scaler, device, epoch,
                use_et_branch=False, use_consistency=False, total_epochs=None,
                _gn_ema_state=None):
    """
    v14: single coherent region-based loss, no aux losses, no consistency,
    no ET branch. Keeps adaptive grad-norm spike detection from v13.
    """
    if _gn_ema_state is None:
        _gn_ema_state = {'ema': 1.0}
    gn_ema = _gn_ema_state.get('ema', 1.0)

    model.train()
    totals = defaultdict(float); n_up = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch:3d} [train]")
    optimizer.zero_grad(set_to_none=True)

    for bi, (inputs, targets) in enumerate(pbar):
        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        try:
            with autocast(device_type=device.type):
                outputs, _ = model(inputs, lbl=targets)   # list of DS logits
                loss = criterion(outputs, targets) / ACCUM_STEPS

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            if (bi + 1) % ACCUM_STEPS == 0:
                scaler.unscale_(optimizer)
                gn = sum(p.grad.data.norm(2).item() ** 2
                         for p in model.parameters() if p.grad is not None) ** 0.5
                if math.isfinite(gn):
                    gn_ema = GRAD_NORM_EMA_ALPHA * gn_ema + (1 - GRAD_NORM_EMA_ALPHA) * gn
                spike = (not math.isfinite(gn)) or (gn > GRAD_NORM_SPIKE_MULT * gn_ema and gn > GRAD_CLIP)
                if spike:
                    print(f"\n  [GRAD-GUARD] ep{epoch} bi={bi}: "
                          f"gn={'INF' if not math.isfinite(gn) else f'{gn:.2f}'} "
                          f"(ema={gn_ema:.2f}) — skip")
                    scaler.update(); optimizer.zero_grad(set_to_none=True)
                    totals['gn'] += min(gn_ema * 2, 5.0)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    scaler.step(optimizer); scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    totals['gn'] += gn
                totals['seg'] += float(loss.item()) * ACCUM_STEPS
                n_up += 1
                pbar.set_postfix(loss=f'{float(loss.item())*ACCUM_STEPS:.3f}',
                                 gn=f'{gn:.2f}' if math.isfinite(gn) else 'INF',
                                 ema=f'{gn_ema:.2f}')
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); gc.collect()
            optimizer.zero_grad(set_to_none=True)
            print(f"  [OOM] ep{epoch} bi={bi} skipped")

    _gn_ema_state['ema'] = gn_ema
    n = max(1, n_up)
    out = {k: v / n for k, v in totals.items()}
    out.update({'meta': 0., 'supcon': 0., 'topo': 0., 'ent': 0.,
                'struct': 0., 'frag': 0., 'et_b': -1., 'consist': -1.,
                'dis': -1., 'aux_scale_ep': 0., 'gn_ema': gn_ema})
    return out

# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def validate_hd95(model, val_files, device, n=HD95_EVAL_N_CASES, epoch=0):
    model.eval()
    print(f"\n  [HD95 ep={epoch}] sliding-window {min(n,len(val_files))} vols…")
    res=defaultdict(list)
    for path in val_files[:n]:
        try:
            raw=torch.load(path,map_location='cpu',weights_only=False)
            img=raw['image'].float(); gt=raw['label'].long().numpy(); del raw; gc.collect()
            pm=sliding_window_inference(model,nnunet_normalization(img),device=device)
            # v16: pm is (NUM_CLASSES, D, H, W) softmax-gated probabilities; argmax directly
            pred = torch.argmax(pm, dim=0).numpy()
            for cls in range(1,NUM_CLASSES):
                pb=(pred==cls); gb=(gt==cls)
                # v15 fix: skip cases with NO ground-truth voxels for this class —
                # otherwise the (0 + ε)/(0 + ε) = 1 artifact inflates the mean
                # to e.g. 0.40 when reality is "GT was empty for most cases".
                if not gb.any():
                    continue
                inter=(pb&gb).sum(); union=pb.sum()+gb.sum()
                res[f'c{cls}_dice'].append(float((2*inter+1e-5)/(union+1e-5)))
                hd=compute_hd95(pb,gb)
                if not np.isnan(hd): res[f'c{cls}_hd95'].append(hd)
            pbwt=(pred>0); gbwt=(gt>0)
            if gbwt.any():
                inter=(pbwt&gbwt).sum(); union=pbwt.sum()+gbwt.sum()
                res['wt_dice'].append(float((2*inter+1e-5)/(union+1e-5)))
                hd=compute_hd95(pbwt,gbwt)
                if not np.isnan(hd): res['wt_hd95'].append(hd)
        except Exception as e: print(f"  [HD95] {os.path.basename(path)}: {e}")
    summ={k:float(np.mean(v)) for k,v in res.items() if v}
    print(f"  [HD95] WT Dice={summ.get('wt_dice',-1):.4f}  HD95={summ.get('wt_hd95',-1):.1f}mm")
    # v17: official BraTS-PEDs 2025 class names (v15's names here were wrong, see V17-1)
    for cn,ln in [('c1','ET'),('c2','NET'),('c3','CC'),('c4','ED')]:
        n_eval = len(res.get(f'{cn}_dice', []))
        print(f"  [HD95] {cn}/{ln} Dice={summ.get(f'{cn}_dice',-1):.4f}  "
              f"HD95={summ.get(f'{cn}_hd95',-1):.1f}mm  (n_eval={n_eval})")
    return summ

# ══════════════════════════════════════════════════════════════════════════════
#  PATCH-BASED VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def validate(model, loader, criterion, device, use_tta=False):
    model.eval()
    tot_loss=0.; raw_cd=defaultdict(list); post_cd=defaultdict(list)
    raw_lm=[]; post_lm=[]; raw_md=[]; post_md=[]
    for inputs,targets in tqdm(loader,desc="             [val] ",leave=False):
        inputs=inputs.to(device,non_blocking=True); targets=targets.to(device,non_blocking=True)
        with autocast(device_type=device.type):
            out=predict_tta(model,inputs) if use_tta else model(inputs)
            loss=criterion(out,targets)
        tot_loss+=loss.item()
        md,cd,lm=calculate_metrics(out,targets,use_sigmoid=model.use_sigmoid)
        raw_md.append(md)
        for k,v in cd.items():
            if v>-0.5: raw_cd[k].append(v)
        raw_lm.append(lm)
        cleaned,fp_stats=postprocess(out,model.use_sigmoid)
        for b in range(inputs.shape[0]):
            hard_negative_miner.update(inputs[b].cpu(),targets[b].cpu(),sum(fp_stats[b].values()))
        md_p,cd_p,lm_p=calculate_metrics(cleaned,targets,already_argmaxed=True,use_sigmoid=model.use_sigmoid)
        post_md.append(md_p)
        for k,v in cd_p.items():
            if v>-0.5: post_cd[k].append(v)
        post_lm.append(lm_p)

    def avg(d):
        return {k:float(np.mean(v)) if v else -1. for k,v in d.items()}
    def avg_lm(lst):
        if not lst: return {}
        out={}
        for k in lst[0]:
            vals=[x[k] for x in lst if x.get(k,-9)>-0.5]
            out[k]=float(np.mean(vals)) if vals else -1.
        return out
    L=len(loader) or 1
    return ({'loss':tot_loss/L,'dice':float(np.mean(raw_md)) if raw_md else 0.,
             'class_dice':avg(raw_cd),'lesion':avg_lm(raw_lm)},
            {'loss':tot_loss/L,'dice':float(np.mean(post_md)) if post_md else 0.,
             'class_dice':avg(post_cd),'lesion':avg_lm(post_lm)})

# ══════════════════════════════════════════════════════════════════════════════
#  RICH LOGGING
# ══════════════════════════════════════════════════════════════════════════════
_TR=lambda c,p: (' ' if p is None else ('→' if abs(c-p)<0.002 else ('↑' if c>p else '↓')))

def log_epoch(epoch, tr, raw, post, prev_raw, prev_post, lr, c4h, c1h, bdiv, aux_scale, hd95=None):
    SEP='─'*100
    cd=lambda m,k: m['class_dice'].get(k,-1.); lm=lambda m,k: m['lesion'].get(k,-1.)
    def fmt(v): return f"{v:.4f}" if v>=-0.5 else "  N/A"
    gn=tr.get('gn',0); gn_ema=tr.get('gn_ema',0)
    print(f"\n{SEP}")
    print(f"  EPOCH {epoch:3d}  │  SegLoss={tr.get('seg',0):.4f}  │  LR={lr:.7f}  │  "
          f"GradNorm(mean)={gn:.3f}  GN_EMA={gn_ema:.3f}  │  AuxScale={aux_scale:.2f}")
    print(f"  Aux meta={tr.get('meta',0):.4f}  SupCon={tr.get('supcon',0):.4f}  "
          f"topo={tr.get('topo',0):.5f}  struct_et={tr.get('struct',0):.5f}  "
          f"frag_et={tr.get('frag',0):.5f}  ent={tr.get('ent',0):.4f}  BankDiv={bdiv:.3f}")
    def _fa(k,nd=4):
        v=tr.get(k,0.)
        return f"{v:.{nd}f}" if v>=-0.5 else "  N/A (ablated/off)"
    print(f"  ETBranch={_fa('et_b')}  Consist={_fa('consist',5)}  ETdis={_fa('dis',5)}")
    print(f"  HNM: neg={len(hard_negative_miner.neg_patches)}  c1={len(hard_negative_miner.c1_patches)}  "
          f"c3={len(hard_negative_miner.c3_patches)}  c4={len(hard_negative_miner.c4_patches)}")
    print(SEP)
    if c4h:  # v17: field name is legacy — actually tracks CC_LABEL sampling hits now
        h=np.array(c4h); pct=(h<MIN_CLASS_VOXELS_C4).mean()*100
        print(f"  [CC audit] N={len(h)}  mean={h.mean():.0f}  med={np.median(h):.0f}  p10={np.percentile(h,10):.0f}  below_floor={pct:.0f}%")
    if c1h:  # v17: field name is legacy — actually tracks ET_LABEL sampling hits now
        h1=np.array(c1h); print(f"  [ET audit] N={len(h1)}  mean={h1.mean():.0f}  med={np.median(h1):.0f}")
    pp=prev_raw
    print(f"  ── RAW {'─'*80}")
    print(f"    WT    Dice={fmt(cd(raw,'WT'))}  Recall={fmt(cd(raw,'WT_recall'))}  Prec={fmt(cd(raw,'WT_precision'))}  {_TR(cd(raw,'WT'),cd(pp,'WT') if pp else None)}")
    print(f"    TC    Dice={fmt(cd(raw,'TC'))}  Recall={fmt(cd(raw,'TC_recall'))}  Prec={fmt(cd(raw,'TC_precision'))}")
    print(f"    c1/ET    Dice={fmt(cd(raw,'c1'))}  Rec={fmt(cd(raw,'c1_recall'))}  Prec={fmt(cd(raw,'c1_precision'))}  {_TR(cd(raw,'c1'),cd(pp,'c1') if pp else None)}")
    print(f"    c2/NET   Dice={fmt(cd(raw,'c2'))}  Rec={fmt(cd(raw,'c2_recall'))}")
    print(f"    c3/CC    Dice={fmt(cd(raw,'c3'))}  Rec={fmt(cd(raw,'c3_recall'))}  Brier={lm(raw,'c3_brier'):.4f}  ECE={lm(raw,'c3_ece'):.4f}")
    c4d=cd(raw,'c4')
    print(f"    c4/ED    Dice={fmt(c4d)}  Rec={fmt(cd(raw,'c4_recall'))}  Brier={lm(raw,'c4_brier'):.4f}  ECE={lm(raw,'c4_ece'):.4f}")
    em=lm(raw,'c4_entropy_mean'); uf=lm(raw,'c4_unc_frac')
    if em>=0: print(f"    c4-Confidence H={em:.4f}  unc_frac={uf:.3f}")
    print(f"    FP/case={lm(raw,'fp_components'):.2f}  LesionRec={lm(raw,'lesion_recall'):.3f}  NSD={lm(raw,'wt_nsd'):.3f}")
    print(f"    SizeDice small={lm(raw,'dice_small'):.3f}  med={lm(raw,'dice_med'):.3f}  large={lm(raw,'dice_large'):.3f}")
    cs=combined_score(post['class_dice']); fok=floor_ok(post['class_dice']); pp2=prev_post
    print(f"  ── POST {'─'*80}")
    print(f"    WT    Dice={fmt(cd(post,'WT'))}  Recall={fmt(cd(post,'WT_recall'))}  Prec={fmt(cd(post,'WT_precision'))}  {_TR(cd(post,'WT'),cd(pp2,'WT') if pp2 else None)}")
    print(f"    TC    Dice={fmt(cd(post,'TC'))}  Rec={fmt(cd(post,'TC_recall'))}  Prec={fmt(cd(post,'TC_precision'))}")
    print(f"    c1/ET={fmt(cd(post,'c1'))}  c2/NET={fmt(cd(post,'c2'))}  c3/CC={fmt(cd(post,'c3'))}  c4/ED={fmt(cd(post,'c4'))}")
    print(f"    CombScore={cs:.4f}  Floor={'✓' if fok else '✗'}  FP/case={lm(post,'fp_components'):.2f}  LesionRec={lm(post,'lesion_recall'):.3f}  NSD={lm(post,'wt_nsd'):.3f}")
    if hd95:
        print(f"  ── HD95 (full-volume) {'─'*70}")
        print(f"    WT  HD95={hd95.get('wt_hd95',-1):.1f}mm  Dice={hd95.get('wt_dice',-1):.4f}")
        for cn,ln in [('c1','ET'),('c2','NET'),('c3','CC'),('c4','ED')]:
            print(f"    {cn}/{ln}  HD95={hd95.get(f'{cn}_hd95',-1):.1f}mm  Dice={hd95.get(f'{cn}_dice',-1):.4f}")
    print(SEP)

def log_trend(epoch, history):
    iv=2 if MINI_MODE else 5
    if not history or epoch%iv!=0: return
    n=min(5,len(history))
    print(f"\n  ══ TREND (last {n}) ══════════════════════════════════════════════════════════")
    print(f"  {'Ep':>4}  {'SegL':>7}  {'RWT':>6}  {'PWT':>6}  {'WTRec':>6}  {'c1':>6}  {'c3/ET':>6}  {'c4':>6}  {'Score':>6}  {'NSD':>5}  {'ET_b':>6}  {'GN_EMA':>6}")
    for h in history[-n:]:
        def fv(v): return f"{v:6.3f}" if v>=-0.5 else "  N/A"
        def fe(v): return f"{v:6.4f}" if v is not None and v>=-0.5 else "   N/A"
        print(f"  {h['epoch']:>4}  {h['seg_loss']:>7.4f}  {fv(h['raw_wt'])}  {fv(h['post_wt'])}  "
              f"{fv(h['wt_recall'])}  {fv(h['c1_dice'])}  {fv(h['c3_dice'])}  {fv(h['c4_dice'])}  "
              f"{h['score']:>6.3f}  {fv(h.get('wt_nsd',-1))}  {fe(h.get('et_b_loss',-1)):>6}  "
              f"{h.get('gn_ema',0):>6.3f}")
    print()

# ══════════════════════════════════════════════════════════════════════════════
#  CHECKPOINT I/O
# ══════════════════════════════════════════════════════════════════════════════
def _safe_save(obj, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fd,tmp=_tempfile.mkstemp(dir=os.path.dirname(path) or '.',suffix='.tmp')
    os.close(fd)
    try: torch.save(obj,tmp); os.replace(tmp,path)
    except: os.path.exists(tmp) and os.remove(tmp); raise

def save_checkpoint(path, model, opt, sched, scaler, epoch, best_score,
                    best_pd, best_wt, best_tc, best_prec, pat, plt_cnt, prw,
                    history, flags, gn_ema_state=None):
    p={'epoch':epoch,'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),
       'scheduler_state_dict':sched.state_dict(),'scaler_state_dict':scaler.state_dict(),
       'best_combined_score':best_score,'best_post_dice':best_pd,'best_wt_post':best_wt,
       'best_tc_post':best_tc,'best_prec':best_prec,'patience':pat,'plateau_count':plt_cnt,
       'prev_raw_wt':prw,'history':history,'hnm_state':hard_negative_miner.state_dict(),
       'flags':flags,'gn_ema_state':gn_ema_state or {'ema':2.0}}
    try:
        _safe_save(p,path); sz=os.path.getsize(path)/1e6
        print(f"  [ckpt-local] ep={epoch}  {sz:.1f} MB")
        try: os.makedirs(os.path.dirname(DRIVE_CKPT_PATH),exist_ok=True); _shutil.copy2(path,DRIVE_CKPT_PATH); print("  [ckpt-drive] ✓")
        except Exception as e: print(f"  [WARN] drive: {e}")
    except Exception as e: print(f"  [ERROR] ckpt: {e}")

def load_checkpoint(path, model, opt, sched, scaler, device):
    print(f"\n  ══ LOADING {os.path.getsize(path)/1e6:.1f} MB ══")
    ck=torch.load(path,map_location='cpu',weights_only=False)

    # v14: load with strict=False so v13 checkpoints (different head shapes)
    # don't crash — but warn loudly.
    msd = ck.get('model_state_dict', ck.get('model', {}))
    miss, unexp = model.load_state_dict(msd, strict=False); model.to(device)
    if miss or unexp:
        print(f"  [WARN] state_dict mismatch — missing={len(miss)} unexpected={len(unexp)} "
              f"(safe for v13→v14 transition; new heads start fresh)")

    # Try to load opt/sched/scaler; if any fail (e.g. v13 param layout), reset.
    try:
        opt.load_state_dict(ck['optimizer_state_dict'])
        for st in opt.state.values():
            for k,v in st.items():
                if isinstance(v,torch.Tensor): st[k]=v.to(device)
    except Exception as e:
        print(f"  [WARN] optimizer state incompatible: {e} — fresh optimizer state")
    try:
        sched.load_state_dict(ck['scheduler_state_dict'])
    except Exception as e:
        print(f"  [WARN] scheduler state incompatible: {e}")
    try:
        scaler.load_state_dict(ck['scaler_state_dict'])
    except Exception:
        pass
    try:
        hard_negative_miner.load_state_dict(ck.get('hnm_state',{}))
    except Exception:
        pass

    se = ck.get('epoch', 0)
    gn_ema_state = ck.get('gn_ema_state', {'ema': 1.0})
    print(f"  Resumed ep={se}  Best={ck.get('best_combined_score',0.):.4f}  "
          f"GN_EMA={gn_ema_state.get('ema',1.0):.3f}")
    defaults = dict(best_combined_score=0., best_post_dice=0., best_wt_post=0.,
                    best_tc_post=0., best_prec=0., patience=0, plateau_count=0,
                    prev_raw_wt=0., history=[])
    state_out = {k: ck.get(k, defaults[k]) for k in defaults}
    return se+1, state_out, gn_ema_state

# ══════════════════════════════════════════════════════════════════════════════
#  EXPERIMENT HARNESS
# ══════════════════════════════════════════════════════════════════════════════
def _variant(name, flags, train_f, val_f, n_ep):
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    hard_negative_miner.reset()
    tds=ImprovedBraTSDataset(train_f,PATCH_SIZE,MINI_PATCHES_TRAIN,True,MINI_CACHE_GB)
    vds=ImprovedBraTSDataset(val_f,  PATCH_SIZE,MINI_PATCHES_VAL,  False,min(3.,MINI_CACHE_GB))
    tld=DataLoader(tds,batch_size=BATCH_SIZE,shuffle=True, num_workers=0,drop_last=True)
    vld=DataLoader(vds,batch_size=BATCH_SIZE,shuffle=False,num_workers=0)
    model=UNet3D(f=MINI_INIT_FILTERS,use_sigmoid=flags['sig'],use_et_branch=flags['etb']).to(DEVICE)
    crit =SegLoss(flags['sig']).to(DEVICE)
    _aux_ids_v = set()
    for mod in [model.proto, model.et_branch, model.cascade_head]:
        if mod is not None:
            _aux_ids_v.update(id(p) for p in mod.parameters())
    _main_p_v = [p for p in model.parameters() if p.requires_grad and id(p) not in _aux_ids_v]
    _aux_p_v  = [p for p in model.parameters() if p.requires_grad and id(p) in _aux_ids_v]
    opt  =optim.AdamW([
        {'params': _main_p_v, 'lr': INITIAL_LR},
        {'params': _aux_p_v,  'lr': INITIAL_LR * AUX_LR_SCALE, 'name': 'aux'}
    ], weight_decay=WEIGHT_DECAY)
    wm_ep=min(MINI_WARMUP_EPOCHS, n_ep//3)
    def lrf(ep): return (ep+1)/wm_ep if ep<wm_ep else 0.5*(1+np.cos(np.pi*(ep-wm_ep)/max(1,n_ep-wm_ep)))
    sched=optim.lr_scheduler.LambdaLR(opt,lrf); scaler=GradScaler()
    best=0.; c3f=0.; gn_ema_state={'ema':2.0}
    for epoch in range(1,n_ep+1):
        stg=get_training_stage(epoch,n_ep)
        tds.set_epoch(epoch,curriculum=flags['cur'],training_stage=stg)
        if hasattr(model,'training_stage'): model.training_stage=stg
        tr=train_epoch(model,tld,opt,crit,scaler,DEVICE,epoch,flags['etb'],flags['con'],
                       total_epochs=n_ep,_gn_ema_state=gn_ema_state)
        _,post=validate(model,vld,crit,DEVICE); sched.step()
        sc=combined_score(post['class_dice']); c3=post['class_dice'].get('c3',-1.)
        if sc>best: best=sc
        c3f=c3
        cd=post['class_dice']
        c3_disp  = f"{c3:.4f}"        if c3>-0.5    else "  N/A"
        etb_disp = f"{tr['et_b']:.4f}" if tr.get('et_b',-1.)>=-0.5 else " N/A(off)"
        con_disp = f"{tr['consist']:.5f}" if tr.get('consist',-1.)>=-0.5 else "N/A(off)"
        print(f"    [{name}] ep{epoch}  SegL={tr.get('seg',0):.3f}  "
              f"WT={cd.get('WT',-1):.3f}  c1={cd.get('c1',-1):.3f}  "
              f"c3/ET={c3_disp}  Score={sc:.3f}  "
              f"│ ETbranch={etb_disp}  Consist={con_disp}  GN_EMA={tr.get('gn_ema',0):.2f}")
    del model,crit,opt,sched,scaler,tds,vds,tld,vld; gc.collect(); torch.cuda.empty_cache()
    return best, c3f

EXP_STATE_PATH       = "/content/exp_state_v13.json"
EXP_STATE_PATH_DRIVE = "/content/drive/MyDrive/exp_state_v13.json"

def _exp_save(state: dict):
    try:
        fd,tmp=_tempfile.mkstemp(dir=os.path.dirname(EXP_STATE_PATH) or '.',suffix='.tmp')
        os.close(fd)
        with open(tmp,'w') as f: _json.dump(state,f,indent=2)
        os.replace(tmp,EXP_STATE_PATH)
        try: _shutil.copy2(EXP_STATE_PATH,EXP_STATE_PATH_DRIVE)
        except Exception: pass
    except Exception as e: print(f"  [EXP-STATE] save failed: {e}")

def _exp_load() -> dict:
    for p in [EXP_STATE_PATH, EXP_STATE_PATH_DRIVE]:
        if os.path.exists(p) and os.path.getsize(p)>10:
            try:
                with open(p) as f: st=_json.load(f)
                print(f"  [EXP-RESUME] loaded from {p}")
                return st
            except Exception: pass
    return {}

def run_experiment(train_f, val_f):
    import copy as _copy
    print("\n"+"═"*80)
    print("  [V13] Resumable Feature-Addition Experiment")
    print("═"*80)

    BASE = {'sig':False,'etb':False,'con':False,'cur':False}
    p1_done = [
        {'name':'baseline',  'flags':{**BASE},                  'best':0.6962,'c3':0.0132},
        {'name':'sigmoid',   'flags':{**BASE,'sig':True},        'best':0.5519,'c3':0.0000},
        {'name':'et_branch', 'flags':{**BASE,'etb':True},        'best':0.6572,'c3':0.0464},
    ]

    state = _exp_load()
    p1_res  = state.get('p1_res',  _copy.deepcopy(p1_done))
    p2_res  = state.get('p2_res',  [])
    p3_res  = state.get('p3_res',  None)
    done_names = {r['name'] for r in p1_res}

    base_s = p1_done[0]['best']
    print(f"\n  ── PHASE 1 results ──")
    for r in p1_done:
        print(f"  {r['name']:<20}  {r['best']:>6.4f}  c3={r['c3']:>6.4f}  ✓ preloaded")

    p1_remaining = [
        ("consistency", {**BASE,'con':True}),
        ("curriculum",  {**BASE,'cur':True}),
    ]
    for nm, fl in p1_remaining:
        if nm in done_names:
            r=[x for x in p1_res if x['name']==nm][0]
            print(f"  {nm:<20}  {r['best']:>6.4f}  c3={r['c3']:>6.4f}  ✓ already done")
            continue
        print(f"\n  ▶ Running P1: {nm}")
        best,c3=_variant(nm,fl,train_f,val_f,EXP_PHASE1_EPOCHS)
        entry={'name':nm,'flags':fl,'best':best,'c3':c3}
        p1_res.append(entry); done_names.add(nm)
        print(f"  ✓ {nm}  Score={best:.4f}  c3={c3:.4f}")
        _exp_save({'p1_res':p1_res,'p2_res':p2_res,'p3_res':p3_res})

    singles = sorted([r for r in p1_res if r['name']!='baseline'], key=lambda x:x['best'], reverse=True)
    t2 = singles[:2]
    t2_fl = {**BASE}
    for r in t2:
        for k,v in r['flags'].items():
            if v: t2_fl[k]=True
    combo_name = f"top2_{t2[0]['name']}+{t2[1]['name']}"
    p2_variants = [(combo_name, t2_fl), ("all4", {'sig':True,'etb':True,'con':True,'cur':True})]
    done_p2 = {r['name'] for r in p2_res}
    for nm, fl in p2_variants:
        if nm in done_p2:
            r=[x for x in p2_res if x['name']==nm][0]
            print(f"  ✓ {nm:<35}  Score={r['best']:.4f}  (already done)")
            continue
        best,c3=_variant(nm,fl,train_f,val_f,EXP_PHASE2_EPOCHS)
        entry={'name':nm,'flags':fl,'best':best,'c3':c3}
        p2_res.append(entry); done_p2.add(nm)
        _exp_save({'p1_res':p1_res,'p2_res':p2_res,'p3_res':p3_res})

    all_heads_flags = {'sig':True,'etb':True,'con':True,'cur':True}
    if p3_res is None:
        best_v,c3_v=_variant("all_heads_true",all_heads_flags,train_f,val_f,EXP_PHASE3_EPOCHS)
        p3_res={'name':'all_heads_true','flags':all_heads_flags,'best':best_v,'c3':c3_v}
        _exp_save({'p1_res':p1_res,'p2_res':p2_res,'p3_res':p3_res})

    all_r = p1_res + p2_res + [p3_res]
    winner = max(all_r, key=lambda x:x['best'])
    print(f"\n  ★ Winner: {winner['name']}  Score={winner['best']:.4f}  c3/ET={winner['c3']:.4f}")
    return winner['flags']

# ══════════════════════════════════════════════════════════════════════════════
#  PROB MAP SAVING
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def save_prob_maps(model, val_files, epoch, device, n=PROB_MAP_NUM_CASES):
    os.makedirs(PROB_MAP_SAVE_DIR,exist_ok=True); model.eval()
    for path in val_files[:n]:
        try:
            raw=torch.load(path,map_location='cpu',weights_only=False)
            img=raw['image'].float(); lbl=raw['label'].long(); del raw; gc.collect()
            img=nnunet_normalization(img); D,H,W=lbl.shape; pd,ph,pw=PATCH_SIZE
            d0,h0,w0=max(0,(D-pd)//2),max(0,(H-ph)//2),max(0,(W-pw)//2)
            ip=img[:,d0:d0+pd,h0:h0+ph,w0:w0+pw].unsqueeze(0).to(device)
            lp=lbl[d0:d0+pd,h0:h0+ph,w0:w0+pw].numpy()
            probs=logits_to_probs(model(ip),model.use_sigmoid)[0].cpu().numpy().astype(np.float32)
            cn=os.path.splitext(os.path.basename(path))[0]
            np.save(os.path.join(PROB_MAP_SAVE_DIR,f"ep{epoch:03d}_{cn}_probs.npy"),probs)
            np.save(os.path.join(PROB_MAP_SAVE_DIR,f"ep{epoch:03d}_{cn}_gt.npy"),lp)
        except Exception as e: print(f"  [ProbMap] {e}")

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════
def run_training(train_f, val_f, flags=None):
    global USE_SIGMOID_HEADS,USE_ET_BRANCH,USE_CONSISTENCY,USE_ET_CURRICULUM
    if flags:
        USE_SIGMOID_HEADS=flags.get('sig',USE_SIGMOID_HEADS)
        USE_ET_BRANCH    =flags.get('etb',USE_ET_BRANCH)
        USE_CONSISTENCY  =flags.get('con',USE_CONSISTENCY)
        USE_ET_CURRICULUM=flags.get('cur',USE_ET_CURRICULUM)

    print(f"\n  Flags: sigmoid={USE_SIGMOID_HEADS}  et_branch={USE_ET_BRANCH}  "
          f"consistency={USE_CONSISTENCY}  curriculum={USE_ET_CURRICULUM}")
    print(f"  v13 hyperparams: GRAD_CLIP={GRAD_CLIP}  STAGE1_C3_MUL={STAGE1_C3_SAMPLE_MUL}  "
          f"ET_CURR_START={ET_CURRICULUM_START}  FOCAL_GAMMA={FOCAL_GAMMA}  "
          f"STAGE1_EPOCHS={STAGE1_EPOCHS}  WARMUP={WARMUP_EPOCHS}")
    print("  [Train Dataset]")
    tds=ImprovedBraTSDataset(train_f,PATCH_SIZE,PATCHES_PER_SCAN_TRAIN,True,CACHE_SIZE_GB)
    print("  [Val Dataset]")
    vds=ImprovedBraTSDataset(val_f,  PATCH_SIZE,PATCHES_PER_SCAN_VAL,  False,min(4.,CACHE_SIZE_GB))

    def mk_loader(ds,sh,dl=False):
        # v17: persistent_workers=True + pin_memory=True (V17-5). v16 left
        # persistent_workers unset (defaults False) with a forced 'spawn' multiprocessing
        # start method, so every `for batch in loader` in train_epoch/validate tore down
        # and respawned the worker process — discarding the in-worker LRU scan cache and
        # forcing a cold Drive-FUSE read storm every single epoch. With persistent_workers
        # the worker (and its cache) survives for the lifetime of this DataLoader object,
        # which is itself created once per run_training() call, outside the epoch loop.
        # pin_memory=True now actually matches the non_blocking=True .to(device) calls
        # already used in train_epoch/validate (previously a no-op mismatch).
        kw=dict(batch_size=BATCH_SIZE,shuffle=sh,num_workers=0,pin_memory=True,drop_last=dl)
        if NUM_WORKERS>0:
            try:
                ld=DataLoader(ds,**{**kw,'num_workers':NUM_WORKERS,'persistent_workers':True})
                next(iter(ld))
                print(f"  DataLoader workers={NUM_WORKERS} persistent=True ✓"); return ld
            except: print("  DataLoader fallback workers=0")
        print("  DataLoader: num_workers=0"); return DataLoader(ds,**kw)

    tld=mk_loader(tds,True,True); vld=mk_loader(vds,False)
    print(f"\n  Train={len(tld)} batches  Val={len(vld)} batches")
    model=UNet3D(f=INIT_FILTERS,use_sigmoid=USE_SIGMOID_HEADS,use_et_branch=USE_ET_BRANCH).to(DEVICE)
    print(f"  Params: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")

    _aux_ids = set()
    for mod in [model.proto, model.et_branch, model.cascade_head]:
        if mod is not None:
            _aux_ids.update(id(p) for p in mod.parameters())
    _main_params = [p for p in model.parameters() if p.requires_grad and id(p) not in _aux_ids]
    _aux_params  = [p for p in model.parameters() if p.requires_grad and id(p) in _aux_ids]
    opt=optim.AdamW([
        {'params': _main_params, 'lr': INITIAL_LR},
        {'params': _aux_params,  'lr': INITIAL_LR * AUX_LR_SCALE, 'name': 'aux'}
    ], weight_decay=WEIGHT_DECAY)

    def lrf(ep): return (ep+1)/WARMUP_EPOCHS if ep<WARMUP_EPOCHS else \
        0.5*(1+np.cos(np.pi*(ep-WARMUP_EPOCHS)/max(1,EPOCHS-WARMUP_EPOCHS)))
    sched=optim.lr_scheduler.LambdaLR(opt,lrf)
    crit=SegLoss(USE_SIGMOID_HEADS).to(DEVICE); scaler=GradScaler()
    start=1; best_score=0.; best_pd=0.; best_wt=0.; best_tc=0.; best_prec=0.
    pat=0; plt_cnt=0; prw=0.; prev_raw=None; prev_post=None; history=[]; last_hd95=None
    gn_ema_state={'ema': 2.0}   # [V13-2] persists across epochs
    flags_cur={'sig':USE_SIGMOID_HEADS,'etb':USE_ET_BRANCH,'con':USE_CONSISTENCY,
               'cur':USE_ET_CURRICULUM,'cascade':USE_CASCADE_REFINE,'two_stage':USE_TWO_STAGE_SCHED}

    if RESUME_FROM_CHECKPOINT:
        start,st,gn_ema_state=load_checkpoint(RESUME_CHECKPOINT_PATH,model,opt,sched,scaler,DEVICE)
        best_score=st['best_combined_score']; best_pd=st['best_post_dice']
        best_wt=st['best_wt_post']; best_tc=st['best_tc_post']; best_prec=st['best_prec']
        pat=st['patience']; plt_cnt=st['plateau_count']; prw=st['prev_raw_wt']; history=st['history']

    print(f"\n  Start ep={start}→{EPOCHS}  │  v18 DUAL-HEAD CASCADED (memory/throughput fix)  │  "
          f"CombScore=0.2·WT+0.2·TC+0.2·c3(CC)+0.15·c1(ET)+0.10·c2(NET)+0.15·c4(ED)")
    print(f"  BATCH_SIZE={BATCH_SIZE}  ACCUM_STEPS={ACCUM_STEPS}  (effective batch={BATCH_SIZE*ACCUM_STEPS}) — "
          f"reverted from v17's 7/7 after 126/126 batches OOM'd in the v17 Colab run (see V18-1)")
    print(f"  Heads: WT (1-ch sigmoid) + CLS (5-ch softmax) with separate refinement")
    print(f"  Floor: WT_recall≥{MIN_WT_RECALL_TO_SAVE}  AND  c1/c2/c3 Dice>0 when present  │  "
          f"ET_LABEL={ET_LABEL}  NET_LABEL={NET_LABEL}  CC_LABEL={CC_LABEL}  ED_LABEL={ED_LABEL}  TC_LABELS={TC_LABELS}")
    print(f"  CE class weights: {CLS_CE_WEIGHTS}  │  WT_W={WT_LOSS_WEIGHT}  CLS_W={CLS_LOSS_WEIGHT}")

    for epoch in range(start,EPOCHS+1):
        stg=get_training_stage(epoch,EPOCHS)
        tds.set_epoch(epoch,curriculum=USE_ET_CURRICULUM,training_stage=stg)
        if hasattr(model,'training_stage'): model.training_stage=stg
        aux_scale=min(1.,(epoch-1)/max(1,AUX_WARMUP_EPOCHS))

        tr=train_epoch(model,tld,opt,crit,scaler,DEVICE,epoch,USE_ET_BRANCH,USE_CONSISTENCY,
                       total_epochs=EPOCHS,_gn_ema_state=gn_ema_state)
        raw_m,post_m=validate(model,vld,crit,DEVICE,use_tta=USE_TTA and epoch>TTA_START)
        sched.step(); lr=opt.param_groups[0]['lr']

        hd95_sum=None
        if epoch%HD95_EVAL_INTERVAL==0 or epoch==1:
            hd95_sum=validate_hd95(model,val_f,DEVICE,epoch=epoch); last_hd95=hd95_sum

        bdiv=model.proto.bank.diversity(); c4h,c1h=tds.get_histograms()
        log_epoch(epoch,tr,raw_m,post_m,prev_raw,prev_post,lr,c4h,c1h,bdiv,aux_scale,hd95_sum)

        rw =raw_m['class_dice'].get('WT',-1.); pw=post_m['class_dice'].get('WT',-1.)
        pt =post_m['class_dice'].get('TC',-1.); pwr=post_m['class_dice'].get('WT_recall',-1.)
        pwpr=post_m['class_dice'].get('WT_precision',-1.); pc1=post_m['class_dice'].get('c1',-1.)
        pc1r=post_m['class_dice'].get('c1_recall',-1.);    pc3=post_m['class_dice'].get('c3',-1.)
        pc4=post_m['class_dice'].get('c4',-1.);            pc4r=post_m['class_dice'].get('c4_recall',-1.)
        fpc=post_m['lesion'].get('fp_components',0.);      lr2=post_m['lesion'].get('lesion_recall',0.)
        nsd=post_m['lesion'].get('wt_nsd',-1.);            c4e=raw_m['lesion'].get('c4_entropy_mean',-1.)
        cs=combined_score(post_m['class_dice']); fok=floor_ok(post_m['class_dice'])

        history.append({'epoch':epoch,'seg_loss':tr.get('seg',0),'raw_wt':rw,'post_wt':pw,
                        'wt_recall':pwr,'c1_dice':pc1,'c1_recall':pc1r,'c3_dice':pc3,'c4_dice':pc4,
                        'score':cs,'fp_per_case':fpc,'lesion_recall':lr2,'wt_nsd':nsd,'c4_entropy':c4e,
                        'grad_norm':tr.get('gn',0),'gn_ema':tr.get('gn_ema',0),
                        'et_b_loss':tr.get('et_b',-1.),'consist_loss':tr.get('consist',-1.),
                        'bank_div':bdiv,
                        'hd95_wt':last_hd95.get('wt_hd95',-1) if last_hd95 else -1})
        log_trend(epoch,history)

        if max(0.,rw)>prw+LR_PLATEAU_MIN_DELTA: prw=max(0.,rw); plt_cnt=0
        else:
            plt_cnt+=1
            if plt_cnt>=LR_PLATEAU_THRESHOLD:
                for g in opt.param_groups:
                    if g.get('name') != 'aux':
                        old=g['lr']; g['lr']*=LR_REDUCTION_FACTOR
                        print(f"  [LR plateau {old:.7f}→{g['lr']:.7f}]")
                plt_cnt=0
        if max(0.,pwpr)>best_prec: best_prec=max(0.,pwpr); print(f"  New best WT prec: {best_prec:.4f}")

        if fok and cs>best_score:
            best_score=cs; best_pd=post_m['dice']; best_wt=pw; best_tc=pt; pat=0
            payload={'model':model.state_dict(),'epoch':epoch,'combined_score':best_score,
                     'wt_recall':pwr,'c1_dice':pc1,'c3_dice':pc3,'flags':flags_cur}
            lb="/content/"+os.path.basename(MODEL_SAVE_PATH)   # v17: was hardcoded v13 (V17-6)
            try: _safe_save(payload,lb); _shutil.copy2(lb,MODEL_SAVE_PATH)
            except Exception as e: print(f"  [WARN] best save: {e}")
            print(f"  ✓ Best Score={best_score:.4f}  WT_rec={pwr:.4f}  c1={pc1:.4f}  c3/ET={pc3:.4f}")
        else:
            pat+=1
            if not fok: print(f"  Floor not met (WT_rec={pwr:.3f} c1={pc1:.3f})")

        if epoch%PROB_MAP_INTERVAL==0:
            save_prob_maps(model,val_f,epoch,DEVICE)
            save_rich_visualization(model,val_f,epoch,DEVICE,history=history)
        if EMBED_ANALYSIS_EVERY>0 and epoch%EMBED_ANALYSIS_EVERY==0:
            save_embedding_analysis(model,vld,epoch,DEVICE)

        save_checkpoint(LOCAL_CKPT_PATH,model,opt,sched,scaler,epoch,best_score,
                        best_pd,best_wt,best_tc,best_prec,pat,plt_cnt,prw,history,
                        flags_cur,gn_ema_state)
        prev_raw=raw_m; prev_post=post_m
        if pat>=EARLY_STOPPING_PATIENCE: print(f"\n  Early stop (patience={EARLY_STOPPING_PATIENCE})"); break
        if epoch%10==0: gc.collect(); torch.cuda.empty_cache()

    print(f"\n  ══ COMPLETE ══  Best={best_score:.4f}  WT={best_wt:.4f}  TC={best_tc:.4f}")
    if last_hd95: print(f"  WT HD95={last_hd95.get('wt_hd95',-1):.1f}mm  ET HD95={last_hd95.get('c1_hd95',-1):.1f}mm")

# ══════════════════════════════════════════════════════════════════════════════
#  POST-EDIT ALIGNMENT SELF-CHECK
# ══════════════════════════════════════════════════════════════════════════════
def run_alignment_self_check():
    """v16 self-check: validates dual-head cascaded pipeline shapes & semantics."""
    # 1) logits_to_probs handles a dual-head tuple → softmax-gated class probs
    wt_logit  = torch.randn(2, 1, 8, 8, 8)
    cls_logit = torch.randn(2, NUM_CLASSES, 8, 8, 8)
    p = logits_to_probs((wt_logit, cls_logit))
    assert p.shape == (2, NUM_CLASSES, 8, 8, 8), f'probs shape {p.shape}'
    assert p.min() >= 0 and p.max() <= 1, 'probs must be in [0,1]'

    # 2) Model end-to-end shapes — TUPLE output for v16 dual-head
    m = UNet3D(in_ch=5, f=8, use_sigmoid=True).train()
    x = torch.randn(1, 5, 16, 16, 16)
    lbl_b = torch.zeros(1, 16, 16, 16, dtype=torch.long)
    lbl_b[0, 4:8, 4:8, 4:8] = ET_LABEL   # some FG voxels
    outs, aux = m(x, lbl=lbl_b)
    assert isinstance(outs, tuple) and len(outs) == 2, f'training output must be tuple, got {type(outs)}'
    wt_logit, cls_list = outs
    assert wt_logit.shape == (1, 1, 16, 16, 16), f'wt_logit shape {wt_logit.shape}'
    assert isinstance(cls_list, list) and len(cls_list) == 3, f'cls DS list len {len(cls_list)}'
    assert all(o.shape[1] == NUM_CLASSES for o in cls_list), 'each cls head must have NUM_CLASSES channels'

    # 3) Loss returns finite scalar
    crit = DualHeadSegLoss()
    lv = crit(outs, lbl_b)
    assert lv.dim() == 0 and torch.isfinite(lv), f'loss must be finite scalar, got {lv}'

    # 4) Backward pass works
    lv.backward()
    gn = sum(p.grad.data.norm(2).item()**2 for p in m.parameters() if p.grad is not None)**0.5
    assert gn > 0, 'no gradients flowed!'

    # 5) Eval mode returns tuple (wt_logit, cls_logit) — not a list
    m.eval()
    with torch.no_grad():
        out_eval = m(x)
    assert isinstance(out_eval, tuple) and len(out_eval) == 2, 'eval output must be tuple'
    wt_e, cls_e = out_eval
    assert wt_e.shape == (1, 1, 16, 16, 16)
    assert cls_e.shape == (1, NUM_CLASSES, 16, 16, 16)

    # 6) logits_to_probs handles tuple → (B, NUM_CLASSES, ...) softmax-gated probs that sum to 1
    probs = logits_to_probs(out_eval)
    assert probs.shape == (1, NUM_CLASSES, 16, 16, 16)
    sums = probs.sum(dim=1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-3), 'probs must sum to 1'

    # 7) Postprocess returns labels in {0,1,2,3,4}
    pred, fps = postprocess(out_eval, True)
    assert pred.dtype == torch.long
    assert pred.min() >= 0 and pred.max() <= 4, f'pred labels out of range: {pred.min()}..{pred.max()}'

    # 8) calculate_metrics handles tuple too
    md, cd, lm = calculate_metrics(out_eval, lbl_b, already_argmaxed=False)
    assert 'WT' in cd and 'TC' in cd and 'ET' in cd

    # 9) Combined score in [0,1] — v17: combined_score reads 'c3' (raw label 3, true CC),
    # not 'ET' (see V17-3) — a dict with 'ET' but no 'c3' would previously have silently
    # exercised the wrong key path and still passed 0<=cs<=1, hiding the bug.
    cs = combined_score({'WT': 0.9, 'TC': 0.8, 'c3': 0.5, 'c1': 0.4, 'c2': 0.7, 'c4': 0.3})
    assert 0 <= cs <= 1
    cs_no_c3 = combined_score({'WT': 0.9, 'TC': 0.8, 'c1': 0.4, 'c2': 0.7, 'c4': 0.3})
    assert abs(cs - cs_no_c3 - 0.20*0.5) < 1e-9, "combined_score not reading c3 as expected"

    print('  [ALIGN-CHECK v18] ✓ dual-head tuple I/O | WT+CLS heads | softmax-gated probs | '
          'loss finite | gradient flow | postprocess yields {0..4} | metrics work | '
          'combined_score reads c3 not ET-alias')
# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
def main():
    global EPOCHS, PATCHES_PER_SCAN_TRAIN, PATCHES_PER_SCAN_VAL, CACHE_SIZE_GB
    global INIT_FILTERS, EXPERIMENT_MODE, STAGE1_EPOCHS, WARMUP_EPOCHS, AUX_WARMUP_EPOCHS

    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--experiment',action='store_true')
    args,_=parser.parse_known_args()
    if args.experiment: EXPERIMENT_MODE=True

    if MINI_MODE:
        EPOCHS               = MINI_EPOCHS
        PATCHES_PER_SCAN_TRAIN = MINI_PATCHES_TRAIN
        PATCHES_PER_SCAN_VAL   = MINI_PATCHES_VAL
        CACHE_SIZE_GB          = MINI_CACHE_GB
        INIT_FILTERS           = MINI_INIT_FILTERS
        STAGE1_EPOCHS          = MINI_STAGE1_EPOCHS   # [V13-4] 8 instead of 18
        WARMUP_EPOCHS          = MINI_WARMUP_EPOCHS   # [V13-4] 6 instead of 15
        AUX_WARMUP_EPOCHS      = MINI_WARMUP_EPOCHS   # proportional to mini run (was hardcoded 12)
        print(f"  MINI-MODE v16  dual_head={USE_DUAL_HEAD}  cls_hidden={CLS_HEAD_HIDDEN}  "
              f"init_filters={INIT_FILTERS}  patch={PATCH_SIZE}")
        print(f"  [v16] EPOCHS={EPOCHS}  WARMUP={WARMUP_EPOCHS}  "
              f"GRAD_CLIP={GRAD_CLIP}  LR={INITIAL_LR}")
        print(f"  [v16] CE_weights={CLS_CE_WEIGHTS}  WT_W={WT_LOSS_WEIGHT}  CLS_W={CLS_LOSS_WEIGHT}  "
              f"ET_LABEL={ET_LABEL}  TC_LABELS={TC_LABELS}")

    all_files=sorted(glob.glob(os.path.join(DATA_DIR,"*.pt")))
    if not all_files: print(f"ERROR: no .pt files in {DATA_DIR}"); return
    if MINI_MODE:
        sel=random.Random(42).sample(all_files,min(MINI_N_SCANS+MINI_N_VAL,len(all_files)))
        print(f"  [MINI] {len(sel)} scans selected"); all_files=sel
    train_f,val_f=train_test_split(all_files,test_size=0.15,random_state=42)
    print(f"  Train={len(train_f)}  Val={len(val_f)}")

    if EXPERIMENT_MODE:
        run_experiment(train_f,val_f)
        print("\n  [DONE] Experiment complete.")
        return
    run_training(train_f,val_f,flags=None)

if __name__=='__main__':
    run_alignment_self_check()
    main()