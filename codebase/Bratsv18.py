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
import argparse, gc, hashlib, json as _json, math, os, glob, random, shlex, signal, subprocess, sys, time, warnings
import shutil as _shutil, tempfile as _tempfile
from datetime import datetime, timedelta, timezone
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Official scorer lives in Evals/src/metrics; `src` is a namespace package, so both src/ dirs merge.
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Evals"))
from src.data import cc_bank
from src.data.preprocess import MODS, grad_mag, load_case, normalize
from src.metrics.evaluate import checkpoint_score, instance_scores
from src.models.plain_unet import PlainUNet
from src.models.resenc_unet import ENCODER, ResEncUNet, load_encoder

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

import functools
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
SPLITS_PATH       = "/content/drive/MyDrive/splits_v18.json"
METRICS_PATH      = "/content/drive/MyDrive/metrics_v18.jsonl"
PID_PATH          = "/content/drive/MyDrive/brats_v18.pid"
STATUS_PATH       = "/content/drive/MyDrive/status_v18.json"
STAGE_DIR         = "/content/InputScans_Final"
RESUME_FROM_CHECKPOINT = False
RESUME_CHECKPOINT_PATH = LOCAL_CKPT_PATH
# torchrun (Kaggle 2xT4) sets these: one process per GPU. A plain `python -m src.train` run is rank 0 of a world of 1.
RANK = int(os.environ.get("RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
_EPOCH_PG = None   # CPU group for the epoch-end hand-off (_init_distributed)
DEVICE = torch.device((f"cuda:{LOCAL_RANK}" if WORLD > 1 else "cuda") if torch.cuda.is_available() else "cpu")

DEFAULT_EXCLUDE_IDS = ["BraTS-PED-00024-000.pt", "BraTS-PED-00098-000.pt"]
HD95_SKIP_EP1            = False
FULL_VAL_INTERVAL        = None
FULL_VAL_MAX_CASES       = None
CALIBRATE_L4             = False
SLOW_EPOCH_THRESHOLD_MIN = 0.0
EXIT_ON_SLOW_EPOCH       = False
EMBED_RUN_NOW            = False
MAX_CONSECUTIVE_OOMS     = 5
LOG_BATCH_INTERVAL       = 20
DEBUG_MODE               = False
SKIP_ALIGNMENT_CHECK     = False


def configure_runtime(device):
    """Apply safe CUDA throughput settings without altering architecture or state_dict."""
    if device is not None and getattr(device, "type", "") == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def _make_grad_scaler(device):
    use_cuda = (device is not None and getattr(device, "type", "") == "cuda")
    try:
        return GradScaler("cuda", enabled=use_cuda)
    except TypeError:
        return GradScaler(enabled=use_cuda)


def _vram():
    """'vram=alloc/reserved/peak GB' of the current CUDA device for log lines; '' without CUDA."""
    if not torch.cuda.is_available():
        return ""
    g = 1024 ** 3
    return (f"vram={torch.cuda.memory_allocated() / g:.1f}/{torch.cuda.memory_reserved() / g:.1f}"
            f"/{torch.cuda.max_memory_allocated() / g:.1f}GB")


def _is_dist():
    return dist.is_available() and dist.is_initialized()


def _init_distributed():
    """One process per GPU under torchrun (WORLD_SIZE>1). No-op for a plain single-process run."""
    global _EPOCH_PG
    if WORLD <= 1 or _is_dist():
        return
    if torch.cuda.is_available():
        torch.cuda.set_device(LOCAL_RANK)
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", timeout=timedelta(minutes=20))
    # Rank 0 validates alone (full-val can take 20+ min) while the other ranks wait. They wait on this CPU group with a
    # long timeout, so the 20-min NCCL timeout above stays short enough to catch a real hang in a training collective.
    _EPOCH_PG = dist.new_group(backend="gloo", timeout=timedelta(hours=4))


def _ddp(model):
    """DDP wrapper for the training forward only. Validation and checkpoints use the bare model: no 'module.' keys."""
    if not _is_dist():
        return model
    return DDP(model, device_ids=[LOCAL_RANK] if DEVICE.type == "cuda" else None, broadcast_buffers=False)


def _rank_codes(code, device):
    """Every rank's batch status (0 ok, 1 non-finite loss, 2 forward OOM). A skip on one rank must skip on all:
    a rank that skips backward while another runs it leaves the gradient all-reduce waiting forever."""
    if not _is_dist():
        return [code]
    t = torch.tensor([code], device=device)
    out = [torch.zeros_like(t) for _ in range(WORLD)]
    dist.all_gather(out, t)
    return [int(x) for x in out]


def _sync_epoch_end(opt, plateau_state, stop):
    """Rank 0 alone validates. Send what validation feeds back into training (LR plateau, early stop) to the others."""
    if not _is_dist():
        return stop
    obj = [(bool(stop), plateau_state["mul"], [g["lr"] for g in opt.param_groups])]
    dist.broadcast_object_list(obj, src=0, group=_EPOCH_PG)
    stop, plateau_state["mul"], lrs = obj[0]
    for g, lr in zip(opt.param_groups, lrs):
        g["lr"] = lr
    return stop


def _ev(msg):
    """Event line: rank 0 prints to stdout (train.log); other ranks print to stderr (console log) with a rank tag."""
    if RANK == 0:
        print(msg)
    else:
        print(f"[rank{RANK}]{msg}", file=sys.stderr, flush=True)


class _SyncedOOM(torch.cuda.OutOfMemoryError):
    """A forward OOM on some rank, agreed by every rank before backward: safe to skip on all of them."""


class _ShardSampler(torch.utils.data.Sampler):
    """Fixed case shard per rank, reshuffled each epoch. Each rank's RAM cache then holds only its own cases
    (two caches of all 220 cases would not fit Kaggle's 29 GB). Padded so every rank runs the same batch count."""

    def __init__(self, n_cases, pps, rank, world, seed=0, weights=None):
        if n_cases < world:   # an empty shard would leave the other ranks alone in the gradient all-reduce
            raise ValueError(f"{n_cases} train cases cannot be sharded over {world} ranks")
        cases = list(range(rank, n_cases, world))
        cases += cases[: -(-n_cases // world) - len(cases)]
        self.idx = [c * pps + k for c in cases for k in range(pps)]
        self.seed, self.epoch = seed, 0
        self.cases, self.pps = cases, pps
        self.w = None if weights is None else torch.tensor([weights[c] for c in cases], dtype=torch.double)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.idx)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.w is not None:   # S probe: systematic sampling, each case within one patch of its weighted share
            n = len(self.idx)
            at = (torch.arange(n, dtype=torch.double) + torch.rand(1, generator=g, dtype=torch.double)) / n * self.w.sum()
            pick = torch.searchsorted(self.w.cumsum(0), at, right=True).clamp_max(len(self.cases) - 1)
            return iter([self.cases[pick[i]] * self.pps for i in torch.randperm(n, generator=g).tolist()])
        return iter([self.idx[i] for i in torch.randperm(len(self.idx), generator=g).tolist()])


def _batch_layout_note(prev_args):
    """Compare the resumed run's batch layout with this one. The effective batch must not change mid-run."""
    if not prev_args:
        return None
    pb, pa, pw = (int(prev_args.get(k, d)) for k, d in
                  (("batch_size", BATCH_SIZE), ("accum_steps", ACCUM_STEPS), ("world_size", 1)))
    if (pb, pa, pw) == (BATCH_SIZE, ACCUM_STEPS, WORLD):
        return None
    before, after = pb * pa * pw, BATCH_SIZE * ACCUM_STEPS * WORLD
    if before != after:
        raise ValueError(f"resume changes the effective batch {before} → {after} ({pb}x{pa} world {pw} → "
                         f"{BATCH_SIZE}x{ACCUM_STEPS} world {WORLD}); set --accum-steps to keep it")
    return (f"[RESUME] batch layout {pb}x{pa} (world {pw}) → {BATCH_SIZE}x{ACCUM_STEPS} (world {WORLD}), "
            f"effective batch {before} → {after}")


def _utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path, content):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = _tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _atomic_write_json(path, obj):
    _atomic_write_text(path, _json.dumps(obj, indent=2) + "\n")


def _atomic_copy_file(src, dst):
    if os.path.realpath(src) == os.path.realpath(dst):
        return
    d = os.path.dirname(dst) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = _tempfile.mkstemp(dir=d, suffix=".tmp")
    os.close(fd)
    try:
        _shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _find_resume_checkpoint(local_ckpt_path=None, drive_ckpt_path=None):
    l_path = local_ckpt_path or LOCAL_CKPT_PATH
    d_path = drive_ckpt_path or DRIVE_CKPT_PATH
    for p in [l_path, d_path]:
        if p and os.path.exists(p) and os.path.getsize(p) > 1024:
            if os.path.realpath(p) != os.path.realpath(l_path):
                print("  [AUTO-RESUME] Drive → local copy…")
                _atomic_copy_file(p, l_path)
            else:
                print(f"  [AUTO-RESUME] Local {os.path.getsize(p)/1e6:.1f} MB")
            return l_path
    return None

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
# cache v2 input spec (ADR-001); set by apply_input_spec(), recorded in checkpoints via input_spec()
CACHE_VERSION           = "v1"
CLAHE_DIR               = None
CLAHE_MODS              = ()     # CLAHE sidecar channels appended to the 4 data channels
GRAD_IDX                = ()     # indices into MODS whose grad_mag the model appends
SNAPSHOT_EVERY          = 5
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
# b0 post-processing, tuned on B0 ep095 train pred_raw under the D-018 checkpoint score (D-019, Evals/src/pp_tune.py;
# val +0.0167, 5-fold val CV +0.018). B0 as trained used WT 50, PP_COMP_MIN {2: 0, 1: 50, 3: 50, 4: 50}.
PP_WT_MIN = 200                             # b0 WT filter: whole-tumour components under this size deleted
PP_COMP_MIN = {2: 100, 1: 100, 3: 50, 4: 400}  # components under this size take their most common touching tumour label
PP_VOL_MIN = {1: 0, 3: 0, 4: 0}             # class total under this size: every component of it is relabelled
PP_FALLBACK = {1: 2, 3: 2, 4: 0}            # volume rule, component with no tumour neighbour: ET/CC -> NET, ED -> bg
# WT-conditional: c1/ET/c4 predictions outside WT mask are removed
WT_CONDITIONAL_GATING = True

# ── deep supervision (Isensee weights) ────────────────────────────────────────
DS_WEIGHTS = [0.5333, 0.2667, 0.1333, 0.0667]   # main, /2, /4, /8 — sum=1
DS_WEIGHTS_CLS = [0.70, 0.20, 0.10]             # 3-scale CLS DS weights rebalanced toward full-res
DS_ANNEALING_EPOCH = 999   # don't anneal — DS is a pure structural prior here

# ── what we KEEP from v13 (mostly OFF — region-based makes them unnecessary) ──
USE_SIGMOID_HEADS    = True   # back-compat flag — region heads ARE sigmoid
USE_TWO_STAGE_SCHED  = False  # region-based makes staging unnecessary
USE_ET_CURRICULUM    = False  # FG-oversample already gives ET its share
USE_CONSISTENCY      = False  # source of gradient noise; rejoin later if needed
USE_ET_BRANCH        = False  # redundant — we have an ET head now
USE_CASCADE_REFINE   = False
USE_TTA              = False  # in-training val only: TTA cost 4x val/full-val time after TTA_START and shifted the
TTA_START            = 50     # score scale mid-run (best-ckpt comparisons across ep 50 broke). Inactive while USE_TTA=False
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
LR_MIN_FACTOR = 0.05

# ── recipe: v18 (default, unchanged) or b0 = plain nnU-Net baseline (D-014) ────────────────────────────────────────
RECIPE = "v18"
B0_INIT_FILTERS = 32   # nnU-Net base features (32 -> 320)
B0_RECIPE = dict(      # nnUNetTrainer: SGD lr 1e-2, grad clip 12; FG oversampling 0.5 = Bernoulli per patch (batch 1 per rank)
    INITIAL_LR=1e-2, GRAD_CLIP=12.0, FG_OVERSAMPLE_FRACTION=0.5, LR_PLATEAU_THRESHOLD=10 ** 9,
    WT_LOSS_WEIGHT=0.0, WT_CONDITIONAL_GATING=False,   # plain nnU-Net: the WT head is untrained and never gates
    SCORE_DEF="d018_strict_f1ckpt_gdice_gnsd+pp_d019")  # b0 full-val scores also depend on the D-019 post-processing


# ── probe switches on top of b0 (docs/PROBE-PROTOCOL.md); all off = B0 ──────────────────────────────────────────────
SEED = None              # None: unseeded, as B0 was trained
NAMING = False           # B: extra loss that names the tissue inside the tumour, tissues and patients weighted equally
CC_BANK, CC_P = None, 0.3   # C: cysts of other train patients (src/data/cc_bank.py), pasted into this share of train patches
ABSENT_DICE = False      # L: soft-Dice epsilon of a class absent from the patch = tumour voxels, not 1e-5 (arXiv 2207.09521)
PRESENCE_HEAD = False    # P: linear ET/CC/ED presence head on the pooled bottleneck, unweighted BCE (stays calibrated for N1)
PRESENCE_CLASSES = (1, 3, 4)   # NET is in 219 of 220 train cases: nothing to learn
PRESENCE_MIN_VOX = 10    # same speck rule as the D-018 checkpoint F1
NO_AUG = False           # G5 memorisation probe: no mirror, affine or intensity augmentation
ARCH = "plain"           # E (PROBE-PROTOCOL-3): resencl = nnU-Net ResEnc-L instead of PlainUNet
ENCODER_INIT = False     # E: the run started from the pretrained encoder -> two-phase warm-up; kept through a resume


def apply_recipe(name):
    """Set the recipe globals. v18 keeps the module values; b0 overrides them with B0_RECIPE."""
    global RECIPE
    if name not in ("v18", "b0"):
        raise ValueError(f"--recipe must be v18 or b0, got {name!r}")
    RECIPE = name
    if name == "b0":
        globals().update(B0_RECIPE)


def apply_arch(name):
    """Set the b0 network (after apply_recipe). Checkpoints without an `arch` flag are plain."""
    global ARCH
    if name not in ("plain", "resencl") or (name == "resencl" and RECIPE != "b0"):
        raise ValueError(f"--arch must be plain or resencl (recipe b0 only), got {name!r} with recipe {RECIPE!r}")
    ARCH = name


def poly_lr(ep, total):
    """nnU-Net PolyLRScheduler factor (1 - ep/total)^0.9; 0 past the end."""
    return max(0.0, 1.0 - ep / total) ** 0.9


def encoder_warmup(total):
    """Epochs W of each warm-up phase of a pretrained encoder (0 without one): 1..W decoder only, W+1..2W whole network."""
    return round(0.1 * total) if ENCODER_INIT else 0


def b0_lr(ep, total):
    """LR factor of the 0-based epoch: poly, after two linear rises to the peak when the encoder is pretrained."""
    w = encoder_warmup(total)
    return (ep % w + 1) / w if ep < 2 * w else poly_lr(ep - 2 * w, total - 2 * w)


def check_skip_rate(n_bad, n_batches, frac=0.05):
    """Fail fast when non-finite losses exceed 5% of an epoch's batches (A0 ep20: 145 of 440). One skip never trips it.
    Every recipe: v18 used to skip and continue while diverging."""
    if n_bad > max(1.0, frac * n_batches):
        raise RuntimeError(f"{n_bad} of {n_batches} batches had a non-finite loss (> {frac:.0%}): training is diverging; "
                           f"stopping with the last good checkpoint")
DEFAULT_VOXEL_SPACING = (1.0, 1.0, 1.0)
NSD_TOLERANCE_MM = 1.0
ECE_N_BINS = 10
MIN_WT_RECALL_TO_SAVE = 0.6
# v17: now actually enforced by floor_ok() for c1/c2/c3 (ET/NET/CC) whenever present in
# the validation batch — see V17-4 in the module docstring. Kept at 0.0 ("just don't be
# exactly zero") rather than a demanding target, so this doesn't block legitimate early
# checkpoints; raise it later once a working baseline exists and floor_ok is trusted.
MIN_C1_DICE_TO_SAVE = 0.0
SCORE_DEF = "d018_strict_f1ckpt_gdice_gnsd"  # v18; b0 overrides it in B0_RECIPE. Bump when combined_score or the recipe's post-processing changes; resume drops older bests
HD95_EVAL_INTERVAL = 5; HD95_EVAL_N_CASES = 0; HD95_SLIDING_OVERLAP = 0.5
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
    mri_slice = image[:min(4, image.shape[0])]
    brain_mask = (mri_slice != 0).any(dim=0)
    for c in range(image.shape[0]):
        ch = image[c]
        if c < 4:
            mask = (ch > 0) if ch.min() >= 0 else (ch != 0)
        else:
            mask = brain_mask if brain_mask.sum() > 10 else (ch != 0)
        if mask.sum() > 10:
            vals = ch[mask]
            if vals.numel() > 16_000_000:
                q005, q995 = np.quantile(vals.detach().float().cpu().numpy(), [0.005, 0.995])
                p005 = torch.tensor(q005, device=vals.device, dtype=vals.dtype)
                p995 = torch.tensor(q995, device=vals.device, dtype=vals.dtype)
            else:
                vals_q = vals if vals.dtype in (torch.float32, torch.float64) else vals.float()
                p005 = torch.quantile(vals_q, 0.005).to(dtype=vals.dtype)
                p995 = torch.quantile(vals_q, 0.995).to(dtype=vals.dtype)
            vals = torch.clamp(vals, p005, p995)
            mean, std = vals.mean(), vals.std()
            ch_out = torch.zeros_like(ch)
            ch_out[mask] = (vals - mean) / std if std > 1e-8 else (vals - mean)
            image[c] = ch_out
        else:
            image[c].zero_()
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
    def __call__(self, img, fg_mask=None):
        n_mri = min(4, img.shape[0])
        has_mask = fg_mask is not None
        fg_mask = fg_mask.bool() if has_mask else (img[:n_mri] != 0).any(dim=0)
        if not fg_mask.any():
            return img
        # torch.where over the whole patch, not boolean-mask gather/scatter: same values (<=1 float32 ulp, SIMD pow),
        # ~3x faster on CPU. A0 (2026-12-20): this class was half of the single DataLoader worker's time per patch.
        mri = img[:n_mri]
        if torch.rand(1).item() < self.p:
            g = torch.empty(1).uniform_(0.7, 1.5).item()
            chans = []
            for c in range(n_mri):
                x = mri[c]
                vmin = torch.where(fg_mask, x, x.new_tensor(float("inf"))).amin()
                vmax = torch.where(fg_mask, x, x.new_tensor(float("-inf"))).amax()
                span = vmax - vmin
                if span > 1e-8:
                    x = torch.where(fg_mask, ((x - vmin) / span).clamp(0.0, 1.0).pow(g) * span + vmin, x)
                chans.append(x)
            mri = torch.stack(chans)
        if torch.rand(1).item() < self.p:
            _, D, H, W = mri.shape
            r1 = torch.empty(1).uniform_(-1.0, 1.0).item()
            r2 = torch.empty(1).uniform_(-1.0, 1.0).item()
            z = torch.linspace(-1.0, 1.0, D, device=mri.device, dtype=mri.dtype)
            y = torch.linspace(-1.0, 1.0, H, device=mri.device, dtype=mri.dtype)
            x_grid = torch.linspace(-1.0, 1.0, W, device=mri.device, dtype=mri.dtype)
            b = 1.0 + 0.25 * (r1 * torch.outer(z, y).unsqueeze(-1) + r2 * x_grid.view(1, 1, W))
            b = torch.clamp(b, 0.5, 1.5)
            mri = torch.where(fg_mask, mri * b, mri)
        if torch.rand(1).item() < self.p:
            mri = torch.where(fg_mask, mri + torch.randn_like(mri) * 0.05, mri)
        rest = img[n_mri:]
        if not has_mask:
            mri = torch.where(fg_mask, mri, mri.new_zeros(()))
            rest = torch.where(fg_mask, rest, rest.new_zeros(()))
        return torch.cat([mri, rest])

# ══════════════════════════════════════════════════════════════════════════════
#  HARD NEGATIVE MINER
# ══════════════════════════════════════════════════════════════════════════════
class ClassAwareHardNegativeMiner:
    MIN_C1 = 100
    def __init__(self, mx_neg=64, mx_pos=32):
        self.mx_neg=mx_neg; self.mx_pos=mx_pos
        self.neg_patches=[]; self.neg_scores=[]
        self.c1_patches=[]; self.c3_patches=[]; self.c4_patches=[]
    def __len__(self): return sum(len(x) for x in [self.neg_patches,self.c1_patches,self.c3_patches,self.c4_patches])
    def _push(self, pool, e):
        if len(pool)<self.mx_pos: pool.append(e)
        else: pool[random.randint(0,self.mx_pos-1)]=e
    def update(self, img, lbl, fp):
        e=(img.detach().half().cpu(), lbl.detach().to(torch.uint8).cpu())
        if (lbl==4).sum().item()>=MIN_CLASS_VOXELS_C4: self._push(self.c4_patches,e); return
        if (lbl==3).sum().item()>=MIN_CLASS_VOXELS_C3: self._push(self.c3_patches,e); return
        if (lbl==1).sum().item()>=self.MIN_C1:         self._push(self.c1_patches,e); return
        if fp==0: return
        if len(self.neg_patches)<self.mx_neg: self.neg_patches.append(e); self.neg_scores.append(fp)
        else:
            mi=int(np.argmin(self.neg_scores))
            if fp>self.neg_scores[mi]: self.neg_patches[mi]=e; self.neg_scores[mi]=fp
    def sample(self, prefer=None):
        e = None
        if prefer=='c4' and self.c4_patches: e = random.choice(self.c4_patches)
        elif prefer=='c3' and self.c3_patches: e = random.choice(self.c3_patches)
        elif prefer=='c1' and self.c1_patches: e = random.choice(self.c1_patches)
        elif self.neg_patches: e = random.choice(self.neg_patches)
        if e is None:
            return None
        return (e[0].float(), e[1].long())
    def state_dict(self):
        return {k:getattr(self,k) for k in ['neg_patches','neg_scores','c1_patches','c3_patches','c4_patches']}
    def load_state_dict(self, s):
        self.neg_patches = list(s.get('neg_patches', []))[:self.mx_neg]
        self.neg_scores = list(s.get('neg_scores', []))[:self.mx_neg]
        for k in ['c1_patches','c3_patches','c4_patches']:
            setattr(self, k, list(s.get(k, []))[:self.mx_pos])
    def reset(self):
        self.neg_patches=[]; self.neg_scores=[]; self.c1_patches=[]; self.c3_patches=[]; self.c4_patches=[]

hard_negative_miner = ClassAwareHardNegativeMiner()

# ══════════════════════════════════════════════════════════════════════════════
#  RAM-EFFICIENT DATASET
# ══════════════════════════════════════════════════════════════════════════════
def _extract_spacing(raw_dict):
    if not isinstance(raw_dict, dict):
        return DEFAULT_VOXEL_SPACING
    sp = raw_dict.get('spacing', raw_dict.get('voxel_spacing', None))
    if sp is None:
        return DEFAULT_VOXEL_SPACING
    try:
        if isinstance(sp, torch.Tensor):
            sp = sp.detach().cpu().tolist()
        elif isinstance(sp, np.ndarray):
            sp = sp.tolist()
        vals = tuple(float(v) for v in sp)
        if len(vals) == 3 and all(math.isfinite(v) and v > 0.0 for v in vals):
            return vals
    except Exception:
        pass
    return DEFAULT_VOXEL_SPACING

def _safe_cache_limit(req_gb, num_workers=1):
    lim = req_gb
    if _HAS_PSUTIL:
        free = psutil.virtual_memory().available / 1024**3
        lim  = min(req_gb, 0.70*free)
        if lim < req_gb:
            print(f"  [CacheRAM] capped {req_gb:.1f}→{lim:.1f} GB (70% of {free:.1f} GB free)")
    if num_workers > 1:
        lim = lim / max(1, int(num_workers))
        print(f"  [CacheRAM] per-worker limit={lim:.1f} GB (num_workers={num_workers})")
    return lim

def _worker_threads(n_threads, _worker_id):
    """DataLoader pins every worker to 1 torch thread. Patch ops are ~8M-voxel elementwise passes, so a lone
    train worker uses several cores instead (A0: one 1-thread worker set the step time; 2 workers = 2 RAM caches)."""
    torch.set_num_threads(n_threads)


def _clahe_path(path, clahe_dir=None, clahe_mods=None) -> "str | None":
    if clahe_mods is None:
        clahe_mods = CLAHE_MODS
    if clahe_dir is None:
        clahe_dir = CLAHE_DIR
    return os.path.join(clahe_dir, os.path.basename(path)) if clahe_mods else None


def _v2_case(path, clahe_dir=None, clahe_mods=None) -> dict:
    if clahe_mods is None:
        clahe_mods = CLAHE_MODS
    try:
        c = load_case(path, _clahe_path(path, clahe_dir=clahe_dir, clahe_mods=clahe_mods), list(clahe_mods) or None)
        meta = c["meta"]
        ver_layout = (meta["version"], meta["layout"])
    except KeyError as e:
        raise ValueError(f"{path}: not a cache v2 file (missing {e})") from e
    if ver_layout != ("v2.0", "RAS"):
        raise ValueError(f"{path}: expected cache v2 ('v2.0', 'RAS'), got {ver_layout}")
    return c


def load_volume(path):
    # ponytail: real v2 crops are >= 130 >= PATCH 128; a crop smaller than the patch would be zero-padded by sliding_window_inference (head mean, not air).
    if CACHE_VERSION == "v2":
        c = _v2_case(path)
        meta = c["meta"]
        img = normalize(c["image"], c["stats"], c["mask"])
        lbl = c["label"].long() if c.get("label") is not None else None
        return img, lbl, tuple(meta["spacing"]), meta
    raw = torch.load(path, map_location="cpu", weights_only=False)
    spacing = _extract_spacing(raw)
    img = nnunet_normalization(raw["image"].float())
    lbl = raw["label"].long()
    del raw
    return img, lbl, spacing, None


class ImprovedBraTSDataset(Dataset):
    _fatal_errors = ()

    def __init__(self, files, patch_size, patches_per_scan=4, is_training=True, max_cache_gb=12.0, num_workers=1):
        self.files=files; self.psize=patch_size; self.pps=patches_per_scan
        self.is_train=is_training
        # spawn DataLoader workers re-import this module, where recipe globals are back at their v18 defaults
        self.recipe, self.fg_frac, self.no_aug = RECIPE, FG_OVERSAMPLE_FRACTION, NO_AUG
        self.cc_bank = torch.load(CC_BANK, weights_only=False) if CC_BANK and is_training else None
        if self.cc_bank is not None:
            ids = {os.path.splitext(os.path.basename(p))[0] for p in files}
            if extra := [d["id"] for d in self.cc_bank if d["id"] not in ids]:
                raise ValueError(f"cc_bank donors outside the train split: {extra[:5]}")
            print(f"  [C] {len(self.cc_bank)} cyst donors, pasted into {CC_P:.0%} of the patches")
        self.num_workers = max(0, int(num_workers))
        self.max_bytes=int(_safe_cache_limit(max_cache_gb, num_workers=num_workers)*1024**3)
        self.epoch=0; self.strat={}; self.aug=IntensityAugmentation(0.3)
        self.cache=OrderedDict(); self.cache_bytes=0
        self.spacings={}; self.locs={}
        self._main_slot = max(1, self.num_workers)
        self._stats=torch.zeros((self._main_slot + 1, 5), dtype=torch.int64)
        try:
            self._stats.share_memory_()
        except Exception:
            pass
        self._c4h=[]; self._c1h=[]
        print(f"Dataset: {len(files)} scans, {len(self)} patches"); self._ps()
    def _ps(self):
        if self.recipe == "b0":
            print(f"  Sampling — nnU-Net: {self.fg_frac*100:.0f}% of patches centred on a class drawn uniformly "
                  f"from the classes present, the rest random crops")
            return
        # v14: simple FG-oversampling — no per-class probability juggling
        print(f"  Sampling — FG_oversample={self.fg_frac*100:.0f}%  rare_boost=on  "
              f"(rare_targets per-patch chosen from ET={ET_LABEL}/NET={NET_LABEL}/CC={CC_LABEL} when present)")
    def set_epoch(self, epoch, curriculum=False, training_stage=2):
        # v14: stateless w.r.t. epoch (no stage/curriculum) — kept for back-compat call sites
        self.epoch=epoch; self._c4h=[]; self._c1h=[]
    def get_histograms(self):
        c4h,c1h=list(self._c4h),list(self._c1h); self._c4h=[]; self._c1h=[]; return c4h,c1h
    def get_spacing(self, path):
        return self.spacings.get(path, DEFAULT_VOXEL_SPACING)
    def get_cache_stats(self):
        s = self._stats.sum(dim=0)
        return {
            'hits': int(s[0].item()),
            'misses': int(s[1].item()),
            'evictions': int(s[2].item()),
            'cache_bytes': int(s[3].item()),
            'cache_entries': int(s[4].item()),
        }
    def __len__(self): return len(self.files)*self.pps
    def _nb(self, a, b): return a.nbytes+b.nbytes
    def _worker_slot(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else self._main_slot
        if wid < 0 or wid >= self._stats.shape[0]:
            wid = self._stats.shape[0] - 1
        return wid
    def _read(self, path):
        raw=torch.load(path,map_location='cpu',weights_only=False)
        spacing = _extract_spacing(raw)
        img=raw['image'].float(); lbl=raw['label'].long(); del raw
        img,lbl=self._pad(img,lbl); img=nnunet_normalization(img)
        return img.half(), lbl.to(torch.uint8), spacing
    def _load(self, path):
        d = self._load_raw(path)
        return None if d is None else (d[0].float(), d[1].long())
    def _load_raw(self, path):
        """Cached (f16 image, u8 label) as stored: callers crop first, then upcast only the patch (2026-12-21: the
        whole-volume upcast per patch cost the 1-thread worker ~50 ms)."""
        wid = self._worker_slot()
        if path in self.cache:
            self._stats[wid, 0] += 1
            self.cache.move_to_end(path); return self.cache[path]
        try:
            img16, lbl8, spacing = self._read(path)
            self.spacings[path] = spacing
            nb=self._nb(img16.numpy(),lbl8.numpy())
            while self.cache_bytes+nb>self.max_bytes and self.cache:
                _,(ev,el)=self.cache.popitem(last=False)
                self.cache_bytes-=self._nb(ev.numpy(),el.numpy()); del ev,el
                self._stats[wid, 2] += 1
            self.cache[path]=(img16,lbl8); self.cache_bytes+=nb
            self._stats[wid, 1] += 1
            self._stats[wid, 3] = self.cache_bytes
            self._stats[wid, 4] = len(self.cache)
            return img16, lbl8
        except self._fatal_errors:
            raise
        except Exception as e: print(f"[load err] {path}: {e}", file=sys.stderr, flush=True); return None   # stderr: ranks > 0 have no stdout
    def _post(self, ip, path, train):
        return self.aug(ip) if train else ip
    def volume(self, path):
        d = self._load(path)
        if d is None:
            return None
        img, lbl = d
        return img, lbl, self.get_spacing(path)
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
    def _sample_nnunet(self, img, lbl, key=None):
        """b0 (nnU-Net): with p self.fg_frac centre the patch on a random voxel of a class drawn uniformly from
        the classes present (clamped inside the volume); else a random crop. Class voxel locations are sampled once
        per case (`key`) as in nnU-Net preprocessing, max(10000, 1%) per class; a whole-volume unique + nonzero on
        every patch was 55% of the worker's time (2026-12-21)."""
        locs = self.locs.get(key)
        if locs is None:
            locs = {c: v[torch.randperm(len(v))[:max(10000, -(-len(v) // 100))]].to(torch.int16)
                    for c in range(1, NUM_CLASSES) if len(v := torch.nonzero(lbl == c))}
            if key is not None:
                self.locs[key] = locs
        if not locs or random.random() >= self.fg_frac:
            return self._ext(img, lbl, *self._rc(lbl.shape))
        vox = locs[random.choice(list(locs))]
        c = vox[torch.randint(0, vox.shape[0], (1,)).item()].tolist()
        return self._ext(img, lbl, *(min(max(0, ci - p // 2), max(0, n - p)) for ci, p, n in zip(c, self.psize, lbl.shape)))

    def _sample(self, img, lbl, key=None):
        """v14/v18: 67% guaranteed-FG with small-lesion-safe voxel centering + jitter."""
        if self.recipe == "b0":
            return self._sample_nnunet(img, lbl, key)
        r = random.random()
        if r > self.fg_frac:
            return self._sample_bg(img, lbl) if random.random() < 0.5 \
                   else self._ext(img, lbl, *self._rc(lbl.shape))

        pd, ph, pw = self.psize
        D, H, W = lbl.shape
        rare_targets = []
        if (lbl == ET_LABEL).any():  rare_targets.append(ET_LABEL)
        if (lbl == NET_LABEL).any(): rare_targets.append(NET_LABEL)
        if (lbl == CC_LABEL).any():  rare_targets.append(CC_LABEL)
        target_label = random.choice(rare_targets) if (rare_targets and random.random() < 0.75) else None

        if target_label is not None:
            coords = torch.nonzero(lbl == target_label, as_tuple=False)
        else:
            coords = torch.nonzero(lbl > 0, as_tuple=False)
        if coords.shape[0] == 0:
            coords = torch.nonzero(lbl > 0, as_tuple=False)
        if coords.shape[0] == 0:
            return self._ext(img, lbl, *self._rc(lbl.shape))

        pick = torch.randint(0, coords.shape[0], (1,)).item()
        cz = int(coords[pick, 0].item())
        cy = int(coords[pick, 1].item())
        cx = int(coords[pick, 2].item())

        def _center_jitter(c, p_dim, full_dim):
            max_start = max(0, full_dim - p_dim)
            lo = max(0, c - p_dim + 1)
            hi = min(max_start, c)
            if lo > hi:
                lo = hi = max_start
            jmax = max(0, p_dim // 3)
            jitter = random.randint(-jmax, jmax) if jmax > 0 else 0
            pos = c - (p_dim // 2) + jitter
            return max(lo, min(hi, pos))

        d0 = _center_jitter(cz, pd, D)
        h0 = _center_jitter(cy, ph, H)
        w0 = _center_jitter(cx, pw, W)
        patch_lbl = lbl[d0:d0+pd, h0:h0+ph, w0:w0+pw]
        if target_label == ET_LABEL:
            self._c1h.append(int((patch_lbl == ET_LABEL).sum().item()))
        elif target_label == CC_LABEL:
            self._c4h.append(int((patch_lbl == CC_LABEL).sum().item()))
        return self._ext(img, lbl, d0, h0, w0)
    def _aug(self, img, lbl):
        if self.no_aug:
            return img, lbl
        for id_,ld_ in [(1,0),(2,1),(3,2)]:
            if torch.rand(1)>0.5: img=torch.flip(img,[id_]); lbl=torch.flip(lbl,[ld_])
        return img,lbl
    def __getitem__(self, idx):
        path=self.files[idx//self.pps]
        n_ch = getattr(self, "_in_channels", IN_CHANNELS) + (self.is_train and self.recipe == "b0")   # + head mask
        try:
            d=self._load_raw(path)
            if d is None: return torch.zeros(n_ch,*self.psize),torch.zeros(self.psize,dtype=torch.long)
            img,lbl=d
            if self.is_train:
                ip,lp=self._sample(img,lbl,key=path); ip,lp=self._aug(ip,lp)
                ip=self._post(ip.float(),path,True); lp=lp.long()
                if self.cc_bank and torch.rand(1) < CC_P:
                    own = os.path.splitext(os.path.basename(path))[0]
                    donors = [d for d in self.cc_bank if d["id"] != own]
                    ip, lp = cc_bank.transplant(ip, lp, donors[torch.randint(0, len(donors), (1,)).item()])
            else:
                D,H,W=lbl.shape; pd,ph,pw=self.psize
                md, mh, mw = max(0, D - pd), max(0, H - ph), max(0, W - pw)
                sub = idx % max(1, self.pps)
                if sub == 0 or self.pps <= 1:
                    d0, h0, w0 = md // 2, mh // 2, mw // 2
                else:
                    fracs = (
                        (0.25, 0.25, 0.25),
                        (0.75, 0.75, 0.75),
                        (0.25, 0.75, 0.25),
                        (0.75, 0.25, 0.75),
                        (0.25, 0.25, 0.75),
                        (0.75, 0.75, 0.25),
                        (0.75, 0.25, 0.25),
                        (0.25, 0.75, 0.75),
                    )
                    fd, fh, fw = fracs[(sub - 1) % len(fracs)]
                    d0 = int(round(md * fd)) if md >= 4 else (md if (sub % 2 == 1) else 0)
                    h0 = int(round(mh * fh)) if mh >= 4 else (mh if ((sub // 2) % 2 == 1) else 0)
                    w0 = int(round(mw * fw)) if mw >= 4 else (mw if ((sub // 4) % 2 == 1) else 0)
                ip,lp=self._ext(img,lbl,d0,h0,w0)
                ip=self._post(ip.float(),path,False); lp=lp.long()
            return ip,lp
        except self._fatal_errors:
            raise
        except Exception as e:
            print(f"[getitem err]: {e}", file=sys.stderr, flush=True)
            return torch.zeros(n_ch,*self.psize),torch.zeros(self.psize,dtype=torch.long)


def _patch_val_files(val_f, args):
    """Cases of the in-training patch validation (log use): --patch-val-ids, else the first --patch-val-cases, else all."""
    if ids := getattr(args, "patch_val_ids", None):
        keep = [p for p in val_f if os.path.splitext(os.path.basename(p))[0] in ids.split(",")]
        if len(keep) != len(ids.split(",")):
            raise ValueError(f"--patch-val-ids {ids}: not all in the val split")
        return keep
    return val_f[:getattr(args, "patch_val_cases", None)]


class CacheV2Dataset(ImprovedBraTSDataset):
    _fatal_errors = (ValueError, FileNotFoundError)

    def __init__(self, files, patch_size, patches_per_scan=4, is_training=True, max_cache_gb=12.0, num_workers=1):
        self.stats = {}
        self._clahe_dir = CLAHE_DIR
        self._clahe_mods = tuple(CLAHE_MODS)
        self._in_channels = IN_CHANNELS
        if self._clahe_mods and files:
            c = torch.load(_clahe_path(files[0], clahe_dir=self._clahe_dir, clahe_mods=self._clahe_mods),
                           map_location='cpu', mmap=True, weights_only=False)
            if bad := [m for m in self._clahe_mods if m not in c["mods"]]:
                raise ValueError(f"--clahe-mods {bad} not in sidecar mods {list(c['mods'])}")
        super().__init__(files, patch_size, patches_per_scan, is_training, max_cache_gb, num_workers)

    def _read(self, path):
        c = _v2_case(path, clahe_dir=self._clahe_dir, clahe_mods=self._clahe_mods)
        if c["label"] is None:
            raise ValueError(f"{path}: cache v2 case has no label")
        self.stats[path] = c["stats"]
        img = torch.cat([c["image"].half(), c["mask"][None].half()], dim=0)
        lbl = c["label"].long()
        img, lbl = self._pad(img, lbl)
        return img.half(), lbl.to(torch.uint8), tuple(c["meta"]["spacing"])

    def _post(self, ip, path, train):
        m = ip[-1] > 0.5
        z = normalize(ip[:-1], self.stats[path], m)
        if train and self.recipe == "b0":   # intensity aug on the GPU batch: batch_intensity_aug needs the head mask
            return torch.cat([z, m[None].float()])
        return self.aug(z, fg_mask=m) if train else z

    def volume(self, path):
        d = self._load(path)
        if d is None:
            return None
        img, lbl = d
        return self._post(img, path, False), lbl, self.get_spacing(path)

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
    v16/v18 dual-head:
        Input is a tuple (wt_logit, cls_logit) from the model in eval mode.
        Returns softmax probabilities over the 5 classes (BG, c1, c2, c3, c4).
        When WT_CONDITIONAL_GATING is True, foreground probs are gated by
        wt_p = sigmoid(wt_logit) and bg = 1 - sum(fg), preserving cls_probs[:, 0]
        without amplifying FPs or risking 0/0.
    """
    if isinstance(logits, tuple) and len(logits) == 2:
        wt_logit, cls_logit = logits[0].float(), logits[1].float()   # fp32 even if the model ran under autocast (ADR-001 decision 14)
        cls_probs = F.softmax(cls_logit, dim=1)                    # (B, 5, ...)
        if WT_CONDITIONAL_GATING:
            wt_p = torch.sigmoid(wt_logit)                         # (B, 1, ...)
            fg = (cls_probs[:, 1:] * wt_p).clamp(0.0, 1.0)
            bg = (1.0 - fg.sum(dim=1, keepdim=True)).clamp(0.0, 1.0)
            return torch.cat([bg, fg], dim=1)
        return cls_probs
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
                 use_sigmoid=True, use_et_branch=False, use_cascade=None, grad_idx=()):
        super().__init__()
        self.grad_idx       = tuple(grad_idx)   # data-channel indices whose grad_mag the stem appends (ADR-001)
        # Flags kept for back-compat with run_training / checkpoint loading
        self.use_sigmoid    = True
        self.use_et_branch  = False
        self.use_cascade    = False
        self.training_stage = 2
        self.nc             = nc

        # ── Encoder (unchanged from v15) ──────────────────────────────────────
        self.e1=nn.Sequential(nn.Conv3d(in_ch+len(self.grad_idx),f,3,padding=1,bias=False),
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
        if self.grad_idx: x = torch.cat([x, grad_mag(x[:, list(self.grad_idx)])], 1)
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


def build_model(f=None):
    """The network for the current recipe: UNet3D (v18) or PlainUNet / ResEncUNet (b0) with UNet3D's trainer attributes."""
    if RECIPE != "b0":
        return UNet3D(in_ch=IN_CHANNELS, f=INIT_FILTERS if f is None else f, use_sigmoid=USE_SIGMOID_HEADS,
                      use_et_branch=USE_ET_BRANCH, grad_idx=GRAD_IDX)
    m = ResEncUNet(IN_CHANNELS, NUM_CLASSES) if ARCH == "resencl" else PlainUNet(
        IN_CHANNELS, B0_INIT_FILTERS if f is None else f, PATCH_SIZE, GRAD_IDX, NUM_CLASSES, presence=PRESENCE_HEAD)
    m.proto, m.et_branch, m.cascade_head, m.use_sigmoid, m.training_stage = _NullProto(0), None, None, True, 2
    return m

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
        """logit, tgt: (B, 1, D, H, W). Per-sample present-foreground Dice loss."""
        p = torch.sigmoid(logit).float()
        t = tgt.float()
        dims = (2, 3, 4)
        inter = (p * t).sum(dim=dims)
        denom = p.sum(dim=dims) + t.sum(dim=dims)
        present = t.sum(dim=dims) > 0
        if not present.any():
            return logit.sum() * 0.0
        dice_b = 1.0 - (2.0 * inter + eps) / (denom + eps)
        return dice_b[present].mean()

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
        target_oh: (B, C, D, H, W) one-hot or soft DS target
        Returns mean Dice loss across per-sample present non-BG classes.
        """
        p = F.softmax(logits.float(), dim=1)
        t = target_oh.float()
        dims = (2, 3, 4)
        inter = (p * t).sum(dim=dims)
        p_sum = p.sum(dim=dims)
        t_sum = t.sum(dim=dims)
        present = t_sum[:, 1:] > 0
        if not present.any():
            return logits.sum() * 0.0
        dice_bc = 1.0 - (2.0 * inter[:, 1:] + eps) / (p_sum[:, 1:] + t_sum[:, 1:] + eps)
        return dice_bc[present].mean()

    def _cls_loss_one_scale(self, cls_logits, target_or_probs):
        ce_w = self.ce_w.to(cls_logits.device).float()
        logits_f = cls_logits.float()
        if target_or_probs.ndim == 4:
            target = target_or_probs.long()
            ce_per_vox = F.cross_entropy(logits_f, target, weight=ce_w, reduction='none')
            denom = ce_w[target].sum().clamp(min=1e-8)
            ce = ce_per_vox.sum() / denom
            pt = F.softmax(logits_f, dim=1).gather(1, target.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
            focal_ce = (((1.0 - pt) ** 1.5) * ce_per_vox).sum() / denom
            tgt_oh = F.one_hot(target, NUM_CLASSES).permute(0, 4, 1, 2, 3).float()
            dice = self._cls_dice(logits_f, tgt_oh)
            return (0.5 * ce + 0.5 * focal_ce) + dice
        tgt_probs = target_or_probs.to(device=cls_logits.device, dtype=torch.float32)
        w_b = ce_w.view(1, -1, 1, 1, 1)
        vox_w = (tgt_probs * w_b).sum(dim=1)
        soft_ce = (-(F.log_softmax(logits_f, dim=1) * tgt_probs * w_b).sum(dim=1)).sum() / vox_w.sum().clamp(min=1e-8)
        dice = self._cls_dice(logits_f, tgt_probs)
        return soft_ce + dice

    def _cls_loss_deep_sup(self, cls_logits_list, target):
        base_w = DS_WEIGHTS_CLS if len(cls_logits_list) <= len(DS_WEIGHTS_CLS) else DS_WEIGHTS
        ds_weights = base_w[:len(cls_logits_list)]
        s = sum(ds_weights); ds_weights = [w / s for w in ds_weights]
        tgt_oh = None
        total = 0.
        for i, logits in enumerate(cls_logits_list):
            if logits.shape[2:] != target.shape[1:]:
                if tgt_oh is None:
                    tgt_oh = F.one_hot(target, NUM_CLASSES).permute(0, 4, 1, 2, 3).float()
                tgt = F.adaptive_avg_pool3d(tgt_oh, output_size=logits.shape[2:])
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
        wt_part = self._wt_loss(wt_logit, target)   # kept at weight 0 under b0: DDP needs wt_head in the graph
        if isinstance(cls_out, (list, tuple)):
            cls_part = self._cls_loss_deep_sup(list(cls_out), target)
        else:
            cls_part = self._cls_loss_one_scale(cls_out, target)
        return WT_LOSS_WEIGHT * wt_part + CLS_LOSS_WEIGHT * cls_part


def soft_dice_loss(logits, target, smooth=1e-5, absent_dice=False):
    """nnU-Net MemoryEfficientSoftDiceLoss (batch_dice False, do_bg False) as a loss in [0, 1]: 1 - mean over samples and
    foreground classes of (2I + s) / (P + G + s). A class absent from target and prediction scores 1.
    absent_dice (L probe): for a class with no target voxel s = T, the sample's tumour voxels, so its loss is P / (P + T)
    with a usable gradient (s = 1e-5 leaves ~1e-10). Present classes keep s = smooth."""
    p = F.softmax(logits.float(), 1)[:, 1:]
    g = F.one_hot(target.long(), NUM_CLASSES).movedim(-1, 1)[:, 1:].float()
    dims = tuple(range(2, p.ndim))
    gs = g.sum(dims)
    s = torch.where(gs == 0, gs.sum(1, keepdim=True).clamp_min(1), smooth) if absent_dice else smooth
    dc = (2 * (p * g).sum(dims) + s) / (p.sum(dims) + gs + s).clamp_min(1e-8)
    return 1 - dc.mean()


def naming_loss(logits, target):
    """B (PROBE-PROTOCOL-2): cross-entropy of p(tissue | tumour). The 5-class softmax is p(tumour) * p(tissue | tumour), so the
    softmax over the four tissue logits is that conditional and needs no new layer. Mean over the voxels of a tissue, then
    over the tissues with more than PRESENCE_MIN_VOX voxels in the patch, then over patches (patients)."""
    lp, out = F.log_softmax(logits[:, 1:].float(), 1), []
    for l, t in zip(lp, target):
        ce = [-l[k - 1][m].mean() for k in range(1, NUM_CLASSES) if (m := t == k).sum() > PRESENCE_MIN_VOX]
        out.append(torch.stack(ce).mean() if ce else l.sum() * 0.)
    return torch.stack(out).mean()


class NnUNetLoss(DualHeadSegLoss):
    """b0: nnU-Net DC_and_CE (unweighted CE + soft Dice), deep supervision weights 1/2^i with targets downsampled by
    nearest neighbour. The WT part stays for the (wt, cls) contract; WT_LOSS_WEIGHT is 0 in b0."""
    def _cls_loss_one_scale(self, logits, target):
        loss = F.cross_entropy(logits.float(), target.long()) + soft_dice_loss(logits, target, absent_dice=ABSENT_DICE)
        return loss + naming_loss(logits, target) if NAMING else loss

    def _cls_loss_deep_sup(self, logits_list, target):
        w = [0.5 ** i for i in range(len(logits_list))]
        total = 0.
        for wi, lg in zip(w, logits_list):
            t = target if lg.shape[2:] == target.shape[1:] else \
                F.interpolate(target[:, None].float(), size=lg.shape[2:], mode="nearest-exact")[:, 0].long()
            total = total + wi * self._cls_loss_one_scale(lg, t)
        return total / sum(w)


def presence_target(target):
    """(B, 3) float: does the patch hold more than PRESENCE_MIN_VOX voxels of ET, CC, ED."""
    return torch.stack([((target == c).flatten(1).sum(1) > PRESENCE_MIN_VOX).float() for c in PRESENCE_CLASSES], 1)


def centre_patch(img, mask, size):
    """The `size` patch of img (C, D, H, W) centred on the mean position of mask (volume centre if empty), clamped
    inside the volume and zero-padded if smaller: the view the presence head and the feature probes score."""
    pad = [x for n, p in zip(reversed(mask.shape), reversed(size)) for x in (max(0, p - n) // 2, max(0, p - n) - max(0, p - n) // 2)]
    img, mask = F.pad(img, pad), F.pad(mask, pad)
    c = torch.nonzero(mask).float().mean(0).round().int().tolist() if mask.any() else [n // 2 for n in mask.shape]
    lo = [min(max(0, ci - p // 2), n - p) for ci, p, n in zip(c, size, mask.shape)]
    return img[(slice(None), *(slice(a, a + p) for a, p in zip(lo, size)))]


def hard_case_weights(files, path, weight):
    """Sampling weight per train file: `weight` for the ids under "hard_cases" in the JSON at path, else 1."""
    with open(path, encoding="utf-8") as f:
        hard = set(_json.load(f)["hard_cases"])
    ids = [os.path.splitext(os.path.basename(p))[0] for p in files]
    if extra := sorted(hard - set(ids)):
        raise ValueError(f"hard cases not in the train split: {extra[:5]}")
    return [float(weight) if i in hard else 1.0 for i in ids]


def init_from(model, path):
    """Weights of a snapshot, nothing else (fresh optimizer, schedule, epoch 1). Only the presence head may be new."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    _check_resume_spec(ck.get("flags"))
    miss, unexp = model.load_state_dict(ck["model"], strict=False)
    if bad := [k for k in miss if not k.startswith("pres.")] + list(unexp):
        raise RuntimeError(f"--init-from {path}: state_dict mismatch {bad}")
    print(f"  [INIT] weights from {path} (epoch {ck.get('epoch')}), new: {miss}")


def seed_everything(seed, rank=0):
    """Seed every RNG the run draws from; ranks get different streams (DataLoader workers derive theirs from torch)."""
    s = 1000 * seed + rank
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


# ── Back-compat aliases ───────────────────────────────────────────────────────
class RegionSegLoss(DualHeadSegLoss):
    """v15 alias — v16 uses DualHeadSegLoss but keeps the old class name working."""
    pass


class SegLoss(nn.Module):
    """Wrapper kept for back-compat with run_training / checkpoint code paths."""
    def __init__(self, use_sigmoid=True):
        super().__init__()
        self.reg = NnUNetLoss() if RECIPE == "b0" else DualHeadSegLoss()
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
OFFICIAL_REGIONS = ('WT', 'TC', 'ET', 'NET', 'CC', 'ED')
_REGION_TO_LEGACY = {'ET': 'c1', 'NET': 'c2', 'CC': 'c3', 'ED': 'c4'}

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
def sliding_window_inference(model, volume, patch_size=PATCH_SIZE, overlap=HD95_SLIDING_OVERLAP, device=DEVICE, use_tta=False):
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
                with autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                    raw_out = predict_tta(model, pat) if use_tta else model(pat)
                probs = logits_to_probs(raw_out, use_sigmoid=True)[0].cpu()
                accum[:,d0:d0+pd,h0:h0+ph,w0:w0+pw]+=probs*gauss
                weight_sum[:,d0:d0+pd,h0:h0+ph,w0:w0+pw]+=gauss
    res=accum/weight_sum.clamp(min=1e-8)
    if padD or padH or padW:
        res=res[:,padD//2:padD//2+D,padH//2:padH//2+H,padW//2:padW//2+W]
    return res

def _to_np(t): return t.cpu().numpy() if isinstance(t,torch.Tensor) else t

def remove_small(mask, sz, conn=3):
    arr = _to_np(mask)
    st = ndimage.generate_binary_structure(3, conn)
    lb, n = ndimage.label(arr, structure=st)
    if n == 0:
        return mask
    sizes = np.bincount(lb.ravel())
    keep = sizes >= sz
    keep[0] = False
    clean = keep[lb]
    return torch.from_numpy(clean.astype(arr.dtype)).to(mask.device) if isinstance(mask, torch.Tensor) else clean

def morph_open(mask):
    arr=_to_np(mask); st=ndimage.generate_binary_structure(3,1)
    r=ndimage.binary_opening(arr,structure=st,iterations=1)
    return torch.from_numpy(r.astype(arr.dtype)).to(mask.device) if isinstance(mask,torch.Tensor) else r

def _relabel_to_neighbour(a, comp, sl, k, st, fallback=None):
    """Give component `comp` (inside box `sl` of label map `a`) the most common tumour label touching it (not k).
    No tumour neighbour: `fallback` if given, else unchanged. Ties go to the lower label (bincount argmax)."""
    ring = a[sl][ndimage.binary_dilation(comp, st) & ~comp]
    ring = ring[(ring > 0) & (ring != k)]
    if ring.size:
        a[sl][comp] = np.bincount(ring).argmax()
    elif fallback is not None:
        a[sl][comp] = fallback


def postprocess_labels(a, comp_min=None, vol_min=None, fallback=None):
    """b0 label rule after the WT filter (numpy in, numpy out; the tuner calls this exact function, D-019).
    1. Per class in comp_min order (NET, ET, CC, ED): components under comp_min[c] voxels with a tumour neighbour take
       its most common label. 2. Per class in vol_min: if the class total is under vol_min[c] voxels, every component
       of it takes its neighbour label (no neighbour: fallback[c]). Defaults = the module constants."""
    comp_min = PP_COMP_MIN if comp_min is None else comp_min
    vol_min = PP_VOL_MIN if vol_min is None else vol_min
    fallback = PP_FALLBACK if fallback is None else fallback
    a = a.copy()
    st = ndimage.generate_binary_structure(3, 3)
    for k, t in comp_min.items():
        if t <= 0:
            continue
        lb, _ = ndimage.label(a == k, structure=st)
        sizes = np.bincount(lb.ravel())
        for i, sl in enumerate(ndimage.find_objects(lb), 1):
            if sl is not None and sizes[i] < t:
                sl = tuple(slice(max(0, x.start - 1), x.stop + 1) for x in sl)
                _relabel_to_neighbour(a, lb[sl] == i, sl, k, st)
    for k, v in vol_min.items():
        if v <= 0 or not 0 < (a == k).sum() < v:
            continue
        lb, _ = ndimage.label(a == k, structure=st)
        for i, sl in enumerate(ndimage.find_objects(lb), 1):
            if sl is not None:
                sl = tuple(slice(max(0, x.start - 1), x.stop + 1) for x in sl)
                _relabel_to_neighbour(a, lb[sl] == i, sl, k, st, fallback.get(k, 0))
    return a


def confusion_counts(pred, gt):
    """(NUM_CLASSES, NUM_CLASSES) voxel counts; rows = ground truth, columns = prediction."""
    return torch.bincount(gt.reshape(-1).long() * NUM_CLASSES + pred.reshape(-1).long(),
                          minlength=NUM_CLASSES ** 2).view(NUM_CLASSES, NUM_CLASSES)


@torch.no_grad()
def act_max(model, x):
    """Largest |output| of any conv in one eval forward under the training autocast (NaN counts as inf). fp16 overflows
    at 65504; v18 A0 reached 41,985 at ep16 and diverged at ep17-21."""
    top = [0.0]

    def hook(_m, _i, o):
        top[0] = max(top[0], torch.nan_to_num(o.detach().abs(), nan=float("inf")).max().item())

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d))]
    was = model.training
    model.eval()
    try:
        with autocast(device_type=x.device.type, enabled=x.device.type == "cuda"):
            model(x)
    finally:
        for h in hs:
            h.remove()
        model.train(was)
    return top[0]


def _rot3(a, b, c):
    """Rotation matrix for angles (radians) about the three axes."""
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    rx = torch.tensor([[1.0, 0, 0], [0, ca, -sa], [0, sa, ca]])
    ry = torch.tensor([[cb, 0, sb], [0, 1.0, 0], [-sb, 0, cb]])
    rz = torch.tensor([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1.0]])
    return rx @ ry @ rz


def _warp(x, y, A):
    """Resample images (trilinear) and labels (nearest) through per-sample 3x3 matrices A about the patch centre.
    Outside the patch each image channel takes its patch minimum (the air value of normalize), labels 0."""
    theta = torch.cat([A, A.new_zeros(A.shape[0], 3, 1)], 2).to(x.device, torch.float32)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    lo = x.float().amin(dim=(2, 3, 4), keepdim=True)
    xw = F.grid_sample(x.float() - lo, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + lo
    yw = F.grid_sample(y[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0]
    return xw.to(x.dtype), yw.long()


BATCH_INTENSITY_AUG = IntensityAugmentation(0.3)   # b0: the v18 worker's transforms and p, on the GPU batch


def batch_intensity_aug(x):
    """b0 train batch (B, C+1, ...) with the head mask last -> (B, C, ...) after the per-sample intensity aug inside
    the mask. Moved off the 1-thread DataLoader worker (2026-12-21: ~110 ms of its ~680 ms per patch)."""
    return torch.stack([BATCH_INTENSITY_AUG(s[:-1], fg_mask=s[-1] > 0.5) for s in x])


@torch.no_grad()
def affine_aug(x, y, p_rot=0.2, p_scale=0.2, max_rot=math.pi / 6, scale=(0.7, 1.4)):
    """b0: nnU-Net spatial augmentation on the training device. Per sample: rotation U(-30, 30) deg about each axis with
    p 0.2, one isotropic scale U(0.7, 1.4) with p 0.2.
    ponytail: no larger pre-crop as in nnU-Net, so rotated-in corners are air; nearest labels instead of nnU-Net's
    bilinear one-hot. Add the pre-crop if border artefacts show in the prob maps."""
    A = torch.eye(3).repeat(x.shape[0], 1, 1)
    hit = False
    for b in range(x.shape[0]):
        if random.random() < p_rot:
            A[b] = _rot3(*(random.uniform(-max_rot, max_rot) for _ in range(3)))
            hit = True
        if random.random() < p_scale:
            A[b] = A[b] * random.uniform(*scale)
            hit = True
    return _warp(x, y, A) if hit else (x, y)


def train_batch_aug(x, y):
    """b0 GPU batch: intensity then affine aug (NO_AUG: only drop the head-mask channel)."""
    return (x[:, :-1], y) if NO_AUG else affine_aug(batch_intensity_aug(x), y)


@torch.no_grad()
def postprocess(logits, use_sigmoid=True, already_probs=False):
    """
    v18 dual-head postprocess:
        1. Obtain (B, 5, ...) probabilities (directly if already_probs else logits_to_probs).
        2. argmax -> class prediction in {0,1,2,3,4}.
        3. Filter whole-tumor mask (p > 0) with conn=3 and size >= MIN_COMPONENT_VOXELS;
           preserve sub-class components inside wt_clean without punching holes.
    Returns (pred_label_map, list_of_fp_dicts).
    """
    probs = logits if already_probs else logits_to_probs(logits, use_sigmoid=use_sigmoid)
    pred = torch.argmax(probs, dim=1)
    B = pred.shape[0]
    out, fps = [], []
    for b in range(B):
        p = pred[b].clone()
        fp = {}
        wt_mask = (p > 0)
        if wt_mask.any():
            wt_clean = remove_small(wt_mask, PP_WT_MIN if RECIPE == "b0" else MIN_COMPONENT_VOXELS, conn=3)
            wt_removed = wt_mask & ~wt_clean
            if wt_removed.any():
                for cls in range(1, NUM_CLASSES):
                    cnt = int((wt_removed & (p == cls)).sum().item())
                    if cnt > 0:
                        fp[f'c{cls}'] = cnt
                p[wt_removed] = 0
        if RECIPE == "b0":
            p = torch.from_numpy(postprocess_labels(p.cpu().numpy())).to(p.device)
        out.append(p)
        fps.append(fp)
    return torch.stack(out), fps

def brier(p, l): return float(np.mean((p - l.astype(np.float32)) ** 2))
def ece_fn(p, l, nb=ECE_N_BINS):
    bins = np.linspace(0.0, 1.0, nb + 1)
    e = 0.0
    n = len(p)
    if n == 0:
        return 0.0
    for i in range(nb):
        ib = (p >= bins[i]) & (p <= bins[i + 1] if i == nb - 1 else p < bins[i + 1])
        if ib.sum() > 0:
            e += (ib.sum() / n) * abs(l[ib].mean() - p[ib].mean())
    return float(e)

def _eval_region_lesion_wise(pred_mask, gt_mask, spacing=DEFAULT_VOXEL_SPACING, tol=NSD_TOLERANCE_MM):
    """Strict (D-016, BraTS 2026 PED) metrics from src/metrics/evaluate.py: instance F1 and global Dice/NSD/HD95.
    -1.0 = not scored (both empty: Panoptica NaN), skipped in means. Voxel Dice/recall/precision stay proxies."""
    pred_mask = np.asarray(pred_mask, dtype=bool)
    gt_mask = np.asarray(gt_mask, dtype=bool)
    s = instance_scores(gt_mask, pred_mask, spacing=spacing, nsd_tol_mm=tol)
    size_dice = {'small': [], 'med': [], 'large': []}
    for les in s['lesions']:
        size_dice['small' if les['vox'] < 100 else ('med' if les['vox'] < 1000 else 'large')].append(les['dice'])
    inter, psum, gsum = float((pred_mask & gt_mask).sum()), float(pred_mask.sum()), float(gt_mask.sum())
    u = lambda v: -1.0 if v is None else float(v)  # noqa: E731
    return {
        'f1': u(s['f1']), 'f1ck': u(s['f1_ckpt']), 'gdice': u(s['global_dice']), 'gnsd': u(s['global_nsd']), 'ghd95': u(s['global_hd95']),
        'lesion_recall': s['n_tp'] / s['n_gt'] if s['n_gt'] else -1.0,
        'fp_components': int(s['n_fp']),
        'voxel_dice': 2.0 * inter / (psum + gsum) if psum + gsum else -1.0,
        'voxel_recall': inter / gsum if gsum else -1.0,
        'voxel_precision': inter / psum if psum else (0.0 if gsum else -1.0),
        'size_dice': size_dice,
    }

def _region_masks_from_labels(arr):
    tc = np.zeros_like(arr, dtype=bool)
    for lv in TC_LABELS:
        tc |= (arr == lv)
    return {
        'WT': (arr > 0),
        'TC': tc,
        'ET': (arr == ET_LABEL),
        'NET': (arr == NET_LABEL),
        'CC': (arr == CC_LABEL),
        'ED': (arr == ED_LABEL),
    }

def _eval_single_case_metrics(pred_b, target_b, probs_b=None, spacing=DEFAULT_VOXEL_SPACING):
    pnp = pred_b.detach().cpu().numpy() if isinstance(pred_b, torch.Tensor) else np.asarray(pred_b)
    tnp = target_b.detach().cpu().numpy() if isinstance(target_b, torch.Tensor) else np.asarray(target_b)
    p_masks = _region_masks_from_labels(pnp)
    g_masks = _region_masks_from_labels(tnp)

    case_cd = {}
    case_lm = {}
    for reg in OFFICIAL_REGIONS:
        ev = _eval_region_lesion_wise(p_masks[reg], g_masks[reg], spacing=spacing, tol=NSD_TOLERANCE_MM)
        case_cd[reg] = ev['voxel_dice']
        case_cd[f'{reg}_recall'] = ev['voxel_recall']
        case_cd[f'{reg}_precision'] = ev['voxel_precision']
        for k in ('f1', 'f1ck', 'gdice', 'gnsd'):
            case_cd[f'{reg}_{k}'] = ev[k]
            case_lm[f'{reg}_{k}'] = ev[k]
        case_cd[f'{reg}_lesion_recall'] = ev['lesion_recall']
        case_cd[f'{reg}_fp_components'] = float(ev['fp_components'])

        case_lm[f'{reg}_ghd95'] = ev['ghd95']
        case_lm[f'{reg}_lesion_recall'] = ev['lesion_recall']
        case_lm[f'{reg}_fp_components'] = float(ev['fp_components'])

        if reg in _REGION_TO_LEGACY:
            ck = _REGION_TO_LEGACY[reg]
            case_cd[ck] = ev['voxel_dice']
            case_cd[f'{ck}_recall'] = ev['voxel_recall']
            case_cd[f'{ck}_precision'] = ev['voxel_precision']
            for k in ('f1', 'f1ck', 'gdice', 'gnsd'):
                case_cd[f'{ck}_{k}'] = ev[k]
            case_cd[f'{ck}_lesion_recall'] = ev['lesion_recall']
            case_cd[f'{ck}_fp_components'] = float(ev['fp_components'])

        if reg == 'WT':
            case_lm['fp_components'] = float(ev['fp_components'])
            case_lm['lesion_recall'] = ev['lesion_recall']
            case_lm['wt_nsd'] = ev['gnsd']
            case_lm['dice_small'] = float(np.mean(ev['size_dice']['small'])) if ev['size_dice']['small'] else -1.0
            case_lm['dice_med'] = float(np.mean(ev['size_dice']['med'])) if ev['size_dice']['med'] else -1.0
            case_lm['dice_large'] = float(np.mean(ev['size_dice']['large'])) if ev['size_dice']['large'] else -1.0

    if probs_b is not None:
        p5 = probs_b.detach().float().cpu().numpy()
        wt_p = (1.0 - p5[0]).reshape(-1)
        gw_f = (tnp > 0).reshape(-1).astype(np.float32)
        case_lm['wt_brier'] = brier(wt_p, gw_f)
        case_lm['wt_ece'] = ece_fn(wt_p, gw_f)

        et_p = p5[ET_LABEL].reshape(-1)
        et_f = (tnp == ET_LABEL).reshape(-1).astype(np.float32)
        case_lm['et_brier'] = case_lm['c1_brier'] = brier(et_p, et_f)
        case_lm['et_ece'] = case_lm['c1_ece'] = ece_fn(et_p, et_f)

        cc_p = p5[CC_LABEL].reshape(-1)
        cc_f = (tnp == CC_LABEL).reshape(-1).astype(np.float32)
        case_lm['c3_brier'] = case_lm['cc_brier'] = brier(cc_p, cc_f)
        case_lm['c3_ece'] = case_lm['cc_ece'] = ece_fn(cc_p, cc_f)

        ed_p = p5[ED_LABEL].reshape(-1)
        ed_f = (tnp == ED_LABEL).reshape(-1).astype(np.float32)
        case_lm['c4_brier'] = case_lm['ed_brier'] = brier(ed_p, ed_f)
        case_lm['c4_ece'] = case_lm['ed_ece'] = ece_fn(ed_p, ed_f)

        probs_c = torch.clamp(probs_b.detach().float(), 1e-6, 1.0 - 1e-6)
        ent = -(probs_c * torch.log(probs_c)).sum(dim=0).cpu()
        c4gt = torch.from_numpy(tnp == ED_LABEL)
        if c4gt.any():
            ev_ent = ent[c4gt]
            case_lm['c4_entropy_mean'] = float(ev_ent.mean().item())
            case_lm['c4_unc_frac'] = float((ev_ent > ENTROPY_THRESHOLD).float().mean().item())
        else:
            case_lm['c4_entropy_mean'] = -1.0
            case_lm['c4_unc_frac'] = -1.0
    else:
        for ck in ('wt_brier', 'wt_ece', 'et_brier', 'et_ece', 'c1_brier', 'c1_ece',
                   'c3_brier', 'c3_ece', 'cc_brier', 'cc_ece', 'c4_brier', 'c4_ece',
                   'ed_brier', 'ed_ece', 'c4_entropy_mean', 'c4_unc_frac'):
            case_lm[ck] = -1.0

    valid_reg_dice = [case_cd[r] for r in OFFICIAL_REGIONS if case_cd[r] >= -0.5]
    case_md = float(np.mean(valid_reg_dice)) if valid_reg_dice else 0.0
    return {'dice': case_md, 'class_dice': case_cd, 'lesion': case_lm}

def _aggregate_case_metrics(per_case_list):
    if not per_case_list:
        return 0.0, {}, {}
    cd = {}
    for k in per_case_list[0]['class_dice']:
        vals = [c['class_dice'][k] for c in per_case_list if c['class_dice'].get(k, -9.0) >= -0.5]
        cd[k] = float(np.mean(vals)) if vals else -1.0
    lm = {}
    for k in per_case_list[0]['lesion']:
        vals = [c['lesion'][k] for c in per_case_list if c['lesion'].get(k, -9.0) >= -0.5]
        lm[k] = float(np.mean(vals)) if vals else -1.0
    valid_ds = [cd[r] for r in OFFICIAL_REGIONS if cd.get(r, -1.0) >= -0.5]
    md = float(np.mean(valid_ds)) if valid_ds else 0.0
    return md, cd, lm

@torch.no_grad()
def calculate_metrics(logits_or_pred, target, already_argmaxed=False, use_sigmoid=True,
                      already_probs=False, spacing=DEFAULT_VOXEL_SPACING, return_per_case=False):
    """
    v18: per-case 6-region ('WT', 'TC', 'ET', 'NET', 'CC', 'ED') voxel & lesion-wise
    Dice/NSD/Recall/Precision evaluation (no +1e-5 smoothing, conn=3, native spacing).
    """
    if already_argmaxed:
        pred = logits_or_pred
        probs = None
    elif already_probs:
        probs = logits_or_pred
        pred = torch.argmax(probs, dim=1)
    else:
        probs = logits_to_probs(logits_or_pred, use_sigmoid=use_sigmoid)
        pred = torch.argmax(probs, dim=1)

    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
    if target.ndim == 3:
        target = target.unsqueeze(0)
    if probs is not None and probs.ndim == 4:
        probs = probs.unsqueeze(0)

    per_case_list = []
    for b in range(pred.shape[0]):
        pb = probs[b] if probs is not None else None
        per_case_list.append(_eval_single_case_metrics(pred[b], target[b], probs_b=pb, spacing=spacing))

    md, cd, lm = _aggregate_case_metrics(per_case_list)
    if return_per_case:
        return md, cd, lm, per_case_list
    return md, cd, lm

def _lesion_metrics(pred, target, probs=None, use_sigmoid=True, spacing=DEFAULT_VOXEL_SPACING):
    if probs is not None:
        cases = [_eval_single_case_metrics(pred[b], target[b], probs_b=probs[b], spacing=spacing) for b in range(pred.shape[0])]
        _, _, lm = _aggregate_case_metrics(cases)
        return lm
    _, _, lm = calculate_metrics(pred, target, already_argmaxed=True, use_sigmoid=use_sigmoid, spacing=spacing)
    return lm

def combined_score(cd, lm=None):
    """D-016/D-018 checkpoint score, the one definition in src/metrics/evaluate.checkpoint_score: mean over the 6
    regions of mean(F1 ckpt, global Dice, global NSD), each a case mean that skips not-scored cases (-1.0). F1 ckpt =
    instance F1 with GT specks (<= 10 voxels) as ignore regions; every unmatched prediction stays an FP.
    Nothing scored at all: -1.0, which never beats a best score."""
    src = lm if lm is not None else cd
    def g(r, k):
        v = src.get(f'{r}_{k}', -1.0)
        return None if v < -0.5 else float(v)
    s = checkpoint_score({r: {'f1_ckpt': g(r, 'f1ck'), 'global_dice': g(r, 'gdice'), 'global_nsd': g(r, 'gnsd')}
                          for r in OFFICIAL_REGIONS})
    return -1.0 if s is None else s

def floor_ok(cd, lm=None):
    """
    Require WT_recall >= MIN_WT_RECALL_TO_SAVE (when present), and all present
    sub-classes in ('c1', 'c2', 'c3', 'c4') > MIN_C1_DICE_TO_SAVE, with at least
    one sub-class present.
    """
    wr = cd.get('WT_recall', -1.0)
    if not (wr >= MIN_WT_RECALL_TO_SAVE if wr >= -0.5 else False):
        return False
    any_present = False
    for key in ('c1', 'c2', 'c3', 'c4'):
        v = cd.get(key, -1.0)
        if v >= -0.5:
            any_present = True
            if v <= MIN_C1_DICE_TO_SAVE:
                return False
    return any_present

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
                img_norm, gt_full, _, _ = load_volume(path); gc.collect()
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
                t1c=img_norm[0,d0:d0+pd,h0:h0+ph,w0:w0+pw].numpy()[z_mid]
                t2f=img_norm[2,d0:d0+pd,h0:h0+ph,w0:w0+pw].numpy()[z_mid]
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
def save_embedding_analysis(model, val_loader, epoch, device, max_voxels=None):
    if max_voxels is None:
        max_voxels = EMBED_MAX_VOXELS
    model.eval()
    # v17: track {BG=0, ET_LABEL, CC_LABEL} — three genuinely distinct raw classes.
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
                m = (flat == lab)
                ix=m.nonzero(as_tuple=False).squeeze(1)
                if ix.numel()==0: continue
                take=min(ix.numel(), max(1, max_voxels//6))
                rp=torch.randperm(ix.numel(),device=device)[:take]
                sel=ix[rp]
                buckets[lab].append(fl[sel].cpu().numpy())
        n_seen+=1
        def _npx(bk): return sum(a.shape[0] for a in bk) if bk else 0
        if sum(_npx(buckets[k]) for k in EMBED_LABELS) >= max_voxels:
            break
    names = {EMBED_LABELS[0]:'BG', EMBED_LABELS[1]:f'ET(={ET_LABEL})', EMBED_LABELS[2]:f'CC(={CC_LABEL})'}
    arrs={}
    for k,v in buckets.items():
        if not v: arrs[k]=None
        else: arrs[k]=np.concatenate(v,0)
    have=[k for k in EMBED_LABELS if arrs[k] is not None and len(arrs[k])>2]
    if len(have)<2:
        print(f"  [EMBED] ep{epoch}: insufficient voxels for analysis")
        return {'epoch': epoch, 'n_voxels': 0, 'classes': [names[k] for k in have],
                'cosine_matrix': {}, 'plot_path': None}
    X_list=[]; y_list=[]
    for k in have:
        X_list.append(arrs[k]); y_list.append(np.full(len(arrs[k]),k,dtype=np.int32))
    X=np.concatenate(X_list,0); y=np.concatenate(y_list,0)
    if len(X)>max_voxels:
        ri=np.random.RandomState(42).choice(len(X),max_voxels,replace=False)
        X,y=X[ri],y[ri]
    means={}
    for k in have:
        means[names[k]]=X[y==k].mean(0)
        means[names[k]]=means[names[k]]/(np.linalg.norm(means[names[k]])+1e-8)
    print(f"\n  [EMBED] ep{epoch}  cosine(mean embeddings, decoder d1):")
    keys=list(means.keys())
    cosine_matrix = {}
    for a in keys:
        row=[]
        cosine_matrix[a] = {}
        for b in keys:
            va,vb=means[a],means[b]
            val = float(np.dot(va,vb)/(np.linalg.norm(va)*np.linalg.norm(vb)+1e-8))
            row.append(val)
            cosine_matrix[a][b] = val
        print(f"      {a:<12}  "+'  '.join(f'{x:+.3f}' for x in row))

    plot_path = None
    if _HAS_MPL:
        try:
            from sklearn.decomposition import PCA
            from sklearn.manifold import TSNE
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
            plot_path = fn
            print(f"  [EMBED] saved {fn}")
        except Exception as e:
            print(f"  [EMBED] plot skipped: {e}")

    return {'epoch': epoch, 'n_voxels': int(len(X)), 'classes': keys,
            'cosine_matrix': cosine_matrix, 'plot_path': plot_path}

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
                _gn_ema_state=None, log_batch_interval=None, max_consecutive_ooms=None):
    """
    v14/v18: single coherent region-based loss, no aux losses, no consistency,
    no ET branch. Keeps adaptive grad-norm spike detection with warmup/first-step safety,
    averaged accumulation window loss, tail-flush gradient scaling, and main-process histograms.
    """
    if _gn_ema_state is None:
        _gn_ema_state = {'ema': 1.0, 'seeded': False}
    if log_batch_interval is None:
        log_batch_interval = LOG_BATCH_INTERVAL
    if max_consecutive_ooms is None:
        max_consecutive_ooms = MAX_CONSECUTIVE_OOMS
    gn_ema = float(_gn_ema_state.get('ema', 1.0))
    seeded = bool(_gn_ema_state.get('seeded', False))
    eff_total = total_epochs if (total_epochs is not None and total_epochs > 0) else EPOCHS
    eff_warmup = min(WARMUP_EPOCHS, max(1, eff_total // 6))
    frozen = ([p for n, p in model.named_parameters() if n.removeprefix("module.").startswith(ENCODER)]
              if epoch <= encoder_warmup(eff_total) else [])

    is_tty = sys.stdout.isatty()
    use_amp = (device is not None and getattr(device, "type", "") == "cuda")
    non_blocking = use_amp

    model.train()
    totals = defaultdict(float)
    n_up = 0; n_oom = 0; n_grad_skip = 0; n_nonfinite = 0; data_s = 0.0
    consecutive_oom = 0; accum_pending = 0; accum_loss_sum = 0.0
    last_loss_val = 0.0; last_gn = 0.0
    c1_hist = []; c4_hist = []
    t_ep_start = time.perf_counter()
    try:
        n_batches = len(loader)
    except TypeError:
        n_batches = None

    pbar = tqdm(loader, desc=f"Epoch {epoch:3d} [train]", disable=(not is_tty))
    optimizer.zero_grad(set_to_none=True)

    def _run_optimizer_step(loss_val_scaled, grad_scale=1.0):
        nonlocal gn_ema, seeded, n_up, n_grad_skip, accum_pending, accum_loss_sum, last_gn
        # Before unscale_: a frozen encoder must not trip the inf check either. No grad = SGD skips it: no decay, no momentum.
        # ponytail: its backward still runs (requires_grad=False after the DDP wrap breaks the reducer); 7 of 72 epochs
        for p in frozen:
            p.grad = None
        scaler.unscale_(optimizer)
        if grad_scale != 1.0:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(grad_scale)
        gn = sum(p.grad.data.norm(2).item() ** 2
                 for p in model.parameters() if p.grad is not None) ** 0.5
        if not math.isfinite(gn):
            print(f"\n  [GRAD-GUARD] ep{epoch}: gn=INF (ema={gn_ema:.2f}) — skip")
            scaler.update(); optimizer.zero_grad(set_to_none=True)
            n_grad_skip += 1
        else:
            if not seeded:
                gn_ema = gn
                seeded = True
                spike = False
            else:
                spike = (RECIPE != "b0" and epoch > eff_warmup   # b0: nnU-Net never skips a step, it clips at 12
                         and gn > GRAD_NORM_SPIKE_MULT * gn_ema and gn > GRAD_CLIP)
                if not spike:
                    gn_ema = GRAD_NORM_EMA_ALPHA * gn_ema + (1.0 - GRAD_NORM_EMA_ALPHA) * gn
            if spike:
                print(f"\n  [GRAD-GUARD] ep{epoch}: gn={gn:.2f} (ema={gn_ema:.2f}) — skip")
                scaler.update(); optimizer.zero_grad(set_to_none=True)
                n_grad_skip += 1
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True)
                totals['gn'] += gn
                totals['seg'] += loss_val_scaled
                n_up += 1
        last_gn = gn
        accum_pending = 0
        accum_loss_sum = 0.0
        return gn

    t_data = time.perf_counter()
    for bi, (inputs, targets) in enumerate(pbar):
        data_s += time.perf_counter() - t_data   # time blocked on the DataLoader
        try:
            try:
                inputs  = inputs.to(device, non_blocking=non_blocking)
                targets = targets.to(device, non_blocking=non_blocking)
                if RECIPE == "b0":
                    inputs, targets = train_batch_aug(inputs, targets)
                with autocast(device_type=device.type, enabled=use_amp):
                    outputs, aux = model(inputs, lbl=targets)   # list of DS logits
                    loss = criterion(outputs, targets)
                    if "presence" in aux:
                        loss = loss + F.binary_cross_entropy_with_logits(aux["presence"].float(), presence_target(targets))
                    loss = loss / ACCUM_STEPS
                code = 0 if torch.isfinite(loss) else 1
            except torch.cuda.OutOfMemoryError:
                if not _is_dist():
                    raise
                outputs = loss = None
                code = 2
            codes = _rank_codes(code, device)   # [code] without DDP; with DDP every rank decides the same way
            if 2 in codes:
                raise _SyncedOOM(f"forward OOM on rank(s) {[r for r, c in enumerate(codes) if c == 2]}")

            if any(codes):
                n_nonfinite += 1
                if RANK == 0 or codes[RANK]:
                    _ev(f"  [NONFINITE-LOSS] ep{epoch} bi={bi} ranks={[r for r, c in enumerate(codes) if c]} "
                        f"loss={loss.item()} inputs_finite={torch.isfinite(inputs).all().item()} "
                        f"logits_finite={all(torch.isfinite(t).all().item() for t in [outputs[0], *outputs[1]])} "
                        f"— batch skipped, {accum_pending} pending micro-batch grads dropped")
                optimizer.zero_grad(set_to_none=True)
                accum_pending = 0
                accum_loss_sum = 0.0
                consecutive_oom = 0
                continue

            scaler.scale(loss).backward()
            consecutive_oom = 0
            accum_pending += 1
            accum_loss_sum += float(loss.item()) * ACCUM_STEPS
            last_loss_val = accum_loss_sum / max(1, accum_pending)

            with torch.no_grad():
                c1_cnts = (targets == ET_LABEL).sum(dim=(1, 2, 3))
                c4_cnts = (targets == CC_LABEL).sum(dim=(1, 2, 3))
                for cnt in c1_cnts.tolist():
                    if cnt > 0:
                        c1_hist.append(int(cnt))
                for cnt in c4_cnts.tolist():
                    if cnt > 0:
                        c4_hist.append(int(cnt))

            if accum_pending >= ACCUM_STEPS:
                window_loss = accum_loss_sum / max(1, accum_pending)
                gn = _run_optimizer_step(window_loss, grad_scale=1.0)
                if is_tty:
                    pbar.set_postfix(loss=f'{window_loss:.3f}',
                                     gn=f'{gn:.2f}' if math.isfinite(gn) else 'INF',
                                     ema=f'{gn_ema:.2f}')

            if (not is_tty) and RANK == 0 and (
                bi == 0
                or (log_batch_interval > 0 and (bi + 1) % log_batch_interval == 0)
                or (n_batches is not None and (bi + 1) == n_batches)
            ):
                tot_str = f"/{total_epochs}" if total_epochs else ""
                nb_str = f"/{n_batches}" if n_batches is not None else ""
                gn_str = f"{last_gn:.2f}" if math.isfinite(last_gn) else "INF"
                print(f"[train] ep={epoch}{tot_str} batch={bi+1}{nb_str} bs={inputs.shape[0]} "
                      f"loss={last_loss_val:.4f} gn={gn_str} ema={gn_ema:.2f} "
                      f"lr={optimizer.param_groups[0]['lr']:.2e} "
                      f"elapsed={time.perf_counter()-t_ep_start:.1f}s data_wait={data_s:.1f}s "
                      f"skips(oom/nonfinite/grad)={n_oom}/{n_nonfinite}/{n_grad_skip} {_vram()}")
        except torch.cuda.OutOfMemoryError as e:
            if _is_dist() and not isinstance(e, _SyncedOOM):
                raise RuntimeError(
                    f"backward OOM (or OOM in the optimizer step) on rank {RANK} under DDP: the other ranks may be "
                    f"inside the gradient all-reduce, so this batch cannot be skipped safely. Aborting; the next "
                    f"launch resumes from the last epoch checkpoint."
                ) from e
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            optimizer.zero_grad(set_to_none=True)
            accum_pending = 0
            accum_loss_sum = 0.0
            n_oom += 1
            consecutive_oom += 1
            _ev(f"  [OOM] ep{epoch} bi={bi} skipped (consecutive={consecutive_oom}/{max_consecutive_ooms}) "
                f"input={tuple(inputs.shape)} {_vram()} cause={str(e)[:120]}")
            if consecutive_oom >= max_consecutive_ooms:
                raise RuntimeError(
                    f"Aborting epoch {epoch}: {consecutive_oom} consecutive OutOfMemoryError batches "
                    f"(max={max_consecutive_ooms})"
                )
        finally:
            # Drop this batch's graph before the next forward. A0 ep17: a non-finite-loss batch skipped
            # backward(), its graph (all saved activations) stayed pinned, and every later forward OOM'd.
            outputs = loss = None
            t_data = time.perf_counter()

    if accum_pending > 0:
        window_loss = accum_loss_sum / max(1, accum_pending)
        grad_scale = float(ACCUM_STEPS) / float(accum_pending)
        _run_optimizer_step(window_loss, grad_scale=grad_scale)

    if n_up == 0:
        raise RuntimeError(
            f"Zero optimizer updates completed in epoch {epoch} "
            f"(oom_skipped={n_oom}, grad_skipped={n_grad_skip})"
        )

    _gn_ema_state['ema'] = gn_ema
    _gn_ema_state['seeded'] = seeded
    if _is_dist():   # epoch seg loss over every rank's samples, not rank 0's half (grad norms are already identical)
        t = torch.tensor([totals['seg']], device=device, dtype=torch.float64)
        dist.all_reduce(t)
        totals['seg'] = t.item() / WORLD
    n = max(1, n_up)
    out = {k: v / n for k, v in totals.items()}
    out.update({'meta': 0., 'supcon': 0., 'topo': 0., 'ent': 0.,
                'struct': 0., 'frag': 0., 'et_b': -1., 'consist': -1.,
                'dis': -1., 'aux_scale_ep': 0., 'gn_ema': gn_ema,
                'n_up': n_up, 'n_oom': n_oom, 'n_grad_skip': n_grad_skip,
                'n_nonfinite': n_nonfinite, 'data_s': data_s,
                'c1_hist': c1_hist, 'c4_hist': c4_hist})
    return out

# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def validate_hd95(model, val_files, device, n=None, epoch=0, use_tta=False, dataset_cache=None):
    model.eval()
    eval_files = val_files[:n] if (n is not None and n > 0) else list(val_files)
    print(f"\n  [FULL-VAL ep={epoch}] sliding-window {len(eval_files)} vols (tta={use_tta})…")
    cases = []
    hd_lists = {reg: [] for reg in OFFICIAL_REGIONS}
    n_empty_gt_fp = {reg: 0 for reg in OFFICIAL_REGIONS}
    n_missed_fn = {reg: 0 for reg in OFFICIAL_REGIONS}
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)

    for path in eval_files:
        try:
            if dataset_cache is not None:
                loaded = dataset_cache.volume(path)
                if loaded is None:
                    continue
                img_norm, gt_t, spacing = loaded
            else:
                img_norm, gt_t, spacing = load_volume(path)[:3]
                gc.collect()

            pm = sliding_window_inference(
                model, img_norm, patch_size=PATCH_SIZE,
                overlap=HD95_SLIDING_OVERLAP, device=device, use_tta=use_tta,
            )
            cleaned_t, _ = postprocess(pm.unsqueeze(0), already_probs=True)
            pred_t = cleaned_t[0]
            conf += confusion_counts(pred_t.cpu(), gt_t.cpu())
            cases.append(_eval_single_case_metrics(pred_t, gt_t, probs_b=pm, spacing=spacing))

            pred_np = pred_t.cpu().numpy()
            gt_np = gt_t.cpu().numpy()
            p_masks = _region_masks_from_labels(pred_np)
            g_masks = _region_masks_from_labels(gt_np)
            for reg in OFFICIAL_REGIONS:
                pb = p_masks[reg]
                gb = g_masks[reg]
                n_empty_gt_fp[reg] += int(not gb.any() and pb.any())
                n_missed_fn[reg] += int(gb.any() and not pb.any())
                # strict global HD95 (373 for a miss or FP); both-empty cases are not scored, as in Panoptica
                if cases[-1]['lesion'][f'{reg}_ghd95'] >= -0.5:
                    hd_lists[reg].append(cases[-1]['lesion'][f'{reg}_ghd95'])
        except Exception as e:
            print(f"  [FULL-VAL] {os.path.basename(path)}: {e}")

    full_md, full_cd, full_lm = _aggregate_case_metrics(cases)
    cs = combined_score(full_cd, full_lm)
    fok = floor_ok(full_cd, full_lm)
    summ = {
        'wt_dice': full_cd.get('WT', -1.0),
        'tc_dice': full_cd.get('TC', -1.0),
        'c1_dice': full_cd.get('c1', -1.0),
        'c2_dice': full_cd.get('c2', -1.0),
        'c3_dice': full_cd.get('c3', -1.0),
        'c4_dice': full_cd.get('c4', -1.0),
        'wt_nsd': full_lm.get('WT_gnsd', -1.0),
        'tc_nsd': full_lm.get('TC_gnsd', -1.0),
        'c1_nsd': full_lm.get('ET_gnsd', -1.0),
        'c2_nsd': full_lm.get('NET_gnsd', -1.0),
        'c3_nsd': full_lm.get('CC_gnsd', -1.0),
        'c4_nsd': full_lm.get('ED_gnsd', -1.0),
        'wt_hd95': float(np.mean(hd_lists['WT'])) if hd_lists['WT'] else -1.0,
        'tc_hd95': float(np.mean(hd_lists['TC'])) if hd_lists['TC'] else -1.0,
        'c1_hd95': float(np.mean(hd_lists['ET'])) if hd_lists['ET'] else -1.0,
        'c2_hd95': float(np.mean(hd_lists['NET'])) if hd_lists['NET'] else -1.0,
        'c3_hd95': float(np.mean(hd_lists['CC'])) if hd_lists['CC'] else -1.0,
        'c4_hd95': float(np.mean(hd_lists['ED'])) if hd_lists['ED'] else -1.0,
        'n_empty_gt_fp': n_empty_gt_fp,
        'n_missed_fn': n_missed_fn,
        'dice': full_md,
        'class_dice': full_cd,
        'lesion': full_lm,
        'combined_score': cs,
        'floor_ok': fok,
        'n_cases': len(cases),
    }
    summ['confusion'] = conf.tolist()
    shares = conf[1:].float() / conf[1:].sum(1, keepdim=True).clamp(min=1)
    print("  [CONFUSION] GT -> predicted share BG/ET/NET/CC/ED: " + "  ".join(
        f"{n}=" + "/".join(f"{v:.2f}" for v in row) for n, row in zip(("ET", "NET", "CC", "ED"), shares.tolist())))
    print(f"  [FULL-VAL] n={len(cases)}  CombScore={cs:.4f}  Floor={'✓' if fok else '✗'}  "
          f"WT F1={full_lm.get('WT_f1', -1.0):.4f}  WT gDice={full_lm.get('WT_gdice', -1.0):.4f}  WT gNSD={summ['wt_nsd']:.4f}  "
          f"gHD95={summ['wt_hd95']:.1f}vox")
    for reg, cn in [('WT', 'WT'), ('TC', 'TC'), ('ET', 'c1'), ('NET', 'c2'), ('CC', 'c3'), ('ED', 'c4')]:
        hd_k = {'WT': 'wt_hd95', 'TC': 'tc_hd95', 'ET': 'c1_hd95', 'NET': 'c2_hd95', 'CC': 'c3_hd95', 'ED': 'c4_hd95'}[reg]
        print(f"  [FULL-VAL] {cn}/{reg:<3} F1={full_lm.get(f'{reg}_f1', -1.0):.4f}  F1ck={full_lm.get(f'{reg}_f1ck', -1.0):.4f}  "
              f"gDice={full_lm.get(f'{reg}_gdice', -1.0):.4f}  gNSD={full_lm.get(f'{reg}_gnsd', -1.0):.4f}  "
              f"VoxDice={full_cd.get(reg, -1.0):.4f}  gHD95={summ.get(hd_k, -1.0):.1f}vox  "
              f"fp_empty={n_empty_gt_fp[reg]}  fn_miss={n_missed_fn[reg]}")
    return summ

# ══════════════════════════════════════════════════════════════════════════════
#  PATCH-BASED VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def validate(model, loader, criterion, device, use_tta=False):
    model.eval()
    use_amp = (device is not None and getattr(device, "type", "") == "cuda")
    non_blocking = use_amp
    tot_loss = 0.0
    total_samples = 0
    raw_cases = []
    post_cases = []
    for inputs, targets in tqdm(loader, desc="             [val] ", leave=False, disable=(not sys.stdout.isatty())):
        B = int(inputs.shape[0])
        inputs = inputs.to(device, non_blocking=non_blocking)
        targets = targets.to(device, non_blocking=non_blocking)
        with autocast(device_type=device.type, enabled=use_amp):
            out = predict_tta(model, inputs) if use_tta else model(inputs)
            loss = criterion(out, targets)
        tot_loss += float(loss.item()) * B
        total_samples += B
        _, _, _, r_cases = calculate_metrics(out, targets, use_sigmoid=model.use_sigmoid, return_per_case=True)
        raw_cases.extend(r_cases)
        cleaned, _ = postprocess(out, model.use_sigmoid)
        _, _, _, p_cases = calculate_metrics(cleaned, targets, already_argmaxed=True, use_sigmoid=model.use_sigmoid, return_per_case=True)
        post_cases.extend(p_cases)

    raw_md, raw_cd, raw_lm = _aggregate_case_metrics(raw_cases)
    post_md, post_cd, post_lm = _aggregate_case_metrics(post_cases)
    avg_loss = tot_loss / max(1, total_samples)
    return (
        {'loss': avg_loss, 'dice': raw_md, 'class_dice': raw_cd, 'lesion': raw_lm},
        {'loss': avg_loss, 'dice': post_md, 'class_dice': post_cd, 'lesion': post_lm},
    )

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
    print(f"  EPOCH {epoch:3d}  │  SegLoss={tr.get('seg',0):.4f}  │  LR(next)={lr:.7f}  │  "
          f"GradNorm(mean)={gn:.3f}  GN_EMA={gn_ema:.3f}  │  updates={tr.get('n_up',0)}  "
          f"skips(oom/nonfinite/grad)={tr.get('n_oom',0)}/{tr.get('n_nonfinite',0)}/{tr.get('n_grad_skip',0)}  "
          f"data_wait={tr.get('data_s',0.):.0f}s")
    print(SEP)
    if c4h:  # v17: field name is legacy — actually tracks CC_LABEL sampling hits now
        h=np.array(c4h); pct=(h<MIN_CLASS_VOXELS_C3).mean()*100
        print(f"  [CC audit] N={len(h)}  mean={h.mean():.0f}  med={np.median(h):.0f}  p10={np.percentile(h,10):.0f}  below_floor={pct:.0f}%")
    if c1h:  # v17: field name is legacy — actually tracks ET_LABEL sampling hits now
        h1=np.array(c1h); print(f"  [ET audit] N={len(h1)}  mean={h1.mean():.0f}  med={np.median(h1):.0f}")
    pp=prev_raw
    print(f"  ── RAW {'─'*80}")
    print(f"    WT    Dice={fmt(cd(raw,'WT'))}  Recall={fmt(cd(raw,'WT_recall'))}  Prec={fmt(cd(raw,'WT_precision'))}  {_TR(cd(raw,'WT'),cd(pp,'WT') if pp else None)}")
    print(f"    TC    Dice={fmt(cd(raw,'TC'))}  Recall={fmt(cd(raw,'TC_recall'))}  Prec={fmt(cd(raw,'TC_precision'))}")
    print(f"    c1/ET    Dice={fmt(cd(raw,'c1'))}  Rec={fmt(cd(raw,'c1_recall'))}  Prec={fmt(cd(raw,'c1_precision'))}  Brier={lm(raw,'et_brier'):.4f}  ECE={lm(raw,'et_ece'):.4f}  {_TR(cd(raw,'c1'),cd(pp,'c1') if pp else None)}")
    print(f"    c2/NET   Dice={fmt(cd(raw,'c2'))}  Rec={fmt(cd(raw,'c2_recall'))}  Prec={fmt(cd(raw,'c2_precision'))}")
    print(f"    c3/CC    Dice={fmt(cd(raw,'c3'))}  Rec={fmt(cd(raw,'c3_recall'))}  Prec={fmt(cd(raw,'c3_precision'))}  Brier={lm(raw,'c3_brier'):.4f}  ECE={lm(raw,'c3_ece'):.4f}")
    c4d=cd(raw,'c4')
    print(f"    c4/ED    Dice={fmt(c4d)}  Rec={fmt(cd(raw,'c4_recall'))}  Prec={fmt(cd(raw,'c4_precision'))}  Brier={lm(raw,'c4_brier'):.4f}  ECE={lm(raw,'c4_ece'):.4f}")
    em=lm(raw,'c4_entropy_mean'); uf=lm(raw,'c4_unc_frac')
    if em>=0: print(f"    c4-Confidence H={em:.4f}  unc_frac={uf:.3f}")
    print(f"    FP/case={lm(raw,'fp_components'):.2f}  LesionRec={lm(raw,'lesion_recall'):.3f}  NSD={lm(raw,'wt_nsd'):.3f}")
    print(f"    SizeDice small={lm(raw,'dice_small'):.3f}  med={lm(raw,'dice_med'):.3f}  large={lm(raw,'dice_large'):.3f}")
    cs=combined_score(post['class_dice'], post['lesion']); fok=floor_ok(post['class_dice'], post['lesion']); pp2=prev_post
    print(f"  ── POST {'─'*80}")
    print(f"    WT    Dice={fmt(cd(post,'WT'))}  Recall={fmt(cd(post,'WT_recall'))}  Prec={fmt(cd(post,'WT_precision'))}  {_TR(cd(post,'WT'),cd(pp2,'WT') if pp2 else None)}")
    print(f"    TC    Dice={fmt(cd(post,'TC'))}  Rec={fmt(cd(post,'TC_recall'))}  Prec={fmt(cd(post,'TC_precision'))}")
    print(f"    c1/ET={fmt(cd(post,'c1'))}  c2/NET={fmt(cd(post,'c2'))}  c3/CC={fmt(cd(post,'c3'))}  c4/ED={fmt(cd(post,'c4'))}")
    print(f"    CombScore={cs:.4f}  Floor={'✓' if fok else '✗'}  FP/case={lm(post,'fp_components'):.2f}  LesionRec={lm(post,'lesion_recall'):.3f}  NSD={lm(post,'wt_nsd'):.3f}")
    if hd95:
        print(f"  ── FULL-VOL ({hd95.get('n_cases','?')} vols, score={hd95.get('combined_score',-1):.4f}, floor={'✓' if hd95.get('floor_ok',False) else '✗'}) {'─'*42}")
        hlm = hd95.get('lesion', {})
        for reg, cn, vd_k, hd_k in [
            ('WT', 'WT', 'wt_dice', 'wt_hd95'),
            ('TC', 'TC', 'tc_dice', 'tc_hd95'),
            ('ET', 'c1/ET', 'c1_dice', 'c1_hd95'),
            ('NET', 'c2/NET', 'c2_dice', 'c2_hd95'),
            ('CC', 'c3/CC', 'c3_dice', 'c3_hd95'),
            ('ED', 'c4/ED', 'c4_dice', 'c4_hd95'),
        ]:
            print(f"    {cn:<6}  F1={fmt(hlm.get(f'{reg}_f1',-1.0))}  gDice={fmt(hlm.get(f'{reg}_gdice',-1.0))}  "
                  f"gNSD={fmt(hlm.get(f'{reg}_gnsd',-1.0))}  "
                  f"VoxDice={fmt(hd95.get(vd_k,-1.0))}  gHD95={hd95.get(hd_k,-1.0):.1f}vox")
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
                    history, flags, gn_ema_state=None,
                    lr_plateau_mul=1.0, last_full_val_ep=0):
    p={'epoch':epoch,'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),
       'scheduler_state_dict':sched.state_dict(),'scaler_state_dict':scaler.state_dict(),
       'best_combined_score':best_score,'best_post_dice':best_pd,'best_wt_post':best_wt,
       'best_tc_post':best_tc,'best_prec':best_prec,'patience':pat,'plateau_count':plt_cnt,
       'prev_raw_wt':prw,'history':history,'hnm_state':hard_negative_miner.state_dict(),
       'flags':flags,'gn_ema_state':gn_ema_state or {'ema':1.0,'seeded':False},
       'lr_plateau_mul':float(lr_plateau_mul),'last_full_val_ep':int(last_full_val_ep),'score_def':SCORE_DEF}
    try:
        _safe_save(p,path); sz=os.path.getsize(path)/1e6
        print(f"  [ckpt-local] ep={epoch}  {sz:.1f} MB")
        if DRIVE_CKPT_PATH and os.path.realpath(path) != os.path.realpath(DRIVE_CKPT_PATH):
            try:
                _atomic_copy_file(path, DRIVE_CKPT_PATH)
                print("  [ckpt-drive] ✓")
            except Exception as e:
                print(f"  [WARN] drive: {e}")
    except Exception as e: print(f"  [ERROR] ckpt: {e}")

def _check_resume_spec(ck_flags):
    """Refuse a checkpoint whose input spec differs from the current one; a missing 'input' key means the v1 spec (ADR-001)."""
    ck_spec = (ck_flags or {}).get("input", V1_SPEC)
    if ck_spec != input_spec():
        raise ValueError(f"checkpoint input spec {ck_spec} != current input spec {input_spec()}; refusing to load it")
    if (ck_recipe := (ck_flags or {}).get("recipe", "v18")) != RECIPE:
        raise ValueError(f"checkpoint recipe {ck_recipe!r} != current recipe {RECIPE!r}; refusing to load it")
    if (ck_arch := (ck_flags or {}).get("arch", "plain")) != ARCH:
        raise ValueError(f"checkpoint arch {ck_arch!r} != current arch {ARCH!r}; refusing to load it")

def load_checkpoint(path, model, opt, sched, scaler, device):
    global ENCODER_INIT
    print(f"\n  ══ LOADING {os.path.getsize(path)/1e6:.1f} MB ══")
    ck=torch.load(path,map_location='cpu',weights_only=False)
    _check_resume_spec(ck.get('flags'))   # before load_state_dict(strict=False) half-loads a different stem
    pretrained = bool((ck.get('flags') or {}).get('encoder_init'))
    if ENCODER_INIT and not pretrained:
        raise ValueError(f"--encoder-init given, but {path} is a run without it: use an empty --output-dir")
    ENCODER_INIT = pretrained   # the schedule follows the run, not the resume command

    # v14: load with strict=False so v13 checkpoints (different head shapes)
    # don't crash — but warn loudly.
    msd = ck.get('model_state_dict', ck.get('model', {}))
    miss, unexp = model.load_state_dict(msd, strict=(RECIPE == "b0")); model.to(device)   # b0: no legacy heads, no half-load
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
    gn_ema_state = ck.get('gn_ema_state', {'ema': 1.0, 'seeded': True})
    if 'seeded' not in gn_ema_state:
        gn_ema_state['seeded'] = True
    print(f"  Resumed ep={se}  Best={ck.get('best_combined_score',0.):.4f}  "
          f"GN_EMA={gn_ema_state.get('ema',1.0):.3f}")
    defaults = dict(best_combined_score=0., best_post_dice=0., best_wt_post=0.,
                    best_tc_post=0., best_prec=0., patience=0, plateau_count=0,
                    prev_raw_wt=0., history=[], lr_plateau_mul=1.0, last_full_val_ep=se)
    state_out = {k: ck.get(k, defaults[k]) for k in defaults}
    if ck.get('score_def') != SCORE_DEF:  # best score from another definition: not comparable, start over
        print(f"  [RESUME] best score was {ck.get('score_def', 'pre-D-016')}, now {SCORE_DEF}: best score reset")
        state_out['best_combined_score'] = -1.0
    return se+1, state_out, gn_ema_state

# ══════════════════════════════════════════════════════════════════════════════
#  EXPERIMENT HARNESS
# ══════════════════════════════════════════════════════════════════════════════
def _variant(name, flags, train_f, val_f, n_ep):
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    hard_negative_miner.reset()
    ds_cls = CacheV2Dataset if CACHE_VERSION == "v2" else ImprovedBraTSDataset
    tds=ds_cls(train_f,PATCH_SIZE,MINI_PATCHES_TRAIN,True,MINI_CACHE_GB)
    vds=ds_cls(val_f,  PATCH_SIZE,MINI_PATCHES_VAL,  False,min(3.,MINI_CACHE_GB))
    tld=DataLoader(tds,batch_size=BATCH_SIZE,shuffle=True, num_workers=0,drop_last=True)
    vld=DataLoader(vds,batch_size=BATCH_SIZE,shuffle=False,num_workers=0)
    model=build_model(MINI_INIT_FILTERS).to(DEVICE)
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
        sc=combined_score(post['class_dice'], post['lesion']); c3=post['class_dice'].get('c3',-1.)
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
            img, lbl, _, _ = load_volume(path); gc.collect()
            D,H,W=lbl.shape; pd,ph,pw=PATCH_SIZE
            d0,h0,w0=max(0,(D-pd)//2),max(0,(H-ph)//2),max(0,(W-pw)//2)
            ip=img[:,d0:d0+pd,h0:h0+ph,w0:w0+pw].unsqueeze(0).to(device)
            lp=lbl[d0:d0+pd,h0:h0+ph,w0:w0+pw].numpy()
            probs=logits_to_probs(model(ip),model.use_sigmoid)[0].cpu().numpy().astype(np.float32)
            cn=os.path.splitext(os.path.basename(path))[0]
            np.save(os.path.join(PROB_MAP_SAVE_DIR,f"ep{epoch:03d}_{cn}_probs.npy"),probs)
            np.save(os.path.join(PROB_MAP_SAVE_DIR,f"ep{epoch:03d}_{cn}_gt.npy"),lp)
        except Exception as e: print(f"  [ProbMap] {e}")

def parse_exclude_ids(raw_values) -> list[str]:
    if raw_values is None:
        return list(DEFAULT_EXCLUDE_IDS)
    if isinstance(raw_values, str):
        raw_values = [raw_values]
    out = []
    seen = set()
    for item in raw_values:
        if not item:
            continue
        for tok in str(item).split(","):
            tok = tok.strip()
            if not tok:
                continue
            canon = tok if tok.endswith(".pt") else f"{tok}.pt"
            if canon not in seen:
                seen.add(canon)
                out.append(canon)
    return out


def load_or_create_splits(all_files, splits_path, exclude_ids, max_scans=None, test_size=0.15, seed=42):
    all_files = sorted(all_files, key=os.path.basename)
    exclude_set = set(parse_exclude_ids(exclude_ids))
    by_name = {os.path.basename(p): p for p in all_files}
    by_name.update({k.removesuffix(".pt"): p for k, p in by_name.items()})  # split ids may omit .pt

    if splits_path and os.path.exists(splits_path) and os.path.getsize(splits_path) > 0:
        with open(splits_path, "r", encoding="utf-8") as f:
            data = _json.load(f)
        train_ids = list(data["train_ids"])
        val_ids = list(data["val_ids"])
        overlap = set(train_ids) & set(val_ids)
        if overlap:
            raise ValueError(f"Train/val split leakage detected in {splits_path}: {sorted(overlap)}")
        bad_excl = [i for i in (train_ids + val_ids) if i.removesuffix(".pt") + ".pt" in exclude_set]
        if bad_excl:
            raise ValueError(f"Excluded scan ID(s) found in locked split {splits_path}: {bad_excl}")
        n_split = len(train_ids) + len(val_ids)
        if max_scans is not None and max_scans != n_split:
            raise ValueError(
                f"--max-scans={max_scans} mismatches locked split size={n_split} in {splits_path}"
            )
        if data.get("max_scans") is not None and max_scans is None and len(all_files) > data.get("n_total", n_split):
            raise ValueError(
                f"Locked split {splits_path} was created with max_scans={data.get('max_scans')} "
                f"(n_total={data.get('n_total')}), cannot silently reuse for full run ({len(all_files)} scans)"
            )
        missing = [i for i in (train_ids + val_ids) if i not in by_name]
        if missing:
            raise FileNotFoundError(f"Split {splits_path} references missing scans: {missing}")
        train_f = [by_name[i] for i in train_ids]
        val_f = [by_name[i] for i in val_ids]
        print(f"  [SPLITS] Loaded locked split {splits_path} (train={len(train_f)}, val={len(val_f)})")
        return train_f, val_f

    selected = all_files[:max_scans] if max_scans is not None else list(all_files)
    if len(selected) < 2:
        raise ValueError(f"Need at least 2 valid scans to split, found {len(selected)}")
    train_f, val_f = train_test_split(selected, test_size=test_size, random_state=seed)
    payload = {
        "version": 1,
        "seed": seed,
        "test_size": test_size,
        "excluded_ids": sorted(exclude_set),
        "max_scans": max_scans,
        "n_total": len(selected),
        "n_train": len(train_f),
        "n_val": len(val_f),
        "train_ids": [os.path.basename(p) for p in train_f],
        "val_ids": [os.path.basename(p) for p in val_f],
    }
    if splits_path:
        _atomic_write_json(splits_path, payload)
        print(f"  [SPLITS] Created locked split {splits_path} (train={len(train_f)}, val={len(val_f)})")
    return train_f, val_f


def stage_files_locally(files, stage_dir) -> list[str]:
    if not files:
        return []
    os.makedirs(stage_dir, exist_ok=True)
    if os.path.realpath(os.path.dirname(files[0])) == os.path.realpath(stage_dir):
        print(f"  [STAGE-LOCAL] source already in {stage_dir}; skipping copy ({len(files)} files)")
        return list(files)

    t0 = time.perf_counter()
    to_copy = []
    already_staged = []
    for src in files:
        dst = os.path.join(stage_dir, os.path.basename(src))
        src_sz = os.path.getsize(src)
        if os.path.exists(dst) and os.path.getsize(dst) == src_sz and src_sz > 0:
            already_staged.append((src, dst))
        else:
            to_copy.append((src, dst))

    bytes_needed = sum(os.path.getsize(src) for src, _ in to_copy)
    if bytes_needed > 0:
        free_bytes = _shutil.disk_usage(stage_dir).free
        margin = min(2 * 1024**3, max(1024**2, int(0.10 * bytes_needed)))
        if free_bytes < bytes_needed + margin:
            raise RuntimeError(
                f"Insufficient disk space in {stage_dir}: need {(bytes_needed + margin)/1024**3:.2f} GB "
                f"(files={bytes_needed/1024**3:.2f} GB + margin={margin/1024**3:.2f} GB), "
                f"available={free_bytes/1024**3:.2f} GB"
            )

    for src, dst in to_copy:
        _atomic_copy_file(src, dst)

    total_bytes = sum(os.path.getsize(os.path.join(stage_dir, os.path.basename(p))) for p in files)
    elapsed = time.perf_counter() - t0
    print(f"  [STAGE-LOCAL] dir={stage_dir} copied={len(to_copy)} skipped={len(already_staged)} "
          f"total={len(files)} size={total_bytes/1024**3:.2f}GB elapsed={elapsed:.1f}s")
    return [os.path.join(stage_dir, os.path.basename(p)) for p in files]


def build_resume_command(args, data_dir=None) -> str:
    orig_data_dir = data_dir if data_dir is not None else getattr(args, "data_dir", DATA_DIR)
    parts = ["python", "-m", "src.train"]
    if getattr(args, "config", None):
        parts.extend(["--config", shlex.quote(args.config)])
    if getattr(args, "cache", "v1") != "v1":
        parts.extend(["--cache", str(args.cache)])
    if getattr(args, "clahe_dir", None):
        parts.extend(["--clahe-dir", shlex.quote(args.clahe_dir)])
    if getattr(args, "clahe_mods", ""):
        parts.extend(["--clahe-mods", shlex.quote(args.clahe_mods)])
    if getattr(args, "grad_channels", ""):
        parts.extend(["--grad-channels", shlex.quote(args.grad_channels)])
    if getattr(args, "snapshot_every", 5) != 5:
        parts.extend(["--snapshot-every", str(args.snapshot_every)])
    parts.extend(["--data-dir", shlex.quote(orig_data_dir)])
    if getattr(args, "output_dir", None):
        parts.extend(["--output-dir", shlex.quote(args.output_dir)])
    if getattr(args, "local_ckpt_dir", None):
        parts.extend(["--local-ckpt-dir", shlex.quote(args.local_ckpt_dir)])
    epochs_val = getattr(args, "epochs", None)
    if epochs_val is not None:
        parts.extend(["--epochs", str(epochs_val)])
    if getattr(args, "max_scans", None) is not None:
        parts.extend(["--max-scans", str(args.max_scans)])
    if getattr(args, "batch_size", BATCH_SIZE) != 2:
        parts.extend(["--batch-size", str(args.batch_size)])
    if getattr(args, "accum_steps", ACCUM_STEPS) != 3:
        parts.extend(["--accum-steps", str(args.accum_steps)])
    if getattr(args, "num_workers", NUM_WORKERS) != 1:
        parts.extend(["--num-workers", str(args.num_workers)])
    if getattr(args, "cache_size_gb", CACHE_SIZE_GB) != 100.0:
        parts.extend(["--cache-size-gb", str(args.cache_size_gb)])
    hd95_iv = getattr(args, "hd95_interval", None)
    parts.extend(["--hd95-interval", str(hd95_iv if hd95_iv is not None else HD95_EVAL_INTERVAL)])
    if getattr(args, "full_val_interval", None) is not None:
        parts.extend(["--full-val-interval", str(args.full_val_interval)])
    if getattr(args, "full_val_max_cases", None) is not None:
        parts.extend(["--full-val-max-cases", str(args.full_val_max_cases)])
    if getattr(args, "skip_ep1_hd95", False):
        parts.append("--skip-ep1-hd95")
    if getattr(args, "prob_map_interval", PROB_MAP_INTERVAL) != 5:
        parts.extend(["--prob-map-interval", str(args.prob_map_interval)])
    raw_excl = getattr(args, "exclude_ids", None)
    if raw_excl is not None:
        parsed_excl = parse_exclude_ids(raw_excl)
        if not parsed_excl:
            parts.extend(["--exclude-ids", '""'])
        else:
            parts.extend(["--exclude-ids", shlex.quote(",".join(parsed_excl))])
    if getattr(args, "splits_file", None):
        parts.extend(["--splits-file", shlex.quote(args.splits_file)])
    if getattr(args, "stage_local", False):
        parts.append("--stage-local")
        if getattr(args, "stage_dir", None):
            parts.extend(["--stage-dir", shlex.quote(args.stage_dir)])
    if getattr(args, "calibrate_l4", False):
        parts.append("--calibrate-l4")
    if getattr(args, "no_early_stopping", False):
        parts.append("--no-early-stopping")
    else:
        parts.extend(["--early-stopping-patience", str(getattr(args, "early_stopping_patience", EARLY_STOPPING_PATIENCE))])
    if getattr(args, "slow_epoch_threshold_min", 0.0) > 0:
        parts.extend(["--slow-epoch-threshold-min", str(args.slow_epoch_threshold_min)])
    if getattr(args, "embed_analysis_every", EMBED_ANALYSIS_EVERY) != 6:
        parts.extend(["--embed-analysis-every", str(args.embed_analysis_every)])
    if getattr(args, "embed_max_voxels", EMBED_MAX_VOXELS) != 4096:
        parts.extend(["--embed-max-voxels", str(args.embed_max_voxels)])
    if getattr(args, "log_batch_interval", LOG_BATCH_INTERVAL) != 20:
        parts.extend(["--log-batch-interval", str(args.log_batch_interval)])
    if getattr(args, "metrics_file", None):
        parts.extend(["--metrics-file", shlex.quote(args.metrics_file)])
    if getattr(args, "pid_file", None):
        parts.extend(["--pid-file", shlex.quote(args.pid_file)])
    if getattr(args, "status_file", None):
        parts.extend(["--status-file", shlex.quote(args.status_file)])
    return " ".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════
def run_training(train_f, val_f, flags=None, args=None):
    global USE_SIGMOID_HEADS,USE_ET_BRANCH,USE_CONSISTENCY,USE_ET_CURRICULUM
    global RESUME_FROM_CHECKPOINT, RESUME_CHECKPOINT_PATH
    if flags:
        USE_SIGMOID_HEADS=flags.get('sig',USE_SIGMOID_HEADS)
        USE_ET_BRANCH    =flags.get('etb',USE_ET_BRANCH)
        USE_CONSISTENCY  =flags.get('con',USE_CONSISTENCY)
        USE_ET_CURRICULUM=flags.get('cur',USE_ET_CURRICULUM)

    configure_runtime(DEVICE)
    if SEED is not None:
        seed_everything(SEED, RANK)
    no_resume = getattr(args, "no_resume", False) if args is not None else False
    if no_resume:
        RESUME_FROM_CHECKPOINT = False
        RESUME_CHECKPOINT_PATH = LOCAL_CKPT_PATH
    else:
        _rp = _find_resume_checkpoint(LOCAL_CKPT_PATH, DRIVE_CKPT_PATH)
        RESUME_FROM_CHECKPOINT = _rp is not None
        RESUME_CHECKPOINT_PATH = _rp or LOCAL_CKPT_PATH
        if _rp and getattr(args, "init_from", None):
            raise ValueError(f"--init-from given, but the run would resume from {_rp}: use an empty --output-dir")

    print(f"\n  Flags: sigmoid={USE_SIGMOID_HEADS}  et_branch={USE_ET_BRANCH}  "
          f"consistency={USE_CONSISTENCY}  curriculum={USE_ET_CURRICULUM}")
    print(f"  Hyperparams: LR={INITIAL_LR}  WD={WEIGHT_DECAY}  WARMUP={0 if RECIPE == 'b0' else WARMUP_EPOCHS}  GRAD_CLIP={GRAD_CLIP}  "
          f"PATCH={PATCH_SIZE}  BATCH={BATCH_SIZE}x{ACCUM_STEPS}accum x{WORLD}rank  INIT_FILTERS={B0_INIT_FILTERS if RECIPE == 'b0' else INIT_FILTERS}  "
          f"IN_CHANNELS={IN_CHANNELS}  GRAD_IDX={GRAD_IDX}  CLAHE_MODS={CLAHE_MODS}  TTA={USE_TTA}")
    total_cache_lim = _safe_cache_limit(CACHE_SIZE_GB, num_workers=1) / WORLD   # every rank sees the same free RAM
    # 39 val cases ~2.1 GB: 0.20 of Kaggle's 9.55 GB/rank (1.9 GB) made the LRU miss every read (b0 smoke 2026-12-21)
    val_cache_gb = min(4.0, 0.30 * total_cache_lim)
    train_cache_gb = max(0.5, total_cache_lim - val_cache_gb)
    ds_cls = CacheV2Dataset if CACHE_VERSION == "v2" else ImprovedBraTSDataset
    print("  [Train Dataset]")
    tds=ds_cls(train_f,PATCH_SIZE,PATCHES_PER_SCAN_TRAIN,True,train_cache_gb,num_workers=NUM_WORKERS)
    print("  [Val Dataset]")
    vds=ds_cls(_patch_val_files(val_f, args),  PATCH_SIZE,PATCHES_PER_SCAN_VAL,  False,val_cache_gb,num_workers=0)

    hard_file = getattr(args, "hard_cases", None)
    hard_w = hard_case_weights(train_f, hard_file, args.hard_weight) if hard_file else None
    if hard_w:
        print(f"  [S] {sum(w != 1 for w in hard_w)} hard-negative cases drawn x{args.hard_weight:g}")

    def mk_loader(ds, sh, dl=False, nw=None):
        if len(ds) == 0:
            raise ValueError("Cannot create DataLoader for empty dataset")
        n_workers = NUM_WORKERS if nw is None else nw
        pin_mem = (DEVICE.type == 'cuda')
        smp = (_ShardSampler(len(ds.files), ds.pps, RANK, WORLD, seed=1000 * (SEED or 0), weights=hard_w)
               if ds.is_train and (_is_dist() or hard_w) else None)
        kw = dict(batch_size=BATCH_SIZE, shuffle=sh and smp is None, sampler=smp, num_workers=0,
                  pin_memory=pin_mem, drop_last=dl)
        if n_workers > 0:
            try:
                # cores shared by every rank's workers + main processes
                n_thr = max(1, min(4, (os.cpu_count() or 2) // (WORLD * (n_workers + 1))))
                ld = DataLoader(ds, **{**kw, 'num_workers': n_workers, 'persistent_workers': True, 'prefetch_factor': 2,
                                       'worker_init_fn': functools.partial(_worker_threads, n_thr)})
                _it = iter(ld)
                del _it
                print(f"  DataLoader[{'train' if ds.is_train else 'val'}] workers={n_workers} threads/worker={n_thr} "
                      f"persistent=True prefetch=2 sampler={'shard' if smp else 'shuffle'} ✓")
                return ld
            except Exception as e:
                print(f"  DataLoader fallback workers=0 ({e})")
        print(f"  DataLoader[{'train' if ds.is_train else 'val'}] workers=0 (main process)")
        return DataLoader(ds, **kw)

    tld=mk_loader(tds,True,True); vld=mk_loader(vds,False,False,nw=0)
    prev_t_stats = tds.get_cache_stats()
    prev_v_stats = vds.get_cache_stats()
    print(f"\n  Train={len(tld)} batches  Val={len(vld)} batches")
    model=build_model().to(DEVICE)
    print(f"  Params: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")

    _aux_ids = set()
    for mod in [model.proto, model.et_branch, model.cascade_head]:
        if mod is not None:
            _aux_ids.update(id(p) for p in mod.parameters())
    _main_params = [p for p in model.parameters() if p.requires_grad and id(p) not in _aux_ids]
    _aux_params  = [p for p in model.parameters() if p.requires_grad and id(p) in _aux_ids]
    param_groups = [
        {'params': _main_params, 'lr': INITIAL_LR},
        {'params': _aux_params,  'lr': INITIAL_LR * AUX_LR_SCALE, 'name': 'aux'}
    ]
    if RECIPE == "b0":   # nnUNetTrainer optimizer
        opt = optim.SGD(param_groups, lr=INITIAL_LR, momentum=0.99, nesterov=True, weight_decay=WEIGHT_DECAY)
    elif DEVICE.type == 'cuda':
        try:
            opt = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY, fused=True)
        except (TypeError, RuntimeError):
            opt = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    else:
        opt = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)

    eff_wm = min(WARMUP_EPOCHS, max(1, EPOCHS // 6))
    plateau_state = {'mul': 1.0}
    def base_lr_factor(ep):
        if RECIPE == "b0":
            return b0_lr(ep, EPOCHS)
        if ep < eff_wm:
            return (ep + 1) / eff_wm
        return LR_MIN_FACTOR + (1.0 - LR_MIN_FACTOR) * 0.5 * (1.0 + float(np.cos(np.pi * (ep - eff_wm) / max(1, EPOCHS - eff_wm))))
    def lrf_main(ep): return base_lr_factor(ep) * plateau_state['mul']
    def lrf_aux(ep):  return base_lr_factor(ep)
    lr_lambdas = [lrf_main, lrf_aux] if len(opt.param_groups) > 1 else [lrf_main]
    sched=optim.lr_scheduler.LambdaLR(opt, lr_lambdas)
    crit=SegLoss(USE_SIGMOID_HEADS).to(DEVICE); scaler=_make_grad_scaler(DEVICE)
    print(f"  Recipe={RECIPE}  model={type(model).__name__}  opt={type(opt).__name__}  loss={type(crit.reg).__name__}  "
          f"LR={INITIAL_LR} ({'poly 0.9' if RECIPE == 'b0' else 'warmup+cosine+plateau'})  GRAD_CLIP={GRAD_CLIP}  "
          f"WT_LOSS_W={WT_LOSS_WEIGHT}  gate={WT_CONDITIONAL_GATING}")
    start=1; best_score=-1.0; best_pd=0.; best_wt=0.; best_tc=0.; best_prec=0.
    pat=0; plt_cnt=0; prw=0.; prev_raw=None; prev_post=None; history=[]; last_hd95=None
    last_full_val_ep = start - 1
    gn_ema_state={'ema': 1.0, 'seeded': False}   # [V13-2] persists across epochs
    flags_cur={'sig':USE_SIGMOID_HEADS,'etb':USE_ET_BRANCH,'con':USE_CONSISTENCY,
               'cur':USE_ET_CURRICULUM,'cascade':USE_CASCADE_REFINE,'two_stage':USE_TWO_STAGE_SCHED,
               'input':input_spec(),'recipe':RECIPE,'presence':PRESENCE_HEAD,'absent_dice':ABSENT_DICE,'naming':NAMING,'cc_bank':CC_BANK is not None,'seed':SEED,'arch':ARCH}

    if RESUME_FROM_CHECKPOINT:
        start,st,gn_ema_state=load_checkpoint(RESUME_CHECKPOINT_PATH,model,opt,sched,scaler,DEVICE)
        best_score=st['best_combined_score']; best_pd=st['best_post_dice']
        best_wt=st['best_wt_post']; best_tc=st['best_tc_post']; best_prec=st['best_prec']
        pat=st['patience']; plt_cnt=st['plateau_count']; prw=st['prev_raw_wt']; history=st['history']
        plateau_state['mul'] = float(st.get('lr_plateau_mul', 1.0))
        last_full_val_ep = int(st.get('last_full_val_ep', start - 1))
        # The best file is written before the epoch's resume checkpoint. A kill in between leaves it ahead of the
        # checkpoint's best_score: keep the higher one so the re-run epoch cannot replace it with a worse model.
        if os.path.exists(MODEL_SAVE_PATH):
            fb = torch.load(MODEL_SAVE_PATH, map_location='cpu', weights_only=False)
            file_best = float(fb.get('combined_score', -1.0)) if fb.get('score_def') == SCORE_DEF else -1.0
            if fb.get('score_def') != SCORE_DEF:  # the next best save would overwrite it: keep a copy
                keep = MODEL_SAVE_PATH[:-3] + f"_{fb.get('score_def', 'pre_d016')}.pt"
                if not os.path.exists(keep):
                    _shutil.copy2(MODEL_SAVE_PATH, keep)
                    print(f"  [RESUME] best file scored under another definition: kept as {keep}")
            if file_best > best_score:
                print(f"  [RESUME] best file score {file_best:.4f} > checkpoint best {best_score:.4f}: keeping the file's")
                best_score = file_best
    elif getattr(args, "init_from", None):
        init_from(model, args.init_from)
    elif getattr(args, "encoder_init", None):
        print(f"  [E] {load_encoder(model, args.encoder_init)} encoder tensors from {args.encoder_init}")
    flags_cur['encoder_init'] = ENCODER_INIT   # after the resume load, which may set it
    train_model = _ddp(model)   # after the resume load; DDP broadcasts rank 0's weights to the other ranks

    full_interval = HD95_EVAL_INTERVAL if FULL_VAL_INTERVAL is None else FULL_VAL_INTERVAL
    raw_max_cases = HD95_EVAL_N_CASES if FULL_VAL_MAX_CASES is None else FULL_VAL_MAX_CASES
    full_max_cases = raw_max_cases if (raw_max_cases is not None and raw_max_cases > 0) else None
    full_val_active = (full_interval is not None and full_interval > 0)

    started_at = _utc_now_iso()
    if RANK == 0:
        _atomic_write_text(PID_PATH, f"{os.getpid()}\n")

    def _write_status(status_val, **extra):
        if RANK != 0:   # rank 0 owns every run file
            return
        st_obj = {
            "status": status_val,
            "pid": os.getpid(),
            "started_at": started_at,
            "updated_at": _utc_now_iso(),
            "epoch": extra.pop("epoch", start - 1),
            "total_epochs": EPOCHS,
            "best_score": float(extra.pop("best_score", best_score)),
            "last_epoch_seconds": float(extra.pop("last_epoch_seconds", 0.0)),
            "device": str(DEVICE),
        }
        st_obj.update(extra)
        _atomic_write_json(STATUS_PATH, st_obj)

    _write_status("running", epoch=start - 1, best_score=best_score, last_epoch_seconds=0.0)

    print(f"\n  Start ep={start}→{EPOCHS}  │  cache={CACHE_VERSION}  │  "
          f"CombScore = evaluate.checkpoint_score: mean over 6 regions of mean(F1, global Dice, global NSD), "
          f"both-empty not scored ({SCORE_DEF})")
    print(f"  BATCH_SIZE={BATCH_SIZE}  ACCUM_STEPS={ACCUM_STEPS}  ranks={WORLD}  "
          f"(effective batch={BATCH_SIZE*ACCUM_STEPS*WORLD})  │  "
          f"full-val every {full_interval if full_val_active else 0} ep (best ckpt = best full-val CombScore)")
    print(f"  Heads: WT (1-ch sigmoid) + CLS (5-ch softmax) with separate refinement")
    print(f"  Floor (informational): WT_recall≥{MIN_WT_RECALL_TO_SAVE}  AND  c1..c4 Dice>{MIN_C1_DICE_TO_SAVE} when present  │  "
          f"ET_LABEL={ET_LABEL}  NET_LABEL={NET_LABEL}  CC_LABEL={CC_LABEL}  ED_LABEL={ED_LABEL}  TC_LABELS={TC_LABELS}")
    print(f"  CE class weights: {'none (nnU-Net)' if RECIPE == 'b0' else CLS_CE_WEIGHTS}  │  WT_W={WT_LOSS_WEIGHT}  CLS_W={CLS_LOSS_WEIGHT}")

    last_ep = start - 1
    last_epoch_seconds = 0.0
    act_x = None   # fixed val patch for [ACT]
    epoch_durations = []
    completion_reason = "completed_epochs"
    os.makedirs(os.path.dirname(METRICS_PATH) or ".", exist_ok=True)

    try:
        for epoch in range(start, EPOCHS + 1):
            last_ep = epoch
            if DEVICE.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(DEVICE)
            t_ep_start = time.perf_counter()
            if ENCODER_INIT and epoch in (start, (w := encoder_warmup(EPOCHS)) + 1, 2 * w + 1):
                print(f"  [E] ep={epoch}: {'decoder only' if epoch <= w else 'whole network' if epoch <= 2 * w else 'poly'}, "
                      f"lr={opt.param_groups[0]['lr']:.2e}")

            stg = get_training_stage(epoch, EPOCHS)
            tds.set_epoch(epoch, curriculum=USE_ET_CURRICULUM, training_stage=stg)
            if hasattr(tld.sampler, 'set_epoch'):
                tld.sampler.set_epoch(epoch)
            if hasattr(model, 'training_stage'): model.training_stage = stg
            aux_scale = min(1., (epoch - 1) / max(1, AUX_WARMUP_EPOCHS))

            t_tr_start = time.perf_counter()
            tr = train_epoch(train_model, tld, opt, crit, scaler, DEVICE, epoch, USE_ET_BRANCH, USE_CONSISTENCY,
                             total_epochs=EPOCHS, _gn_ema_state=gn_ema_state,
                             log_batch_interval=LOG_BATCH_INTERVAL,
                             max_consecutive_ooms=MAX_CONSECUTIVE_OOMS)
            train_seconds = time.perf_counter() - t_tr_start
            check_skip_rate(tr['n_nonfinite'], len(tld))
            if RANK != 0:   # rank 0 validates, logs and saves; the other ranks wait for its LR and stop decisions
                sched.step()
                if _sync_epoch_end(opt, plateau_state, False):
                    break
                continue

            t_val_start = time.perf_counter()
            raw_m, post_m = validate(model, vld, crit, DEVICE, use_tta=USE_TTA and epoch > TTA_START)
            val_seconds = time.perf_counter() - t_val_start
            if act_x is None:
                act_x = next(iter(vld))[0][:1].to(DEVICE)
            amax = act_max(model, act_x)
            print(f"[ACT] ep={epoch} act_max={amax:.1f} headroom={65504 / max(amax, 1e-12):.1f}x"
                  + ("  WARN: < 8x to fp16 overflow" if amax * 8 > 65504 else ""))

            sched.step(); lr = opt.param_groups[0]['lr']

            run_full_val = full_val_active and (
                (epoch % full_interval == 0) or (epoch == EPOCHS) or (epoch == 1 and not HD95_SKIP_EP1)
            )
            hd95_sum = None
            hd95_seconds = 0.0
            if run_full_val:
                t_hd_start = time.perf_counter()
                hd95_sum = validate_hd95(
                    model, val_f, DEVICE, n=full_max_cases, epoch=epoch,
                    use_tta=(USE_TTA and epoch > TTA_START), dataset_cache=vds,
                )
                last_hd95 = hd95_sum
                hd95_seconds = time.perf_counter() - t_hd_start

            cur_t_stats = tds.get_cache_stats()
            cur_v_stats = vds.get_cache_stats()
            t_hits = max(0, cur_t_stats['hits'] - prev_t_stats['hits'])
            t_misses = max(0, cur_t_stats['misses'] - prev_t_stats['misses'])
            t_evict = max(0, cur_t_stats['evictions'] - prev_t_stats['evictions'])
            v_hits = max(0, cur_v_stats['hits'] - prev_v_stats['hits'])
            v_misses = max(0, cur_v_stats['misses'] - prev_v_stats['misses'])
            v_evict = max(0, cur_v_stats['evictions'] - prev_v_stats['evictions'])
            prev_t_stats = cur_t_stats
            prev_v_stats = cur_v_stats
            cache_gb = (cur_t_stats['cache_bytes'] + cur_v_stats['cache_bytes']) / (1024 ** 3)
            cache_entries = cur_t_stats['cache_entries'] + cur_v_stats['cache_entries']

            bdiv = model.proto.bank.diversity()
            ds_c4h, ds_c1h = tds.get_histograms()
            c4h = tr.get('c4_hist') if tr.get('c4_hist') else ds_c4h
            c1h = tr.get('c1_hist') if tr.get('c1_hist') else ds_c1h
            log_epoch(epoch, tr, raw_m, post_m, prev_raw, prev_post, lr, c4h, c1h, bdiv, aux_scale, hd95_sum)
            print(f"[CACHE ep={epoch}] train hits={t_hits} misses={t_misses} evictions={t_evict} "
                  f"entries={cur_t_stats['cache_entries']} size={cur_t_stats['cache_bytes']/(1024**3):.3f}GB | "
                  f"val hits={v_hits} misses={v_misses} evictions={v_evict}")

            rw = raw_m['class_dice'].get('WT', -1.); pw = post_m['class_dice'].get('WT', -1.)
            pt = post_m['class_dice'].get('TC', -1.); pwr = post_m['class_dice'].get('WT_recall', -1.)
            pwpr = post_m['class_dice'].get('WT_precision', -1.); pc1 = post_m['class_dice'].get('c1', -1.)
            pc1r = post_m['class_dice'].get('c1_recall', -1.); pc2 = post_m['class_dice'].get('c2', -1.)
            pc3 = post_m['class_dice'].get('c3', -1.)
            pc4 = post_m['class_dice'].get('c4', -1.); pc4r = post_m['class_dice'].get('c4_recall', -1.)
            fpc = post_m['lesion'].get('fp_components', 0.); lr2 = post_m['lesion'].get('lesion_recall', 0.)
            nsd = post_m['lesion'].get('wt_nsd', -1.); c4e = raw_m['lesion'].get('c4_entropy_mean', -1.)
            cs_patch = combined_score(post_m['class_dice'], post_m['lesion'])
            fok_patch = floor_ok(post_m['class_dice'], post_m['lesion'])
            full_val_ran = bool(run_full_val and hd95_sum is not None)
            cs = hd95_sum['combined_score'] if full_val_ran else cs_patch
            fok = hd95_sum['floor_ok'] if full_val_ran else fok_patch

            history.append({'epoch':epoch,'seg_loss':tr.get('seg',0),'raw_wt':rw,'post_wt':pw,
                            'wt_recall':pwr,'c1_dice':pc1,'c1_recall':pc1r,'c3_dice':pc3,'c4_dice':pc4,
                            'score':cs,'fp_per_case':fpc,'lesion_recall':lr2,'wt_nsd':nsd,'c4_entropy':c4e,
                            'grad_norm':tr.get('gn',0),'gn_ema':tr.get('gn_ema',0),
                            'et_b_loss':tr.get('et_b',-1.),'consist_loss':tr.get('consist',-1.),
                            'bank_div':bdiv,
                            'hd95_wt':hd95_sum.get('wt_hd95',-1) if full_val_ran else -1})
            log_trend(epoch, history)

            if full_val_active:
                if full_val_ran:
                    elapsed_eps = max(1, epoch - last_full_val_ep)
                    last_full_val_ep = epoch
                    drv_cd = hd95_sum['class_dice']
                    drv_rw = drv_cd.get('WT', -1.0)
                    drv_pw = drv_cd.get('WT', -1.0)
                    drv_pt = drv_cd.get('TC', -1.0)
                    drv_pwr = drv_cd.get('WT_recall', -1.0)
                    drv_pwpr = drv_cd.get('WT_precision', -1.0)
                    drv_pc1 = drv_cd.get('c1', -1.0)
                    drv_pc3 = drv_cd.get('c3', -1.0)
                    drv_pd = hd95_sum.get('dice', 0.0)
                    if max(0., drv_rw) > prw + LR_PLATEAU_MIN_DELTA:
                        prw = max(0., drv_rw); plt_cnt = 0
                    else:
                        plt_cnt += elapsed_eps
                        if plt_cnt >= LR_PLATEAU_THRESHOLD:
                            plateau_state['mul'] *= LR_REDUCTION_FACTOR
                            for g in opt.param_groups:
                                if g.get('name') != 'aux':
                                    old = g['lr']; g['lr'] *= LR_REDUCTION_FACTOR
                                    print(f"  [LR plateau {old:.7f}→{g['lr']:.7f}]")
                            plt_cnt = 0
                    if max(0., drv_pwpr) > best_prec:
                        best_prec = max(0., drv_pwpr)
                        print(f"  New best WT prec (full-vol): {best_prec:.4f}")
                    if cs > best_score:
                        best_score = cs; best_pd = drv_pd; best_wt = drv_pw; best_tc = drv_pt; pat = 0
                        payload = {'model': model.state_dict(), 'epoch': epoch, 'combined_score': best_score, 'score_def': SCORE_DEF,
                                   'floor_ok': bool(fok), 'wt_recall': drv_pwr, 'c1_dice': drv_pc1, 'c3_dice': drv_pc3, 'flags': flags_cur}
                        local_best = os.path.join(os.path.dirname(LOCAL_CKPT_PATH) or '.', os.path.basename(MODEL_SAVE_PATH))
                        try:
                            if os.path.realpath(os.path.dirname(local_best)) != os.path.realpath(os.path.dirname(MODEL_SAVE_PATH)):
                                _safe_save(payload, local_best)
                                _atomic_copy_file(local_best, MODEL_SAVE_PATH)
                            else:
                                _safe_save(payload, MODEL_SAVE_PATH)
                        except Exception as e:
                            print(f"  [WARN] best save: {e}")
                        print(f"  ✓ Best Full-Vol Score={best_score:.4f}  WT_rec={drv_pwr:.4f}  c1={drv_pc1:.4f}  c3={drv_pc3:.4f}")
                    else:
                        pat += elapsed_eps
                    if not fok:
                        print(f"  Floor not met (full-vol WT_rec={drv_pwr:.3f} c1={drv_pc1:.3f} c2={drv_cd.get('c2', -1.0):.3f} "
                              f"c3={drv_pc3:.3f} c4={drv_cd.get('c4', -1.0):.3f})")
            else:
                if max(0., rw) > prw + LR_PLATEAU_MIN_DELTA:
                    prw = max(0., rw); plt_cnt = 0
                else:
                    plt_cnt += 1
                    if plt_cnt >= LR_PLATEAU_THRESHOLD:
                        plateau_state['mul'] *= LR_REDUCTION_FACTOR
                        for g in opt.param_groups:
                            if g.get('name') != 'aux':
                                old = g['lr']; g['lr'] *= LR_REDUCTION_FACTOR
                                print(f"  [LR plateau {old:.7f}→{g['lr']:.7f}]")
                        plt_cnt = 0
                if max(0., pwpr) > best_prec:
                    best_prec = max(0., pwpr); print(f"  New best WT prec: {best_prec:.4f}")

                if cs > best_score:
                    best_score = cs; best_pd = post_m['dice']; best_wt = pw; best_tc = pt; pat = 0
                    payload = {'model': model.state_dict(), 'epoch': epoch, 'combined_score': best_score, 'score_def': SCORE_DEF,
                               'floor_ok': bool(fok), 'wt_recall': pwr, 'c1_dice': pc1, 'c3_dice': pc3, 'flags': flags_cur}
                    local_best = os.path.join(os.path.dirname(LOCAL_CKPT_PATH) or '.', os.path.basename(MODEL_SAVE_PATH))
                    try:
                        if os.path.realpath(os.path.dirname(local_best)) != os.path.realpath(os.path.dirname(MODEL_SAVE_PATH)):
                            _safe_save(payload, local_best)
                            _atomic_copy_file(local_best, MODEL_SAVE_PATH)
                        else:
                            _safe_save(payload, MODEL_SAVE_PATH)
                    except Exception as e:
                        print(f"  [WARN] best save: {e}")
                    print(f"  ✓ Best Score={best_score:.4f}  WT_rec={pwr:.4f}  c1={pc1:.4f}  c3/ET={pc3:.4f}")
                else:
                    pat += 1
                if not fok: print(f"  Floor not met (WT_rec={pwr:.3f} c1={pc1:.3f} c2={pc2:.3f} c3={pc3:.3f} c4={pc4:.3f})")

            score_src = "full" if full_val_ran else "patch"
            print(f"[EPOCH-SUMMARY] ep={epoch}/{EPOCHS} elapsed={time.perf_counter()-t_ep_start:.1f}s "
                  f"(train={train_seconds:.0f}s val={val_seconds:.0f}s full_val={hd95_seconds:.0f}s "
                  f"data_wait={tr.get('data_s', 0.):.0f}s) "
                  f"seg_loss={tr.get('seg',0):.4f} val_loss={post_m.get('loss',0):.4f} "
                  f"val_dice={post_m.get('dice',0):.4f} wt={pw:.4f} "
                  f"c1={pc1:.4f} c2={pc2:.4f} c3={pc3:.4f} c4={pc4:.4f} "
                  f"score={cs:.4f} score_src={score_src} best={best_score:.4f}({'full' if full_val_active else 'patch'}) since_best={pat}ep "
                  f"lr={lr:.6f} updates={tr.get('n_up',0)} "
                  f"skips(oom/nonfinite/grad)={tr.get('n_oom',0)}/{tr.get('n_nonfinite',0)}/{tr.get('n_grad_skip',0)} {_vram()}")

            if SNAPSHOT_EVERY > 0 and (epoch % SNAPSHOT_EVERY == 0 or epoch == EPOCHS):
                snap_path = os.path.join(os.path.dirname(MODEL_SAVE_PATH) or '.', "snapshots", f"ep{epoch:03d}.pt")
                try:
                    _safe_save({"model": model.state_dict(), "epoch": epoch, "combined_score": float(cs),
                                "score_def": SCORE_DEF, "floor_ok": bool(fok), "flags": flags_cur}, snap_path)
                except Exception as e:
                    print(f"  [WARN] snapshot ep{epoch:03d}: {e}")

            if PROB_MAP_INTERVAL > 0 and epoch % PROB_MAP_INTERVAL == 0:
                save_prob_maps(model, val_f, epoch, DEVICE)
                save_rich_visualization(model, val_f, epoch, DEVICE, history=history)
            if (EMBED_ANALYSIS_EVERY > 0 and epoch % EMBED_ANALYSIS_EVERY == 0) or (EMBED_RUN_NOW and epoch == start):
                save_embedding_analysis(model, vld, epoch, DEVICE, max_voxels=EMBED_MAX_VOXELS)

            save_checkpoint(LOCAL_CKPT_PATH, model, opt, sched, scaler, epoch, best_score,
                            best_pd, best_wt, best_tc, best_prec, pat, plt_cnt, prw, history,
                            flags_cur, gn_ema_state, lr_plateau_mul=plateau_state['mul'],
                            last_full_val_ep=last_full_val_ep)

            epoch_seconds = time.perf_counter() - t_ep_start
            train_val_s = train_seconds + val_seconds
            last_epoch_seconds = epoch_seconds
            epoch_durations.append((epoch, train_val_s, hd95_seconds))
            peak_vram_gb = (torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 3)) if DEVICE.type == 'cuda' else 0.0
            slow_epoch_triggered = (SLOW_EPOCH_THRESHOLD_MIN > 0 and epoch_seconds > SLOW_EPOCH_THRESHOLD_MIN * 60.0)

            if CALIBRATE_L4:
                if epoch == 1:
                    print(f"[CALIBRATION-L4] ep=1 (warm-up) duration={epoch_seconds:.1f}s ({epoch_seconds/60.0:.2f}m)")
                else:
                    warmup_tv = epoch_durations[0][1]
                    post_tv = [tv for ep_i, tv, _ in epoch_durations if ep_i > 1]
                    post_mean_tv = float(np.mean(post_tv)) if post_tv else train_val_s
                    hd_runs = [hd for _, _, hd in epoch_durations if hd > 0.0]
                    mean_hd_s = float(np.mean(hd_runs)) if hd_runs else 0.0
                    n_full_120 = (120 // full_interval) if full_val_active else 0
                    proj_120_h = (warmup_tv + 119.0 * post_mean_tv + n_full_120 * mean_hd_s) / 3600.0
                    thr_note = f"slow_threshold_exceeded={slow_epoch_triggered}" if SLOW_EPOCH_THRESHOLD_MIN > 0 else "threshold=off"
                    print(f"[CALIBRATION-L4] ep={epoch} duration={epoch_seconds:.1f}s "
                          f"post_warmup_mean={post_mean_tv:.1f}s proj_120ep={proj_120_h:.2f}h {thr_note}")

            hlm = hd95_sum['lesion'] if full_val_ran else {}
            metric_row = {
                "epoch": epoch,
                "total_epochs": EPOCHS,
                "timestamp": _utc_now_iso(),
                "epoch_seconds": round(epoch_seconds, 3),
                "train_seconds": round(train_seconds, 3),
                "val_seconds": round(val_seconds, 3),
                "hd95_seconds": round(hd95_seconds, 3),
                "seg_loss": float(tr.get('seg', 0.0)),
                "val_loss": float(post_m.get('loss', 0.0)),
                "lr": float(lr),
                "grad_norm": float(tr.get('gn', 0.0)),
                "gn_ema": float(tr.get('gn_ema', 0.0)),
                "val_dice_mean": float(post_m.get('dice', 0.0)),
                "combined_score": float(cs),
                "score_def": SCORE_DEF,
                "score_source": score_src,
                "floor_ok": bool(fok),
                "raw_wt": float(rw),
                "post_wt": float(pw),
                "wt_recall": float(pwr),
                "wt_precision": float(pwpr),
                "post_tc": float(pt),
                "c1_dice": float(pc1),
                "c2_dice": float(pc2),
                "c3_dice": float(pc3),
                "c4_dice": float(pc4),
                "dice_et": float(pc1),
                "dice_net": float(pc2),
                "dice_cc": float(pc3),
                "dice_ed": float(pc4),
                "wt_nsd": float(nsd),
                "hd95_wt": float(hd95_sum.get('wt_hd95', -1.0)) if full_val_ran else None,
                "hd95_c1": float(hd95_sum.get('c1_hd95', -1.0)) if full_val_ran else None,
                "hd95_c2": float(hd95_sum.get('c2_hd95', -1.0)) if full_val_ran else None,
                "hd95_c3": float(hd95_sum.get('c3_hd95', -1.0)) if full_val_ran else None,
                "hd95_c4": float(hd95_sum.get('c4_hd95', -1.0)) if full_val_ran else None,
                "full_val_ran": full_val_ran,
                "full_wt_f1": float(hlm.get('WT_f1', -1.0)) if full_val_ran else None,
                "full_wt_f1ck": float(hlm.get('WT_f1ck', -1.0)) if full_val_ran else None,
                "full_wt_gdice": float(hlm.get('WT_gdice', -1.0)) if full_val_ran else None,
                "full_tc_f1": float(hlm.get('TC_f1', -1.0)) if full_val_ran else None,
                "full_tc_f1ck": float(hlm.get('TC_f1ck', -1.0)) if full_val_ran else None,
                "full_tc_gdice": float(hlm.get('TC_gdice', -1.0)) if full_val_ran else None,
                "full_et_f1": float(hlm.get('ET_f1', -1.0)) if full_val_ran else None,
                "full_et_f1ck": float(hlm.get('ET_f1ck', -1.0)) if full_val_ran else None,
                "full_et_gdice": float(hlm.get('ET_gdice', -1.0)) if full_val_ran else None,
                "full_net_f1": float(hlm.get('NET_f1', -1.0)) if full_val_ran else None,
                "full_net_f1ck": float(hlm.get('NET_f1ck', -1.0)) if full_val_ran else None,
                "full_net_gdice": float(hlm.get('NET_gdice', -1.0)) if full_val_ran else None,
                "full_cc_f1": float(hlm.get('CC_f1', -1.0)) if full_val_ran else None,
                "full_cc_f1ck": float(hlm.get('CC_f1ck', -1.0)) if full_val_ran else None,
                "full_cc_gdice": float(hlm.get('CC_gdice', -1.0)) if full_val_ran else None,
                "full_ed_f1": float(hlm.get('ED_f1', -1.0)) if full_val_ran else None,
                "full_ed_f1ck": float(hlm.get('ED_f1ck', -1.0)) if full_val_ran else None,
                "full_ed_gdice": float(hlm.get('ED_gdice', -1.0)) if full_val_ran else None,
                "full_wt_gnsd": float(hlm.get('WT_gnsd', -1.0)) if full_val_ran else None,
                "full_tc_gnsd": float(hlm.get('TC_gnsd', -1.0)) if full_val_ran else None,
                "full_et_gnsd": float(hlm.get('ET_gnsd', -1.0)) if full_val_ran else None,
                "full_net_gnsd": float(hlm.get('NET_gnsd', -1.0)) if full_val_ran else None,
                "full_cc_gnsd": float(hlm.get('CC_gnsd', -1.0)) if full_val_ran else None,
                "full_ed_gnsd": float(hlm.get('ED_gnsd', -1.0)) if full_val_ran else None,
                "full_combined_score": float(hd95_sum['combined_score']) if full_val_ran else None,
                "n_updates": int(tr.get('n_up', 0)),
                "n_oom_skipped": int(tr.get('n_oom', 0)),
                "n_grad_skipped": int(tr.get('n_grad_skip', 0)),
                "n_nonfinite_skipped": int(tr.get('n_nonfinite', 0)),
                "act_max": round(float(amax), 3),
                "confusion": hd95_sum.get('confusion') if full_val_ran else None,
                "data_wait_seconds": round(float(tr.get('data_s', 0.0)), 3),
                "cache_hits": int(t_hits + v_hits),
                "cache_misses": int(t_misses + v_misses),
                "cache_evictions": int(t_evict + v_evict),
                "cache_entries": int(cache_entries),
                "cache_gb": round(cache_gb, 4),
                "peak_vram_gb": round(peak_vram_gb, 4),
                "slow_epoch_triggered": bool(slow_epoch_triggered),
            }
            with open(METRICS_PATH, "a", encoding="utf-8") as mf:
                mf.write(_json.dumps(metric_row) + "\n")
                mf.flush()

            _write_status("running", epoch=epoch, best_score=best_score, last_epoch_seconds=round(epoch_seconds, 3))

            if slow_epoch_triggered:
                obs_min = epoch_seconds / 60.0
                resume_cmd = build_resume_command(args) if args is not None else f"python3 {os.path.basename(__file__)} --data-dir {shlex.quote(DATA_DIR)}"
                print(f"\n[SLOW-EPOCH ALERT] ep={epoch} duration={obs_min:.2f}m > threshold={SLOW_EPOCH_THRESHOLD_MIN:.2f}m! "
                      f"Recommended GPU: A100\n[SLOW-EPOCH RESUME] {resume_cmd}")
                if EXIT_ON_SLOW_EPOCH:
                    _write_status(
                        "completed",
                        ended_at=_utc_now_iso(),
                        epoch=epoch,
                        best_score=best_score,
                        last_epoch_seconds=round(epoch_seconds, 3),
                        reason="slow_epoch_threshold_exceeded",
                        recommended_gpu="A100",
                        resume_command=resume_cmd,
                    )
                    print("  [SLOW-EPOCH EXIT] Resume checkpoint saved; exiting cleanly (code 0) for A100 switch.")
                    return

            prev_raw = raw_m; prev_post = post_m
            stop = EARLY_STOPPING_PATIENCE > 0 and pat >= EARLY_STOPPING_PATIENCE
            _sync_epoch_end(opt, plateau_state, stop)
            if stop:
                completion_reason = "early_stopping"
                print(f"\n  Early stop (patience={EARLY_STOPPING_PATIENCE})")
                break
            if epoch % 10 == 0:
                gc.collect()
                if DEVICE.type == 'cuda':
                    torch.cuda.empty_cache()

        _write_status(
            "completed",
            ended_at=_utc_now_iso(),
            epoch=last_ep,
            best_score=best_score,
            last_epoch_seconds=round(last_epoch_seconds, 3),
            reason=completion_reason,
        )
    except BaseException as exc:
        _write_status(
            "killed" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
            ended_at=_utc_now_iso(),
            epoch=last_ep,
            best_score=best_score,
            last_epoch_seconds=round(last_epoch_seconds, 3),
            error=f"{type(exc).__name__}: {exc}",
        )
        raise

    print(f"\n  ══ COMPLETE ══  Best={best_score:.4f}  WT={best_wt:.4f}  TC={best_tc:.4f}")
    if last_hd95: print(f"  WT gHD95={last_hd95.get('wt_hd95',-1):.1f}vox  ET gHD95={last_hd95.get('c1_hd95',-1):.1f}vox")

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
    m = UNet3D(in_ch=IN_CHANNELS, f=8, use_sigmoid=True, grad_idx=GRAD_IDX).train()
    x = torch.randn(1, IN_CHANNELS, 16, 16, 16)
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

    # 6) nnunet_normalization preserves 0.0 bg & logits_to_probs sums to 1.0
    norm_in = torch.zeros(5, 8, 8, 8)
    norm_in[:4, 2:6, 2:6, 2:6] = torch.rand(4, 4, 4, 4) * 100.0 + 10.0
    norm_in[4, 2:6, 2:6, 2:6] = torch.rand(4, 4, 4) * 5.0
    norm_out = nnunet_normalization(norm_in)
    assert (norm_out[:, :2, :, :] == 0.0).all(), 'nnunet_normalization must preserve 0.0 background'

    probs = logits_to_probs(out_eval)
    assert probs.shape == (1, NUM_CLASSES, 16, 16, 16)
    sums = probs.sum(dim=1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-3), 'probs must sum to 1'

    # 7) Postprocess returns labels in {0,1,2,3,4} without punching 0 holes inside contiguous tumors
    pred, fps = postprocess(out_eval, True)
    assert pred.dtype == torch.long
    assert pred.min() >= 0 and pred.max() <= 4, f'pred labels out of range: {pred.min()}..{pred.max()}'
    hole_probs = torch.zeros(1, NUM_CLASSES, 16, 16, 16)
    hole_probs[:, 0] = 0.9
    hole_probs[:, ED_LABEL, 4:12, 4:12, 4:12] = 10.0   # 512-voxel contiguous tumor (above the b0 WT filter, 200)
    hole_probs[:, ET_LABEL, 5, 5, 5:7] = 20.0       # 2-voxel ET core inside ED
    hole_pred, _ = postprocess(hole_probs, already_probs=True)
    core = ED_LABEL if RECIPE == "b0" else ET_LABEL   # b0 merges the 2-voxel ET speck into its ED neighbour, no hole
    assert (hole_pred[0, 5, 5, 5:7] == core).all(), 'postprocess punched hole inside contiguous tumor'

    # 8) calculate_metrics returns all 6 regions & strict F1/global Dice/NSD without +1e-5 smoothing
    md, cd, lm = calculate_metrics(out_eval, lbl_b, already_argmaxed=False)
    for reg in OFFICIAL_REGIONS:
        assert reg in cd and all(f'{reg}_{k}' in lm for k in ('f1', 'f1ck', 'gdice', 'gnsd'))
    zero_pred = torch.zeros_like(lbl_b)
    _, z_cd, z_lm = calculate_metrics(zero_pred, lbl_b, already_argmaxed=True)
    assert z_cd['WT'] == 0.0 and z_lm['WT_gdice'] == 0.0, 'expected exact 0.0 without +1e-5 smoothing'

    # 9) Combined score = evaluate.checkpoint_score: regions with nothing scored (-1.0) left out, misses score 0
    nan6 = {f'{r}_{k}': -1.0 for r in OFFICIAL_REGIONS for k in ('f1ck', 'gdice', 'gnsd')}
    cs = combined_score({'WT': 0.9, 'TC': 0.8}, {**nan6, 'WT_f1ck': 1.0, 'WT_gdice': 0.8, 'WT_gnsd': 0.6,
                                                 'ET_f1ck': 0.0, 'ET_gdice': 0.0, 'ET_gnsd': 0.0})
    assert abs(cs - 0.4) < 1e-6, f'unexpected combined_score {cs}'

    print(f'  [ALIGN-CHECK {RECIPE}] ✓ dual-head tuple I/O | WT+CLS heads | softmax-gated probs | '
          '0-bg norm | no-hole postprocess | 6-region F1/global Dice/NSD | combined_score')
# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
V1_SPEC = {"cache": "v1", "in_ch": 5, "grad_idx": [], "clahe_mods": []}   # every checkpoint written before cache v2


def input_spec() -> dict:
    return {"cache": CACHE_VERSION, "in_ch": IN_CHANNELS, "grad_idx": list(GRAD_IDX), "clahe_mods": list(CLAHE_MODS)}


def apply_input_spec(spec: dict, clahe_dir: "str | None") -> None:
    """Set the input-spec globals from a spec dict. in_ch is derived: 5 for v1, 4 + len(clahe_mods) for v2."""
    global CACHE_VERSION, CLAHE_MODS, CLAHE_DIR, GRAD_IDX, IN_CHANNELS
    if spec["cache"] not in ("v1", "v2"):  # YAML configs and checkpoint specs skip argparse `choices`
        raise ValueError(f"--cache must be v1 or v2, got {spec['cache']!r}")
    if spec["clahe_mods"] and not clahe_dir:
        raise ValueError("--clahe-mods needs --clahe-dir (load_case ignores clahe_mods without a sidecar dir)")
    CACHE_VERSION, CLAHE_DIR = spec["cache"], clahe_dir
    CLAHE_MODS, GRAD_IDX = tuple(spec["clahe_mods"]), tuple(spec["grad_idx"])
    IN_CHANNELS = 5 if CACHE_VERSION == "v1" else 4 + len(CLAHE_MODS)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BraTS-PEDs 2025 v18 Dual-Head UNet3D Training CLI")
    p.add_argument("--config", type=str, default=None,
                   help="YAML of flag defaults (keys = flag names with underscores); explicit CLI flags win.")
    p.add_argument("--cache", choices=["v1", "v2"], default="v1", help="Input cache: v1 (legacy .pt) or v2 (ADR-001).")
    p.add_argument("--recipe", choices=["v18", "b0"], default="v18",
                   help="v18 (UNet3D, AdamW) or b0 (plain nnU-Net baseline, D-014).")
    p.add_argument("--init-from", default=None, help="Start epoch 1 from this snapshot's weights (fresh optimizer).")
    p.add_argument("--arch", choices=["plain", "resencl"], default="plain", help="E: b0 network, PlainUNet or nnU-Net ResEnc-L.")
    p.add_argument("--encoder-init", default=None,
                   help="E: pretrained ResEnc-L encoder (.pth) and its two-phase warm-up; ignored when the run resumes.")
    p.add_argument("--lr", type=float, default=None, help="Override the recipe's initial learning rate.")
    p.add_argument("--seed", type=int, default=None, help="Seed sampling, augmentation and init.")
    p.add_argument("--naming-loss", action="store_true", help="B: tissue cross-entropy inside the tumour, balanced per tissue and patient.")
    p.add_argument("--cc-bank", default=None, help="C: cc_bank.pt; pastes cysts of other train patients into NET.")
    p.add_argument("--absent-dice", action="store_true", help="L probe: usable Dice gradient for classes absent from the patch.")
    p.add_argument("--presence-head", action="store_true", help="P probe: ET/CC/ED presence head (b0 only).")
    p.add_argument("--no-aug", action="store_true", help="G5 probe: train without augmentation (b0 only).")
    p.add_argument("--hard-cases", default=None, help="S probe: JSON with the train hard-negative case ids.")
    p.add_argument("--hard-weight", type=float, default=3.0, help="S probe: sampling weight of a hard case.")
    p.add_argument("--patch-val-cases", type=int, default=None, help="Patch validation on the first N val cases only (log use).")
    p.add_argument("--patch-val-ids", default=None, help="Patch validation on these val ids only, comma list (log use).")
    p.add_argument("--clahe-dir", type=str, default=None, help="v2: CLAHE sidecar directory.")
    p.add_argument("--clahe-mods", type=str, default="", help="v2: comma list of CLAHE sidecar channels to append (needs --clahe-dir).")
    p.add_argument("--grad-channels", type=str, default="",
                   help="v2: comma list of modalities whose gradient magnitude the model appends (e.g. t2f,t1c).")
    p.add_argument("--snapshot-every", type=int, default=5, help="Keep a checkpoint snapshot every N epochs (0 disables).")
    p.add_argument("--data-dir", type=str, default="/content/drive/MyDrive/InputScans_Final",
                   help="Source directory containing preprocessed .pt scans.")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Unified output directory for checkpoints, splits, logs, prob maps, viz.")
    p.add_argument("--local-ckpt-dir", type=str, default=None,
                   help="Optional override for local fast checkpoint staging dir.")
    p.add_argument("--epochs", type=int, default=None,
                   help="Total epochs (defaults to 15 with --calibrate-l4, else 120).")
    p.add_argument("--max-scans", type=int, default=None,
                   help="Cap total valid scans after --exclude-ids filtering (does NOT enable MINI_MODE).")
    p.add_argument("--batch-size", type=int, default=2, help="Micro-batch size (BATCH_SIZE).")
    p.add_argument("--accum-steps", type=int, default=3, help="Gradient accumulation steps (ACCUM_STEPS).")
    p.add_argument("--num-workers", type=int, default=1, help="DataLoader worker count (NUM_WORKERS).")
    p.add_argument("--cache-size-gb", type=float, default=100.0, help="Requested RAM cache limit in GB.")
    p.add_argument("--patches-per-scan-train", type=int, default=4, help="Training patches per scan per epoch.")
    p.add_argument("--patches-per-scan-val", type=int, default=2, help="Validation patches per scan per epoch.")
    p.add_argument("--hd95-interval", type=int, default=None,
                   help="Run full-volume validate_hd95 every N epochs (defaults to 3 with --calibrate-l4, else 5; 0 disables).")
    p.add_argument("--full-val-interval", type=int, default=None,
                   help="Override full-volume validation interval in epochs (0 disables).")
    p.add_argument("--full-val-max-cases", type=int, default=None,
                   help="Max validation scans for full-volume validation (0 or None = all).")
    p.add_argument("--skip-ep1-hd95", action="store_true", help="Skip epoch-1 validate_hd95 sanity eval.")
    p.add_argument("--prob-map-interval", type=int, default=5, help="Save prob maps & viz every N epochs (0 disables).")
    p.add_argument("--no-resume", action="store_true", help="Do not auto-resume from existing checkpoint.")
    p.add_argument("--exclude-ids", action="append", default=None,
                   help="Scan IDs/filenames to exclude before splitting (repeatable/comma-separated; '' disables).")
    p.add_argument("--splits-file", type=str, default=None, help="Override path to splits_v18.json.")
    p.add_argument("--stage-local", action="store_true", help="Copy selected valid .pt files once to --stage-dir.")
    p.add_argument("--stage-dir", type=str, default="/content/InputScans_Final", help="Local SSD staging target dir.")
    p.add_argument("--calibrate-l4", action="store_true", help="15-epoch L4 calibration mode.")
    p.add_argument("--early-stopping-patience", type=int, default=30, help="Patience epochs (0 disables).")
    p.add_argument("--no-early-stopping", action="store_true", help="Disable early stopping.")
    p.add_argument("--slow-epoch-threshold-min", type=float, default=0.0,
                   help="Log A100 switch alert if epoch duration exceeds this many minutes (0 disables).")
    p.add_argument("--exit-on-slow-epoch", action="store_true",
                   help="Save checkpoint and exit cleanly (0) when slow-epoch threshold is exceeded.")
    p.add_argument("--embed-analysis-every", type=int, default=6,
                   help="Run save_embedding_analysis every N epochs (0 disables).")
    p.add_argument("--run-embed-analysis-now", action="store_true",
                   help="Force save_embedding_analysis on the first executed epoch.")
    p.add_argument("--embed-max-voxels", type=int, default=4096,
                   help="Max sampled voxels in save_embedding_analysis.")
    p.add_argument("--max-consecutive-ooms", type=int, default=5,
                   help="Fail-fast if this many consecutive OutOfMemoryError batches occur in an epoch.")
    p.add_argument("--log-batch-interval", type=int, default=20,
                   help="In non-TTY mode, print single-line batch progress every N batches.")
    p.add_argument("--debug", action="store_true", help="Print resolved paths, device/runtime flags, diagnostics.")
    p.add_argument("--alignment-check-only", action="store_true",
                   help="Run run_alignment_self_check() and exit 0 without touching data/Drive.")
    p.add_argument("--skip-alignment-check", action="store_true", help="Skip pre-training run_alignment_self_check().")
    p.add_argument("--metrics-file", type=str, default=None, help="Override path to metrics_v18.jsonl.")
    p.add_argument("--pid-file", type=str, default=None, help="Override path to brats_v18.pid.")
    p.add_argument("--status-file", type=str, default=None, help="Override path to status_v18.json.")
    p.add_argument("--experiment", action="store_true", help="Deprecated v13 experiment harness (prints warning & exits).")
    return p


def parse_args(argv=None):
    p = build_arg_parser()
    if cfg_path := p.parse_known_args(argv)[0].config:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        if bad := sorted(set(cfg) - set(vars(p.parse_args([])))):
            p.error(f"--config {cfg_path}: unknown key(s) {bad}")
        p.set_defaults(**cfg)
    return p.parse_args(argv)


def _apply_cli_config(args):
    global DATA_DIR, PROB_MAP_SAVE_DIR, VIZ_SAVE_DIR, LOCAL_CKPT_PATH, DRIVE_CKPT_PATH, MODEL_SAVE_PATH
    global SPLITS_PATH, METRICS_PATH, PID_PATH, STATUS_PATH, STAGE_DIR
    global EPOCHS, BATCH_SIZE, ACCUM_STEPS, NUM_WORKERS, CACHE_SIZE_GB
    global PATCHES_PER_SCAN_TRAIN, PATCHES_PER_SCAN_VAL
    global HD95_EVAL_INTERVAL, HD95_SKIP_EP1, FULL_VAL_INTERVAL, FULL_VAL_MAX_CASES, PROB_MAP_INTERVAL
    global EARLY_STOPPING_PATIENCE, CALIBRATE_L4, SLOW_EPOCH_THRESHOLD_MIN, EXIT_ON_SLOW_EPOCH
    global EMBED_ANALYSIS_EVERY, EMBED_RUN_NOW, EMBED_MAX_VOXELS
    global MAX_CONSECUTIVE_OOMS, LOG_BATCH_INTERVAL, DEBUG_MODE, SKIP_ALIGNMENT_CHECK, SNAPSHOT_EVERY
    global NAMING, CC_BANK, SEED, ABSENT_DICE, PRESENCE_HEAD, NO_AUG, INITIAL_LR, ENCODER_INIT

    clahe, grad = ([m for m in s.split(",") if m] for s in (args.clahe_mods, args.grad_channels))
    if args.cache == "v1":
        if args.clahe_dir or clahe or grad:
            raise ValueError("--clahe-dir/--clahe-mods/--grad-channels need --cache v2")
        if args.recipe == "b0":   # b0 runs intensity aug on the GPU batch and needs the cache v2 head mask channel
            raise ValueError("--recipe b0 needs --cache v2")
    else:
        if not args.output_dir:  # the default paths point at the v18 artifacts on Drive
            raise ValueError("--cache v2 needs --output-dir (the default paths would overwrite the v18 artifacts)")
        if not (args.splits_file and os.path.exists(args.splits_file) and os.path.getsize(args.splits_file) > 0):
            raise ValueError(f"--cache v2 needs an existing non-empty --splits-file, got {args.splits_file!r}")
        for flag, mods in (("--clahe-mods", clahe), ("--grad-channels", grad)):
            if bad := [m for m in mods if m not in MODS]:
                raise ValueError(f"{flag}: unknown modality {bad}, expected {list(MODS)}")
    if args.recipe != "b0" and (args.absent_dice or args.presence_head or args.no_aug or args.naming_loss or args.cc_bank):
        raise ValueError("--naming-loss/--cc-bank/--absent-dice/--presence-head/--no-aug need --recipe b0")
    if args.arch == "resencl" and (args.presence_head or grad or clahe):
        raise ValueError("--arch resencl takes the 4 modalities only: no --presence-head/--grad-channels/--clahe-mods")
    if args.encoder_init and (args.arch != "resencl" or args.init_from):
        raise ValueError("--encoder-init needs --arch resencl and excludes --init-from")
    apply_recipe(args.recipe)
    apply_arch(args.arch)
    ENCODER_INIT = bool(args.encoder_init)
    NAMING, CC_BANK = args.naming_loss, args.cc_bank
    SEED, ABSENT_DICE, PRESENCE_HEAD, NO_AUG = args.seed, args.absent_dice, args.presence_head, args.no_aug
    if args.lr is not None:
        INITIAL_LR = args.lr
    apply_input_spec({"cache": args.cache, "grad_idx": tuple(MODS.index(m) for m in grad), "clahe_mods": clahe}, args.clahe_dir)
    if WORLD > 1 and (args.stage_local or args.exit_on_slow_epoch):
        raise ValueError("--stage-local and --exit-on-slow-epoch are single-process only (every rank would stage or "
                         "exit on its own); under torchrun, stage the data before launch")

    DATA_DIR = args.data_dir
    STAGE_DIR = args.stage_dir
    CALIBRATE_L4 = bool(args.calibrate_l4)
    EPOCHS = args.epochs if args.epochs is not None else (15 if CALIBRATE_L4 else 120)
    BATCH_SIZE = args.batch_size
    ACCUM_STEPS = args.accum_steps
    NUM_WORKERS = args.num_workers
    CACHE_SIZE_GB = args.cache_size_gb
    PATCHES_PER_SCAN_TRAIN = args.patches_per_scan_train
    PATCHES_PER_SCAN_VAL = args.patches_per_scan_val
    HD95_EVAL_INTERVAL = args.hd95_interval if args.hd95_interval is not None else (3 if CALIBRATE_L4 else 5)
    HD95_SKIP_EP1 = bool(args.skip_ep1_hd95)
    FULL_VAL_INTERVAL = args.full_val_interval
    FULL_VAL_MAX_CASES = args.full_val_max_cases
    PROB_MAP_INTERVAL = args.prob_map_interval
    EARLY_STOPPING_PATIENCE = 0 if args.no_early_stopping else args.early_stopping_patience
    SLOW_EPOCH_THRESHOLD_MIN = args.slow_epoch_threshold_min
    EXIT_ON_SLOW_EPOCH = bool(args.exit_on_slow_epoch)
    EMBED_ANALYSIS_EVERY = args.embed_analysis_every
    EMBED_RUN_NOW = bool(args.run_embed_analysis_now)
    EMBED_MAX_VOXELS = args.embed_max_voxels
    MAX_CONSECUTIVE_OOMS = args.max_consecutive_ooms
    LOG_BATCH_INTERVAL = args.log_batch_interval
    DEBUG_MODE = bool(args.debug)
    SKIP_ALIGNMENT_CHECK = bool(args.skip_alignment_check)
    SNAPSHOT_EVERY = args.snapshot_every

    if args.output_dir:
        out = args.output_dir
        PROB_MAP_SAVE_DIR = os.path.join(out, "prob_maps_v18")
        VIZ_SAVE_DIR = os.path.join(out, "viz_v18")
        MODEL_SAVE_PATH = os.path.join(out, "best_brats_v18.pt")
        DRIVE_CKPT_PATH = os.path.join(out, "resume_checkpoint_v18.pt")
        local_dir = args.local_ckpt_dir if args.local_ckpt_dir else out
        LOCAL_CKPT_PATH = os.path.join(local_dir, "resume_checkpoint_v18.pt")
        SPLITS_PATH = args.splits_file or os.path.join(out, "splits_v18.json")
        METRICS_PATH = args.metrics_file or os.path.join(out, "metrics_v18.jsonl")
        PID_PATH = args.pid_file or os.path.join(out, "brats_v18.pid")
        STATUS_PATH = args.status_file or os.path.join(out, "status_v18.json")
    else:
        PROB_MAP_SAVE_DIR = "/content/drive/MyDrive/prob_maps_v18"
        VIZ_SAVE_DIR = "/content/drive/MyDrive/viz_v18"
        MODEL_SAVE_PATH = "/content/drive/MyDrive/best_brats_v18.pt"
        DRIVE_CKPT_PATH = "/content/drive/MyDrive/resume_checkpoint_v18.pt"
        if args.local_ckpt_dir:
            local_dir = args.local_ckpt_dir
        elif os.path.isdir("/content") and os.access("/content", os.W_OK):
            local_dir = "/content"
        else:
            local_dir = "/content/drive/MyDrive"
        LOCAL_CKPT_PATH = os.path.join(local_dir, "resume_checkpoint_v18.pt")
        SPLITS_PATH = args.splits_file or "/content/drive/MyDrive/splits_v18.json"
        METRICS_PATH = args.metrics_file or "/content/drive/MyDrive/metrics_v18.jsonl"
        PID_PATH = args.pid_file or "/content/drive/MyDrive/brats_v18.pid"
        STATUS_PATH = args.status_file or "/content/drive/MyDrive/status_v18.json"


def discover_scan_files(data_dir: str) -> list[str]:
    """Locate preprocessed .pt files, following Drive shortcuts/symlinks and subfolders."""
    if data_dir.startswith("/content/drive") and not os.path.ismount("/content/drive"):
        print(
            "ERROR: Google Drive is not mounted at /content/drive. "
            "Run `colab drivemount -s <session>` in your terminal before launching.",
            file=sys.stderr,
        )
    if not os.path.exists(data_dir):
        print(f"ERROR: DATA_DIR does not exist: {data_dir}", file=sys.stderr)
        return []

    real_dir = os.path.realpath(data_dir)
    files = sorted(glob.glob(os.path.join(real_dir, "*.pt")), key=os.path.basename)
    if files:
        return files

    nested = []
    for root, _dirs, fnames in os.walk(real_dir, followlinks=True):
        for fn in fnames:
            if fn.endswith(".pt"):
                nested.append(os.path.join(root, fn))
    if nested:
        nested.sort(key=os.path.basename)
        print(f"  [DISCOVER] Found {len(nested)} .pt files recursively under {real_dir}")
        return nested

    try:
        entries = sorted(os.listdir(real_dir))[:15]
    except Exception as e:
        entries = [f"<unreadable: {e}>"]
    print(f"  [DISCOVER] 0 .pt files in {real_dir}; sample entries={entries}", file=sys.stderr)
    return []


def verify_scan_encoding(sample_path: str) -> None:
    """Verify preprocessed .pt matches 5-ch (t1c,t1n,t2f,t2w,grad_t1c) + {0..4} labels (v1) or cache v2 (ADR-001)."""
    if CACHE_VERSION == "v2":
        c = _v2_case(sample_path)
        img, lbl, mask = c["image"], c["label"], c["mask"]
        if lbl is None:
            raise ValueError(f"{sample_path}: cache v2 case has no label")
        if img.ndim != 4 or img.shape[0] != IN_CHANNELS:
            raise ValueError(f"Expected image shape ({IN_CHANNELS}, D, H, W) in {sample_path}, got {tuple(img.shape)}")
        if img.dtype != torch.float16:
            raise ValueError(f"Expected float16 image in {sample_path}, got {img.dtype}")
        if lbl.ndim != 3 or tuple(mask.shape) != tuple(lbl.shape):
            raise ValueError(f"Mask shape {tuple(mask.shape)} != label shape {tuple(lbl.shape)} in {sample_path}")
        lmin, lmax = int(lbl.min().item()), int(lbl.max().item())
        if lmin < 0 or lmax >= NUM_CLASSES:
            raise ValueError(f"Label values out of {{0..{NUM_CLASSES - 1}}} in {sample_path}: [{lmin}, {lmax}]")
        z = normalize(img, c["stats"], mask)
        if not torch.isfinite(z).all() or z.abs().max().item() >= 100:
            raise ValueError(f"Normalized v2 values out of range in {sample_path}")
        print(
            f"  [ENCODING v2] {os.path.basename(sample_path)}: image={tuple(img.shape)} {img.dtype} "
            f"clahe={list(CLAHE_MODS)} | label={tuple(lbl.shape)} {lbl.dtype} range=[{lmin},{lmax}]"
        )
        return
    raw = torch.load(sample_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict) or "image" not in raw or "label" not in raw:
        raise ValueError(f"Expected dict with 'image' and 'label' in {sample_path}")
    img = raw["image"]
    lbl = raw["label"]
    if img.ndim != 4 or img.shape[0] != IN_CHANNELS:
        raise ValueError(
            f"Expected image shape (5, D, H, W) [t1c, t1n, t2f, t2w, grad_t1c] in {sample_path}, "
            f"got {tuple(img.shape)}"
        )
    if not torch.isfinite(img).all():
        raise ValueError(f"Non-finite image values in {sample_path}")
    if lbl.ndim != 3:
        raise ValueError(f"Expected 3D label (D, H, W) in {sample_path}, got {tuple(lbl.shape)}")
    lmin, lmax = int(lbl.min().item()), int(lbl.max().item())
    if lmin < 0 or lmax >= NUM_CLASSES:
        raise ValueError(f"Label values out of {{0..{NUM_CLASSES - 1}}} in {sample_path}: [{lmin}, {lmax}]")
    mri_min = float(img[:min(4, img.shape[0])].float().min().item())
    if mri_min < 0.0:
        print(f"  [WARN] MRI channels (0..3) contain negative values (min={mri_min:.4f}) in {os.path.basename(sample_path)}")
    ch4 = img[4].float()
    ch4_min, ch4_max = float(ch4.min().item()), float(ch4.max().item())
    if ch4_max <= ch4_min:
        print(f"  [WARN] Channel 4 (grad_t1c) appears constant ({ch4_min:.4f}) in {os.path.basename(sample_path)}")
    print(
        f"  [ENCODING] {os.path.basename(sample_path)}: image={tuple(img.shape)} {img.dtype} "
        f"(ch0..3=t1c,t1n,t2f,t2w; ch4=grad_t1c [{ch4_min:.2f},{ch4_max:.2f}]) | "
        f"label={tuple(lbl.shape)} {lbl.dtype} range=[{lmin},{lmax}]"
    )


def _install_sigterm_handler() -> None:
    signal.signal(signal.SIGTERM, lambda _s, _f: sys.exit(143))


class _TeeStream:
    def __init__(self, stream, log_file):
        self._s = stream
        self._log = log_file

    def write(self, data):
        n = self._s.write(data)
        self._log.write(data)
        if "\n" in data:
            self._s.flush()
            self._log.flush()
        return n

    def flush(self):
        self._s.flush()
        self._log.flush()

    def isatty(self):
        return getattr(self._s, "isatty", lambda: False)()

    @property
    def encoding(self):
        return getattr(self._s, "encoding", "utf-8")

    def reconfigure(self, *args, **kwargs):
        if hasattr(self._s, "reconfigure"):
            self._s.reconfigure(*args, **kwargs)

    def fileno(self):
        if hasattr(self._s, "fileno"):
            return self._s.fileno()
        raise OSError("underlying stream has no fileno")


def _tee_output(path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    log_f = open(path, "a", buffering=1, encoding="utf-8")
    sys.stdout = _TeeStream(sys.stdout, log_f)
    sys.stderr = _TeeStream(sys.stderr, log_f)
    # train.log appends across resumes: mark where this process starts so older lines read as history
    print(f"\n{'=' * 100}\n  SESSION START {_utc_now_iso()}  pid={os.getpid()}  "
          f"(lines above this marker are from earlier sessions of this run)\n{'=' * 100}")


def _write_run_config(args, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "run_config.json")
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True, text=True, timeout=5,
        )
        git_sha = res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else None
    except Exception:
        git_sha = None
    with open(os.path.abspath(__file__), "rb") as f:
        script_sha256 = hashlib.sha256(f.read()).hexdigest()
    payload = {
        "argv": list(sys.argv),
        "args": dict(vars(args)),
        "git_sha": git_sha,
        "script_sha256": script_sha256,
        "input_spec": input_spec(),
        "world_size": WORLD,
        "started_at": _utc_now_iso(),
    }
    _atomic_write_json(path, payload)
    return path


def main(argv=None):
    global EPOCHS, PATCHES_PER_SCAN_TRAIN, PATCHES_PER_SCAN_VAL, CACHE_SIZE_GB
    global INIT_FILTERS, STAGE1_EPOCHS, WARMUP_EPOCHS, AUX_WARMUP_EPOCHS, CLAHE_DIR

    _install_sigterm_handler()

    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(line_buffering=True)
        except Exception:
            pass

    args = parse_args(argv)
    if args.experiment:
        print(
            "WARNING: --experiment is deprecated and disabled in Bratsv18.py (legacy v13 harness).",
            file=sys.stderr,
        )
        sys.exit(2)

    _init_distributed()
    _apply_cli_config(args)
    if RANK != 0:   # rank 0 alone writes train.log and the run files; other ranks keep stderr (events, tracebacks)
        sys.stdout = open(os.devnull, "w")
    elif args.output_dir:
        _tee_output(os.path.join(args.output_dir, "train.log"))
        prev_cfg = os.path.join(args.output_dir, "run_config.json")
        if (not args.no_resume and os.path.exists(prev_cfg)
                and any(os.path.exists(c) for c in (LOCAL_CKPT_PATH, DRIVE_CKPT_PATH))):
            with open(prev_cfg, encoding="utf-8") as f:
                prev = _json.load(f)
            note = _batch_layout_note({**prev.get("args", {}), "world_size": prev.get("world_size", 1)})
            if note:
                print(f"  {note}")
        _write_run_config(args, args.output_dir)

    if args.alignment_check_only:
        run_alignment_self_check()
        return
    if not SKIP_ALIGNMENT_CHECK:
        run_alignment_self_check()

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

    raw_files = discover_scan_files(DATA_DIR)
    exclude_ids = parse_exclude_ids(args.exclude_ids)
    exclude_set = set(exclude_ids)
    excluded_found = [os.path.basename(p) for p in raw_files if os.path.basename(p) in exclude_set]
    all_files = [p for p in raw_files if os.path.basename(p) not in exclude_set]
    print(f"  [EXCLUDE] configured={exclude_ids} matched={len(excluded_found)} {excluded_found}")

    if not all_files:
        print(f"ERROR: no valid .pt files in {DATA_DIR}", file=sys.stderr)
        sys.exit(1)

    if MINI_MODE:
        sel = random.Random(42).sample(all_files, min(MINI_N_SCANS + MINI_N_VAL, len(all_files)))
        print(f"  [MINI] {len(sel)} scans selected"); all_files = sel

    train_f, val_f = load_or_create_splits(
        all_files, SPLITS_PATH, exclude_ids=exclude_ids, max_scans=args.max_scans, test_size=0.15, seed=42
    )
    print(f"  Train={len(train_f)}  Val={len(val_f)}  (INIT_FILTERS={B0_INIT_FILTERS if RECIPE == 'b0' else INIT_FILTERS}, BATCH_SIZE={BATCH_SIZE}, ACCUM_STEPS={ACCUM_STEPS})")

    if args.stage_local:
        if CLAHE_MODS:
            clahe_src = [_clahe_path(p) for p in train_f + val_f]
            clahe_stage = os.path.join(os.path.dirname(os.path.normpath(STAGE_DIR)), "clahe")
            stage_files_locally(clahe_src, clahe_stage)
            CLAHE_DIR = clahe_stage
        n_train = len(train_f)
        staged = stage_files_locally(train_f + val_f, STAGE_DIR)
        train_f = staged[:n_train]
        val_f = staged[n_train:]

    rep_scans = []
    if train_f:
        for p in (train_f[0], train_f[len(train_f) // 2], train_f[-1]):
            if p not in rep_scans:
                rep_scans.append(p)
    if val_f and val_f[0] not in rep_scans:
        rep_scans.append(val_f[0])
    for p in rep_scans[:4]:
        verify_scan_encoding(p)

    if DEBUG_MODE:
        print(f"  [DEBUG] DEVICE={DEVICE}  DATA_DIR={DATA_DIR}  STAGE_DIR={STAGE_DIR}")
        print(f"  [DEBUG] MODEL_SAVE_PATH={MODEL_SAVE_PATH}  LOCAL_CKPT={LOCAL_CKPT_PATH}  DRIVE_CKPT={DRIVE_CKPT_PATH}")
        print(f"  [DEBUG] SPLITS={SPLITS_PATH}  METRICS={METRICS_PATH}  PID={PID_PATH}  STATUS={STATUS_PATH}")
        print(f"  [DEBUG] EPOCHS={EPOCHS}  CALIBRATE_L4={CALIBRATE_L4}  HD95_INTERVAL={HD95_EVAL_INTERVAL}  SKIP_EP1_HD95={HD95_SKIP_EP1}")

    run_training(train_f, val_f, flags=None, args=args)
    if _is_dist():
        dist.destroy_process_group()

if __name__=='__main__':
    main()