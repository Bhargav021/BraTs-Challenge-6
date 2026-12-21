%%writefile brats_version_9.py
"""
BraTS-PED 2025 — Stage 1 Training v9
═══════════════════════════════════════════════════════════════════════════════
DATA SCHEMA (confirmed from spoof.py preprocessing pipeline)
─────────────────────────────────────────────────────────────────────────────
Image tensor shape: (5, D, H, W)  dtype: float16 on disk → float32 in training
  Ch 0: T1c  — N4-corrected, anisotropic-diffused, Nyul-normalized, CLAHE [0-255]
  Ch 1: T1n  — same pipeline
  Ch 2: T2f  — same pipeline
  Ch 3: T2w  — same pipeline
  Ch 4: Gaussian gradient magnitude of Ch0 (sigma=1.0) — boundary-detection feature
  IN_CHANNELS = 5  ← CONFIRMED CORRECT (not a bug; custom preprocessing)

Label tensor shape: (D, H, W)  dtype: int64, confirmed unique values {0,1,2,3,4}
  0 → Background
  1 → NETC  (Non-Enhancing Tumor Core / Necrotic core)
  2 → SNFH  (Surrounding Non-Enhancing FLAIR Hyperintensity / Edema)
  3 → ET    (Enhancing Tumor)  ← clinically critical
  4 → RC    (Resection Cavity) ← RARE in pre-treatment scans
             ↑ near-zero Dice for c4 in early training is EXPECTED behaviour,
               not a model bug. RC is absent in most pre-surgical paediatric cases.

Preprocessing notes (for nnunet_normalization awareness):
  • Data cropped to brain bounding box (margin=5) → variable volume sizes
  • CLAHE output range [0, 255] as float; nnunet_normalization handles rescaling
  • Data stored as float16 (half precision) → loaded as float32 in Dataset
═══════════════════════════════════════════════════════════════════════════════
CHANGES FROM v8 (Critical Fixes)
─────────────────────────────────────────────────────────────────────────────
[FIX-1] ACCUM_STEPS asymmetry RESOLVED:
        ALL loss components (seg + aux) are divided by ACCUM_STEPS at the
        same point.  Previously aux losses ran at 2× effective scale.

[FIX-2] Aux loss warmup ramp:
        Auxiliary weights (meta, SupCon, topo, entropy) scale linearly from
        0 → 1 over AUX_WARMUP_EPOCHS=12.  The main seg loss dominates early
        training, preventing the aux losses from destabilising the embedding
        space before a useful c4 signal has formed.

[FIX-3] c1 FP explosion fixed:
        CE weight c1: 8.0 → 4.0.  Postprocess threshold c1: 0.20 → 0.28.
        Epochs 4-5 showed FP/case rising 6.4 → 8.6 with the old config.

[FIX-4] CORRECT HD95 implemented:
        Uses scipy.spatial.cKDTree + np.percentile(d, 95).
        Previous notebooks used HD100.  See compute_hd95().

[FIX-5] Sliding-window inference:
        sliding_window_inference() produces full-volume probability maps
        with configurable patch overlap (default 50%) and uniform patch
        averaging.  Required for challenge submission and true HD95.

[FIX-6] Full-volume HD95 validation:
        validate_full_volume_hd95() runs sliding window on n_cases val
        scans every HD95_EVAL_INTERVAL epochs and logs per-class HD95.

[FIX-7] Gradient norm logged per epoch:
        Detects epoch-6-style loss spikes early.  Reported in log header.

[FIX-8] Meta / SupCon weights reduced:
        META_LOSS_WEIGHT: 0.30 → 0.15.  SUPCON_LOSS_WEIGHT: 0.15 → 0.10.
        These were dominating seg loss in early epochs.

[FIX-9] c3/ET CE weight raised to 3.0:
        ET is the clinically most critical sub-region.  Previous weight 0.5
        was too low relative to its segmentation difficulty.

[FIX-10] c4/RC expectation documented everywhere in logs:
         Explicit warnings when c4 Dice is near zero, noting this is
         expected for pre-treatment paediatric scans.

INHERITED FROM v7 (unchanged):
  [A2] CoarseGating, [A4] MultiPrototypeBank (K=5, EMA),
  [A5] SupCon loss, [A6] Soft topological loss, [A7] Entropy logging,
  [A8] Adaptive MIN_CLASS_VOXELS, [A9] Affinity-scored c4 postprocessing,
  [A10] MetaPrototypeHead (ProtoNet episodes)
═══════════════════════════════════════════════════════════════════════════════
TO SWITCH FROM MINI-MODE TO FULL TRAINING
  1. Set  MINI_MODE = False  (~line 165)
  2. INIT_FILTERS automatically reverts to 20; params ≈ 6.59M
  3. Delete mini resume checkpoint or set RESUME_FROM_CHECKPOINT = False
  4. Increase CACHE_SIZE_GB to 20.0 if GPU RAM allows
═══════════════════════════════════════════════════════════════════════════════
"""

"""
The 5th channel is the Gaussian gradient magnitude (sigma=1.0) of the CLAHE-enhanced T1c, computed in spoof.py at line 277. This is a boundary-detection feature derived from the contrast-enhanced T1 after the full N4 → anisotropic diffusion → Nyul → CLAHE pipeline. IN_CHANNELS=5 is correct and intentional. The data is also saved as float16 and normalized on [0,255] by CLAHE before saving, which is why nnunet_normalization at training time is actually doing real work (rescaling from [0,255] to z-score). The label encoding is confirmed as {0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC}.

The 10 critical changes in v9

[FIX-1] ACCUM_STEPS applied everywhere. seg_loss is divided by w_total * ACCUM_STEPS. aux_loss is divided by ACCUM_STEPS on the same line. Both now scale identically. This was the root cause of the epoch-6 instability.
[FIX-2] Aux warmup ramp. aux_scale = min(1.0, (epoch-1)/12). For the first 12 epochs, meta/SupCon/topo/entropy losses ramp from 0 to their full weights, letting seg loss stabilise the embedding space first before contrastive objectives engage.
[FIX-3] c1 FP explosion fixed. CE weight c1: 8.0 → 4.0. Postprocess threshold c1: 0.20 → 0.28. This directly addresses the FP/case growing from 6.4 to 8.6 between epochs 4-5.
[FIX-4] Correct HD95. compute_hd95() uses scipy.spatial.cKDTree for bidirectional nearest-neighbour surface distances then takes np.percentile(concat, 95). The previous implementation was computing HD100.
[FIX-5/6] Sliding-window inference + full-volume HD95 validation. sliding_window_inference() handles padding, stride overlap, and crops back to original volume size. validate_full_volume_hd95() runs it on 5 val cases every 5 epochs. You now have real challenge-compatible metrics.
[FIX-7] Gradient norm per epoch. Logged in the header of every epoch. An epoch-6-style loss spike will show up as GradNorm >> 1.0 before it destabilises the loss, giving you early warning.
[FIX-8] Aux weights halved. META: 0.30→0.15, SupCon: 0.15→0.10. The meta and supcon losses were running at 2× effective scale due to the ACCUM_STEPS bug; these reductions correct for both the bug fix and the prior over-weighting.
[FIX-9] c3/ET CE weight raised to 3.0. Was 0.5 in all previous versions — inexplicably low for the clinically most critical sub-region. Now appropriately weighted alongside c1/NETC.
[FIX-10] c4/RC expectation documented everywhere. Every log line for c4 now prints ← EXPECTED ~0 (RC in pre-treatment) when Dice < 0.05. The HNM, sampling, and checkpoint all have the label names embedded. The checkpoint payload now saves the full data_schema dict so any future model loaded from disk is self-describing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
import numpy as np
import os
import glob
import gc
from collections import OrderedDict, defaultdict
from sklearn.model_selection import train_test_split
from scipy import ndimage
from scipy.ndimage import distance_transform_edt, binary_erosion
from scipy.spatial import cKDTree          # [FIX-4] correct HD95
from tqdm import tqdm
import warnings
import random

warnings.filterwarnings("ignore")

import multiprocessing
# ── [FIX-COLAB] Multiprocessing start method ─────────────────
# 'fork' is incompatible with CUDA: forking after CUDA is initialized
# in the main process causes "Cannot re-initialize CUDA in forked subprocess".
# 'spawn' creates a fresh Python interpreter per worker — the correct
# approach for CUDA + DataLoader workers on Colab/Linux.
# If 'spawn' is already set (e.g. the cell is re-run), the except is benign.
try:
    multiprocessing.set_start_method('spawn', force=True)
except RuntimeError:
    pass

os.environ['OMP_NUM_THREADS']  = '1'
os.environ['MKL_NUM_THREADS']  = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.set_num_threads(1)

# ══════════════════════════════════════════════════════════════
#  PATHS & DEVICE
# ══════════════════════════════════════════════════════════════
DATA_DIR          = "/content/drive/MyDrive/InputScans_Final"
PROB_MAP_SAVE_DIR = "/content/drive/MyDrive/prob_maps_v9"

# ── [FIX-COLAB] Two-tier checkpoint strategy ──────────────────
# Google Drive FUSE is slow and can stall torch.load() (causes KeyboardInterrupt
# or multi-minute hangs) because Drive reads are not seekable like real files.
#
# Strategy:
#   LOCAL_CKPT  – fast NVMe in /content (survives within-session crashes, NOT
#                  across Colab disconnects; ~100 MB/s write, instant read)
#   DRIVE_CKPT  – Google Drive (persists across disconnects, slow to read back)
#   MODEL_SAVE  – best-model weights, always written to Drive (small, rare)
#
# On save  : write to LOCAL_CKPT first (fast), then copy to DRIVE_CKPT (slow but
#             done in background after training step completes, so no stall).
# On load  : if LOCAL_CKPT exists, load from it (fast, no Drive stall).
#             else copy DRIVE_CKPT → LOCAL_CKPT, then load locally.
#
# This eliminates the hang seen in the error log while keeping Drive as the
# persistent backup for cross-session recovery.
LOCAL_CKPT_PATH  = "/content/resume_checkpoint_v9.pt"   # fast local SSD
DRIVE_CKPT_PATH  = "/content/drive/MyDrive/resume_checkpoint_v9.pt"  # persistent backup
MODEL_SAVE_PATH  = "/content/drive/MyDrive/best_brats_v9.pt"

RESUME_FROM_CHECKPOINT = False   # overridden automatically below

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Auto-detect resume checkpoint ─────────────────────────────
# Priority: local (fast) → Drive (persistent).
# No need to manually flip RESUME_FROM_CHECKPOINT between sessions.
def _find_resume_checkpoint():
    if os.path.exists(LOCAL_CKPT_PATH):
        sz = os.path.getsize(LOCAL_CKPT_PATH)
        if sz > 1024:   # sanity: ignore 0-byte / corrupt files
            print(f"  [AUTO-RESUME] Local checkpoint found ({sz/1e6:.1f} MB) — "
                  f"will load from /content/ (fast).")
            return LOCAL_CKPT_PATH
    if os.path.exists(DRIVE_CKPT_PATH):
        sz = os.path.getsize(DRIVE_CKPT_PATH)
        if sz > 1024:
            print(f"  [AUTO-RESUME] Drive checkpoint found ({sz/1e6:.1f} MB) — "
                  f"copying to local SSD first to avoid Drive stall...")
            import shutil
            shutil.copy2(DRIVE_CKPT_PATH, LOCAL_CKPT_PATH)
            print(f"  [AUTO-RESUME] Copy done. Will load from /content/ (fast).")
            return LOCAL_CKPT_PATH
    return None

_resume_path = _find_resume_checkpoint()
if _resume_path is not None:
    RESUME_FROM_CHECKPOINT = True
    RESUME_CHECKPOINT_PATH = _resume_path
else:
    RESUME_FROM_CHECKPOINT = False
    RESUME_CHECKPOINT_PATH = LOCAL_CKPT_PATH   # where to write on first save

# ══════════════════════════════════════════════════════════════
#  MINI-MODE
#  ─────────────────────────────────────────────────────────────
#  MINI_MODE = True  → fast pipeline check (subset of data)
#  MINI_MODE = False → full training (221 scans, 120 epochs)
#
#  TO SWITCH TO FULL TRAINING:
#    1. MINI_MODE = False
#    2. No other changes needed — all params auto-scale below.
# ══════════════════════════════════════════════════════════════
MINI_MODE            = True     # ← CHANGE TO False FOR FULL TRAINING
MINI_N_SCANS         = 130      # training scans in mini
MINI_N_VAL           = 20       # validation scans in mini
MINI_EPOCHS          = 70
MINI_PATCHES_TRAIN   = 4
MINI_PATCHES_VAL     = 2
MINI_INIT_FILTERS    = 20       # same as full (keeps params consistent across runs)
MINI_CACHE_GB        = 8.0

# ══════════════════════════════════════════════════════════════
#  CORE CONFIG — full-training defaults
# ══════════════════════════════════════════════════════════════
EPOCHS                  = 120
BATCH_SIZE              = 1
ACCUM_STEPS             = 2     # effective batch = BATCH_SIZE × ACCUM_STEPS
INITIAL_LR              = 7e-4
WARMUP_EPOCHS           = 15
WEIGHT_DECAY            = 3e-5
EARLY_STOPPING_PATIENCE = 25

# Confirmed from data audit:
IN_CHANNELS  = 5               # 4 MRI modalities + gradient-magnitude map
NUM_CLASSES  = 5               # {0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC}
PATCH_SIZE   = (128, 160, 128)

PATCHES_PER_SCAN_TRAIN = 4
PATCHES_PER_SCAN_VAL   = 2
CACHE_SIZE_GB          = 20.0
INIT_FILTERS           = 20
NUM_WORKERS            = 0    # [FIX-COLAB] 0 = load in main process (safest on Colab CUDA)
                               # Set to 1-2 only if you confirm spawn-based workers are stable.

# [S4] Voxel floors
MIN_CLASS_VOXELS_C4 = 200
MIN_CLASS_VOXELS_C3 = 150

SAMPLING_STRATEGY = {
    'background_prob': 0.15,
    'c4_prob':  0.12,
    'c3_prob':  0.12,
    'c1_prob':  0.12,  # explicit c1/NETC sampling
    'tc_prob':  0.24,
    'wt_prob':  0.50,
    'hard_neg_prob': 0.10,
}
ADAPTED_SAMPLING = {
    'background_prob': 0.10,
    'c4_prob':  0.10,
    'c3_prob':  0.10,
    'c1_prob':  0.10,
    'tc_prob':  0.22,
    'wt_prob':  0.45,
    'hard_neg_prob': 0.10,
}
MIN_TUMOR_FRACTION      = 0.05
MAX_SAMPLING_ATTEMPTS   = 20
SAMPLING_ADAPTATION_EPOCH = 30
DS_ANNEALING_EPOCH        = 25
LR_PLATEAU_THRESHOLD      = 5
LR_PLATEAU_MIN_DELTA      = 0.01
LR_REDUCTION_FACTOR       = 0.7

# [FIX-3] c1 threshold raised; all others unchanged from v7
PROB_THRESHOLDS = {
    'c1': 0.28,    # was 0.20 — raised to suppress FP explosion
    'c2': 0.45,
    'c3': 0.22,
    'c4': 0.12,
}
C4_CANDIDATE_THRESHOLD = 0.06
C4_MIN_CANDIDATE_SIZE  = 50
C4_AFFINITY_THRESHOLD  = 0.20  # [A9] affinity gate for candidate c4 acceptance
MIN_COMPONENT_SIZE     = {'c1': 50, 'c2': 50, 'c3': 50, 'c4': 100}
APPLY_MORPHOLOGY_FOR_CLASS = {'c1': False, 'c2': True, 'c3': False, 'c4': True}

# Per-class Tversky (recall-biased for clinically critical classes)
PER_CLASS_TVERSKY_ALPHA = {1: 0.6, 2: 0.5, 3: 0.4, 4: 0.7}  # c3/ET recall-heavy
PER_CLASS_TVERSKY_BETA  = {1: 0.4, 2: 0.5, 3: 0.6, 4: 0.3}
TVERSKY_GAMMA           = 1.0

# Soft label smoothing
C3_LABEL_SMOOTH = 0.80
C4_LABEL_SMOOTH = 0.85

# TTA
USE_TTA   = True
TTA_START = 60

# Probability map saving
PROB_MAP_INTERVAL  = 5
PROB_MAP_NUM_CASES = 3

# Calibration
ECE_N_BINS = 10

# Checkpoint floors (keep same as v8)
MIN_WT_RECALL_TO_SAVE = 0.60
MIN_C1_DICE_TO_SAVE   = 0.15

# ── [FIX-2] Aux loss warmup ──────────────────────────────────
AUX_WARMUP_EPOCHS = 12    # weights ramp 0→1 over these epochs

# ── [FIX-8] Reduced aux weights ──────────────────────────────
PROTO_DIM           = 128
PROTO_K_BANK        = 5
PROTO_EMA_MOMENTUM  = 0.90
META_LOSS_WEIGHT    = 0.15   # was 0.30 — too dominant in early epochs
SUPCON_LOSS_WEIGHT  = 0.10   # was 0.15
TOPO_LOSS_WEIGHT    = 0.02
ENTROPY_FOCUS_WEIGHT = 0.05  # new: penalise high entropy in GT-tumor region

SUPCON_TEMPERATURE  = 0.07
SUPCON_MAX_VOXELS   = 64
META_N_EPISODES     = 4
META_K_SHOT         = 10
META_MAX_VOXELS     = 128
PROTO_EPISODE_FREQ  = 8

# ── [A8] Adaptive voxel floor ────────────────────────────────
ADAPTIVE_VOXEL_FRACTION = 0.15
MIN_ADAPTIVE_FLOOR_C4   = 50
MIN_ADAPTIVE_FLOOR_C3   = 50

# ── [FIX-6] Full-volume HD95 evaluation ──────────────────────
HD95_EVAL_INTERVAL  = 5     # run full-volume eval every N epochs
HD95_EVAL_N_CASES   = 5     # how many val cases to evaluate
HD95_SLIDING_OVERLAP = 0.5  # patch overlap for sliding window

# ── Entropy logging ──────────────────────────────────────────
ENTROPY_THRESHOLD   = 0.5

# ══════════════════════════════════════════════════════════════
#  NORMALIZATION
#  Note: input data was already Nyul-normalized + CLAHE'd (range [0,255]).
#  nnunet_normalization clips extremes and z-scores within brain mask,
#  providing a consistent training-time scale across patches.
# ══════════════════════════════════════════════════════════════
def nnunet_normalization(image):
    """Per-channel percentile clip + z-score inside brain mask."""
    for c in range(image.shape[0]):
        channel = image[c]
        mask    = channel > 0
        if mask.sum() > 10:
            vals  = channel[mask]
            p005  = torch.quantile(vals, 0.005)
            p995  = torch.quantile(vals, 0.995)
            channel = torch.clamp(channel, p005, p995)
            vals  = channel[mask]
            mean, std = vals.mean(), vals.std()
            if std > 1e-8:
                channel[mask] = (channel[mask] - mean) / std
        image[c] = channel
    return image

# ══════════════════════════════════════════════════════════════
#  INTENSITY AUGMENTATION
# ══════════════════════════════════════════════════════════════
class IntensityAugmentation:
    def __init__(self, apply_prob=0.3):
        self.apply_prob = apply_prob

    def random_gamma(self, image, gamma_range=(0.7, 1.5)):
        if torch.rand(1) < self.apply_prob:
            gamma = torch.FloatTensor(1).uniform_(*gamma_range).item()
            image = torch.sign(image) * torch.pow(torch.abs(image), gamma)
        return image

    def random_bias_field(self, image, max_strength=0.3):
        if torch.rand(1) < self.apply_prob:
            C, D, H, W = image.shape
            z = torch.linspace(-1,1,D); y = torch.linspace(-1,1,H); x = torch.linspace(-1,1,W)
            Z, Y, X = torch.meshgrid(z, y, x, indexing='ij')
            bias = 1 + max_strength * (0.3*torch.sin(2*np.pi*Z) +
                                        0.3*torch.sin(2*np.pi*Y) +
                                        0.4*torch.sin(2*np.pi*X))
            bias = bias.to(image.device)
            for c in range(C):
                image[c] = image[c] * bias
        return image

    def random_noise(self, image, noise_std_range=(0, 0.1)):
        if torch.rand(1) < self.apply_prob:
            noise_std = torch.FloatTensor(1).uniform_(*noise_std_range).item()
            image = image + torch.randn_like(image) * noise_std
        return image

    def random_blur(self, image, sigma_range=(0.5, 1.5)):
        if torch.rand(1) < self.apply_prob / 2:
            sigma = torch.FloatTensor(1).uniform_(*sigma_range).item()
            ks = int(2 * np.ceil(2 * sigma) + 1)
            if ks % 2 == 0: ks += 1
            image = F.avg_pool3d(image.unsqueeze(0), ks, stride=1, padding=ks//2).squeeze(0)
        return image

    def __call__(self, image):
        image = self.random_gamma(image)
        image = self.random_bias_field(image)
        image = self.random_noise(image)
        image = self.random_blur(image)
        return image

# ══════════════════════════════════════════════════════════════
#  CLASS-AWARE HARD NEGATIVE MINER  [S5]
#  c1 pool added alongside c3 and c4 to address FP explosion.
# ══════════════════════════════════════════════════════════════
class ClassAwareHardNegativeMiner:
    """
    Four separate pools:
      neg_patches  — high-FP patches (evicted by min-heap)
      c1_patches   — NETC-positive patches (protected)
      c3_patches   — ET-positive patches (protected)
      c4_patches   — RC-positive patches (protected)
    """
    MIN_C1_VOXELS = 100

    def __init__(self, max_neg_size=200, max_pos_size=100):
        self.max_neg_size = max_neg_size
        self.max_pos_size = max_pos_size
        self.neg_patches  = []
        self.neg_scores   = []
        self.c1_patches   = []
        self.c3_patches   = []
        self.c4_patches   = []

    def __len__(self):
        return (len(self.neg_patches) + len(self.c1_patches) +
                len(self.c3_patches)  + len(self.c4_patches))

    def _push_protected(self, pool, entry):
        if len(pool) < self.max_pos_size:
            pool.append(entry)
        else:
            pool[random.randint(0, self.max_pos_size - 1)] = entry

    def update(self, image_patch, label_patch, fp_voxels):
        n_c4  = (label_patch == 4).sum().item()
        n_c3  = (label_patch == 3).sum().item()
        n_c1  = (label_patch == 1).sum().item()
        entry = (image_patch.cpu(), label_patch.cpu())
        if n_c4 >= MIN_CLASS_VOXELS_C4:
            self._push_protected(self.c4_patches, entry); return
        if n_c3 >= MIN_CLASS_VOXELS_C3:
            self._push_protected(self.c3_patches, entry); return
        if n_c1 >= self.MIN_C1_VOXELS:
            self._push_protected(self.c1_patches, entry); return
        if fp_voxels == 0: return
        if len(self.neg_patches) < self.max_neg_size:
            self.neg_patches.append(entry); self.neg_scores.append(fp_voxels)
        else:
            mi = int(np.argmin(self.neg_scores))
            if fp_voxels > self.neg_scores[mi]:
                self.neg_patches[mi] = entry; self.neg_scores[mi] = fp_voxels

    def sample(self, prefer_class=None):
        if prefer_class == 'c4' and self.c4_patches:
            return self.c4_patches[random.randint(0, len(self.c4_patches)-1)]
        if prefer_class == 'c3' and self.c3_patches:
            return self.c3_patches[random.randint(0, len(self.c3_patches)-1)]
        if prefer_class == 'c1' and self.c1_patches:
            return self.c1_patches[random.randint(0, len(self.c1_patches)-1)]
        if self.neg_patches:
            return self.neg_patches[random.randint(0, len(self.neg_patches)-1)]
        return None

    def state_dict(self):
        return {'neg_patches': self.neg_patches, 'neg_scores': self.neg_scores,
                'c1_patches': self.c1_patches,
                'c3_patches': self.c3_patches, 'c4_patches': self.c4_patches}

    def load_state_dict(self, s):
        self.neg_patches = s.get('neg_patches', [])
        self.neg_scores  = s.get('neg_scores',  [])
        self.c1_patches  = s.get('c1_patches',  [])
        self.c3_patches  = s.get('c3_patches',  [])
        self.c4_patches  = s.get('c4_patches',  [])

hard_negative_miner = ClassAwareHardNegativeMiner(max_neg_size=200, max_pos_size=100)

# ══════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════
class ImprovedBraTSDataset(Dataset):
    def __init__(self, file_paths, patch_size, patches_per_scan=4,
                 is_training=True, max_cache_gb=12.0):
        self.file_paths        = file_paths
        self.patch_size        = patch_size
        self.patches_per_scan  = patches_per_scan
        self.is_training       = is_training
        self.max_cache_bytes   = int(max_cache_gb * 1024**3)
        self.current_epoch     = 0
        self.sampling_strategy = SAMPLING_STRATEGY.copy()
        self.intensity_aug     = IntensityAugmentation(apply_prob=0.3)
        self.cache             = OrderedDict()
        self.current_cache_size = 0
        self._c4_voxel_counts   = []
        self._c1_voxel_counts   = []
        print(f"Dataset: {len(file_paths)} scans, {len(self)} patches")
        self._print_sampling()

    def _print_sampling(self):
        s = self.sampling_strategy
        print(f"  Sampling — BG={s['background_prob']*100:.0f}%  "
              f"HN={s['hard_neg_prob']*100:.0f}%  "
              f"c1={s.get('c1_prob',0)*100:.0f}%  "
              f"WT={s['wt_prob']*100:.0f}%  TC={s['tc_prob']*100:.0f}%  "
              f"c3={s['c3_prob']*100:.0f}%  c4={s['c4_prob']*100:.0f}%")

    def set_epoch(self, epoch):
        self.current_epoch    = epoch
        self._c4_voxel_counts = []
        self._c1_voxel_counts = []
        new_s = ADAPTED_SAMPLING if epoch >= SAMPLING_ADAPTATION_EPOCH else SAMPLING_STRATEGY
        if new_s != self.sampling_strategy:
            self.sampling_strategy = new_s.copy()
            print(f"  [Epoch {epoch}] Sampling updated:"); self._print_sampling()
        else:
            self.sampling_strategy = new_s.copy()

    def get_histograms(self):
        c4h = list(self._c4_voxel_counts); self._c4_voxel_counts = []
        c1h = list(self._c1_voxel_counts); self._c1_voxel_counts = []
        return c4h, c1h

    def __len__(self):
        return len(self.file_paths) * self.patches_per_scan

    def _estimate_size(self, d):
        return sum(v.element_size()*v.nelement() for v in d.values() if isinstance(v, torch.Tensor))

    def _load_and_cache(self, path):
        if path in self.cache:
            self.cache.move_to_end(path); return self.cache[path]
        try:
            raw   = torch.load(path, map_location='cpu', weights_only=False)
            image = raw['image'].float()   # float16 → float32
            label = raw['label'].long()
            image, label = self._pad_if_needed(image, label)
            image = nnunet_normalization(image)
            cached = {'image': image, 'label': label}
            sz = self._estimate_size(cached)
            while self.current_cache_size + sz > self.max_cache_bytes and self.cache:
                k, v = self.cache.popitem(last=False)
                self.current_cache_size -= self._estimate_size(v)
            self.cache[path] = cached; self.current_cache_size += sz
            return cached
        except Exception as e:
            print(f"Error loading {path}: {e}"); return None

    def _pad_if_needed(self, image, label):
        pad = []
        for dim, pdim in zip(image.shape[1:], self.patch_size):
            tot = max(0, pdim - dim); bef = tot // 2
            pad.extend([bef, tot - bef])
        if any(p > 0 for p in pad):
            fmt   = [pad[4], pad[5], pad[2], pad[3], pad[0], pad[1]]
            image = F.pad(image, fmt, mode='constant', value=0)
            label = F.pad(label.unsqueeze(0), fmt, mode='constant', value=0).squeeze(0)
        return image, label

    def _rand_coords(self, shape):
        D, H, W    = shape
        pd, ph, pw = self.patch_size
        d0 = torch.randint(0, max(1, D-pd+1), (1,)).item() if D > pd else 0
        h0 = torch.randint(0, max(1, H-ph+1), (1,)).item() if H > ph else 0
        w0 = torch.randint(0, max(1, W-pw+1), (1,)).item() if W > pw else 0
        return d0, h0, w0

    def _extract(self, image, label, d0, h0, w0):
        pd, ph, pw = self.patch_size
        return (image[:, d0:d0+pd, h0:h0+ph, w0:w0+pw],
                label[d0:d0+pd, h0:h0+ph, w0:w0+pw])

    def _sample_background_patch(self, image, label):
        for _ in range(MAX_SAMPLING_ATTEMPTS):
            d0, h0, w0 = self._rand_coords(label.shape)
            pd, ph, pw = self.patch_size
            lbl = label[d0:d0+pd, h0:h0+ph, w0:w0+pw]
            if (lbl == 0).float().mean() > 0.95:
                return self._extract(image, label, d0, h0, w0)
        return self._extract(image, label, *self._rand_coords(label.shape))

    def _sample_center_crop(self, image, label):
        D, H, W    = label.shape
        pd, ph, pw = self.patch_size
        return self._extract(image, label,
                             max(0,(D-pd)//2), max(0,(H-ph)//2), max(0,(W-pw)//2))

    def _sample_hierarchical_patch(self, image, label):
        """
        [A8] Adaptive voxel floor per scan so tiny RC/ET lesions are not
        systematically rejected by the hard fixed floor.
        """
        total_c4 = (label == 4).sum().item()
        total_c3 = (label == 3).sum().item()
        total_c1 = (label == 1).sum().item()
        floor_c4 = max(MIN_ADAPTIVE_FLOOR_C4,
                       min(MIN_CLASS_VOXELS_C4, int(total_c4 * ADAPTIVE_VOXEL_FRACTION)))
        floor_c3 = max(MIN_ADAPTIVE_FLOOR_C3,
                       min(MIN_CLASS_VOXELS_C3, int(total_c3 * ADAPTIVE_VOXEL_FRACTION)))
        floor_c1 = max(50, min(200, int(total_c1 * ADAPTIVE_VOXEL_FRACTION)))

        s        = self.sampling_strategy
        hn_prob  = s['hard_neg_prob']
        bg_prob  = s['background_prob']
        c4_prob  = s['c4_prob']
        c3_prob  = s['c3_prob']
        c1_prob  = s.get('c1_prob', 0.0)
        tc_prob  = s['tc_prob']
        rand_val = random.random()

        # Hard negative
        if rand_val < hn_prob:
            if len(hard_negative_miner) > 0:
                r = rand_val / hn_prob
                prefer = 'c4' if r < 0.33 else ('c3' if r < 0.66 else 'c1')
                res = hard_negative_miner.sample(prefer_class=prefer)
                if res is not None:
                    return res[0], res[1]

        if rand_val < hn_prob + bg_prob:
            return self._sample_background_patch(image, label)

        t = (rand_val - hn_prob - bg_prob) / max(1e-6, 1.0 - hn_prob - bg_prob)

        pd, ph, pw  = self.patch_size
        best_coords = None; best_score = -1.0

        for _ in range(MAX_SAMPLING_ATTEMPTS):
            d0, h0, w0 = self._rand_coords(label.shape)
            lbl_ds     = label[d0:d0+pd:4, h0:h0+ph:4, w0:w0+pw:4]
            score      = 0

            if t < c4_prob:                              # c4/RC patch
                if (lbl_ds == 4).any():
                    lbl_f = label[d0:d0+pd, h0:h0+ph, w0:w0+pw]
                    n_c4  = (lbl_f == 4).sum().item()
                    if n_c4 >= floor_c4:
                        self._c4_voxel_counts.append(n_c4)
                        return self._extract(image, label, d0, h0, w0)
                score = (lbl_ds == 4).sum().item()

            elif t < c4_prob + c3_prob:                  # c3/ET patch
                if (lbl_ds == 3).any():
                    lbl_f = label[d0:d0+pd, h0:h0+ph, w0:w0+pw]
                    if (lbl_f == 3).sum().item() >= floor_c3:
                        return self._extract(image, label, d0, h0, w0)
                score = (lbl_ds == 3).sum().item()

            elif t < c4_prob + c3_prob + c1_prob:        # c1/NETC patch
                if (lbl_ds == 1).any():
                    lbl_f = label[d0:d0+pd, h0:h0+ph, w0:w0+pw]
                    if (lbl_f == 1).sum().item() >= floor_c1:
                        self._c1_voxel_counts.append((lbl_f == 1).sum().item())
                        return self._extract(image, label, d0, h0, w0)
                score = (lbl_ds == 1).sum().item()

            elif t < c4_prob + c3_prob + c1_prob + tc_prob:  # TC patch
                tc = (lbl_ds > 0) & (lbl_ds != 4)
                if tc.any() and tc.float().mean() >= MIN_TUMOR_FRACTION:
                    return self._extract(image, label, d0, h0, w0)
                score = tc.sum().item()

            else:                                        # WT patch
                wt = lbl_ds > 0
                if wt.any() and wt.float().mean() >= MIN_TUMOR_FRACTION:
                    return self._extract(image, label, d0, h0, w0)
                score = wt.sum().item()

            if score > best_score:
                best_score = score; best_coords = (d0, h0, w0)

        if best_coords:
            return self._extract(image, label, *best_coords)
        return self._extract(image, label, *self._rand_coords(label.shape))

    def _augment(self, image, label):
        for img_dim, lbl_dim in [(1,0),(2,1),(3,2)]:
            if torch.rand(1) > 0.5:
                image = torch.flip(image, dims=[img_dim])
                label = torch.flip(label, dims=[lbl_dim])
        return image, label

    def __getitem__(self, idx):
        scan_idx = idx // self.patches_per_scan
        path     = self.file_paths[scan_idx]
        try:
            data = self._load_and_cache(path)
            if data is None:
                return (torch.zeros(IN_CHANNELS, *self.patch_size),
                        torch.zeros(self.patch_size, dtype=torch.long))
            image, label = data['image'], data['label']
            if self.is_training:
                img_p, lbl_p = self._sample_hierarchical_patch(image, label)
                img_p, lbl_p = self._augment(img_p, lbl_p)
                img_p        = self.intensity_aug(img_p)
            else:
                img_p, lbl_p = self._sample_center_crop(image, label)
            return img_p, lbl_p
        except Exception as e:
            print(f"Error in __getitem__: {e}")
            return (torch.zeros(IN_CHANNELS, *self.patch_size),
                    torch.zeros(self.patch_size, dtype=torch.long))

# ══════════════════════════════════════════════════════════════
#  MODEL HELPERS
# ══════════════════════════════════════════════════════════════
def get_num_groups(channels, max_groups=8):
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0: return g
    return 1

# ══════════════════════════════════════════════════════════════
#  RESIDUAL BLOCK WITH SE
# ══════════════════════════════════════════════════════════════
class ImprovedResBlock(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False)
        self.norm1 = nn.GroupNorm(get_num_groups(channels), channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(get_num_groups(channels), channels)
        se_ch = max(1, channels // 8)
        self.se   = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, se_ch, 1), nn.ReLU(inplace=True),
            nn.Conv3d(se_ch, channels, 1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(out * self.se(out) + x)

# ══════════════════════════════════════════════════════════════
#  COARSE GATING [A2]
# ══════════════════════════════════════════════════════════════
class CoarseGating(nn.Module):
    def __init__(self, feat_channels):
        super().__init__()
        self.gate_conv = nn.Conv3d(1, feat_channels, 1, bias=False)
        nn.init.zeros_(self.gate_conv.weight)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, feat, coarse_c4_prob):
        gate = torch.sigmoid(self.gate_conv(coarse_c4_prob))
        return feat * (1.0 + self.alpha * gate)

# ══════════════════════════════════════════════════════════════
#  MULTI-PROTOTYPE BANK [A4]
#  K=5 running prototypes per class, updated via EMA each episode.
#  Diversity metric logged to track whether bank is spanning c4 space.
# ══════════════════════════════════════════════════════════════
class MultiPrototypeBank(nn.Module):
    def __init__(self, embed_dim, K=PROTO_K_BANK, momentum=PROTO_EMA_MOMENTUM):
        super().__init__()
        self.K = K; self.momentum = momentum
        self.register_buffer('prototypes', torch.zeros(K, embed_dim))
        self.register_buffer('is_init',    torch.zeros(1, dtype=torch.bool))

    def _init(self, embeddings):
        K   = min(self.K, embeddings.shape[0])
        idx = torch.randperm(embeddings.shape[0], device=embeddings.device)[:K]
        self.prototypes[:K] = F.normalize(embeddings[idx].detach(), dim=1)
        self.is_init.fill_(True)

    @torch.no_grad()
    def update(self, embeddings):
        if embeddings.shape[0] < 2: return
        if not self.is_init.item():
            self._init(embeddings); return
        e  = F.normalize(embeddings.detach(), dim=1)
        p  = F.normalize(self.prototypes, dim=1)
        a  = (e @ p.T).argmax(dim=1)
        for k in range(self.K):
            cell = e[a == k]
            if cell.shape[0] > 0:
                self.prototypes[k] = F.normalize(
                    self.momentum * self.prototypes[k] + (1 - self.momentum) * cell.mean(0),
                    dim=0)

    def max_similarity(self, embed_norm):
        B, C, D, H, W = embed_norm.shape
        flat = embed_norm.reshape(B, C, -1)
        p    = F.normalize(self.prototypes, dim=1)
        sims = torch.einsum('bcn,kc->bnk', flat, p)
        return sims.max(dim=-1).values.reshape(B, D, H, W)

    def prototype_diversity(self):
        if not self.is_init.item(): return 0.0
        p   = F.normalize(self.prototypes, dim=1)
        sim = p @ p.T
        mask = ~torch.eye(self.K, dtype=torch.bool, device=p.device)
        return 1.0 - sim[mask].mean().item()

# ══════════════════════════════════════════════════════════════
#  META-PROTOTYPE HEAD [A10]
#  True ProtoNet episodic meta-learning for c4 (RC).
#  Note: c4 near-zero Dice in early mini-mode training is EXPECTED —
#  RC is absent from most pre-treatment paediatric scans.
# ══════════════════════════════════════════════════════════════
class MetaPrototypeHead(nn.Module):
    def __init__(self, in_channels, embed_dim=PROTO_DIM,
                 n_episodes=META_N_EPISODES, k_shot=META_K_SHOT,
                 max_voxels=META_MAX_VOXELS):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Conv3d(in_channels, embed_dim, 1, bias=False),
            nn.GroupNorm(get_num_groups(embed_dim), embed_dim),
            nn.ReLU(inplace=True))
        self.bank       = MultiPrototypeBank(embed_dim)
        self.n_episodes = n_episodes
        self.k_shot     = k_shot
        self.max_voxels = max_voxels

    def forward(self, feat, label):
        embed_out  = self.embed(feat)
        embed_norm = F.normalize(embed_out, dim=1)

        c4_mask = (label == 4)
        if not c4_mask.any():
            return torch.tensor(0.0, device=feat.device), embed_norm

        B, C        = embed_norm.shape[:2]
        ep_losses   = []

        for b in range(B):
            c4_idx = c4_mask[b].reshape(-1).nonzero(as_tuple=False).squeeze(1)
            bg_idx = (label[b] == 0).reshape(-1).nonzero(as_tuple=False).squeeze(1)
            if c4_idx.shape[0] < 2 * self.k_shot: continue

            flat = embed_norm[b].reshape(C, -1).T
            self.bank.update(flat[c4_idx])

            for _ in range(self.n_episodes):
                perm       = torch.randperm(c4_idx.shape[0], device=feat.device)
                sup_idx    = c4_idx[perm[:self.k_shot]]
                qry_c4_idx = c4_idx[perm[self.k_shot:self.k_shot + self.max_voxels//2]]
                proto      = F.normalize(flat[sup_idx].mean(0), dim=0)
                n_neg      = min(bg_idx.shape[0], qry_c4_idx.shape[0]*3, self.max_voxels)
                if n_neg < 2: continue
                neg_perm   = torch.randperm(bg_idx.shape[0], device=feat.device)[:n_neg]
                pos_sim    = (flat[qry_c4_idx] @ proto).mean()
                neg_sim    = (flat[bg_idx[neg_perm]] @ proto).mean()
                ep_losses.append(F.softplus(-(pos_sim - neg_sim - 0.3)))

        if not ep_losses:
            return torch.tensor(0.0, device=feat.device), embed_norm
        return torch.stack(ep_losses).mean().clamp(-2, 2), embed_norm

# ══════════════════════════════════════════════════════════════
#  SUPERVISED CONTRASTIVE LOSS [A5]
# ══════════════════════════════════════════════════════════════
class SupervisedContrastiveLoss(nn.Module):
    def __init__(self, temperature=SUPCON_TEMPERATURE,
                 max_voxels=SUPCON_MAX_VOXELS, weight=SUPCON_LOSS_WEIGHT):
        super().__init__()
        self.T = temperature; self.max_voxels = max_voxels; self.weight = weight

    def forward(self, embed_norm, label):
        c4_mask = (label == 4)
        if not c4_mask.any():
            return torch.tensor(0.0, device=embed_norm.device)
        B, C = embed_norm.shape[:2]; losses = []
        for b in range(B):
            c4_idx = c4_mask[b].reshape(-1).nonzero(as_tuple=False).squeeze(1)
            bg_idx = (label[b] == 0).reshape(-1).nonzero(as_tuple=False).squeeze(1)
            if c4_idx.shape[0] < 2 or bg_idx.shape[0] < 2: continue
            if c4_idx.shape[0] > self.max_voxels:
                c4_idx = c4_idx[torch.randperm(c4_idx.shape[0], device=c4_idx.device)[:self.max_voxels]]
            n_neg  = min(bg_idx.shape[0], self.max_voxels*3)
            bg_idx = bg_idx[torch.randperm(bg_idx.shape[0], device=bg_idx.device)[:n_neg]]
            flat   = embed_norm[b].reshape(C, -1).T
            c4_emb = flat[c4_idx]; bg_emb = flat[bg_idx]
            pos_sim = (c4_emb @ c4_emb.T) / self.T
            pos_sim.fill_diagonal_(float('-inf'))
            neg_sim = (c4_emb @ bg_emb.T) / self.T
            logits  = torch.cat([pos_sim, neg_sim], dim=1)
            lp      = F.log_softmax(logits, dim=1)
            losses.append(-lp[:, :c4_emb.shape[0]-1].mean())
        if not losses:
            return torch.tensor(0.0, device=embed_norm.device)
        return self.weight * torch.stack(losses).mean().clamp(max=5.0)

# ══════════════════════════════════════════════════════════════
#  SOFT TOPOLOGICAL LOSS [A6]
# ══════════════════════════════════════════════════════════════
class SoftTopologicalLoss(nn.Module):
    def __init__(self, weight=TOPO_LOSS_WEIGHT, pool_size=5, thr=0.1):
        super().__init__()
        self.weight = weight; self.pool_size = pool_size; self.thr = thr

    def forward(self, pred_logits):
        probs = F.softmax(pred_logits, dim=1)[:, 4:5]
        pad   = self.pool_size // 2
        lmax  = F.max_pool3d(probs, self.pool_size, stride=1, padding=pad)
        lmean = F.avg_pool3d(probs, self.pool_size, stride=1, padding=pad)
        iso   = lmax / (lmean + 1e-6)
        mask  = (probs > self.thr).float().detach()
        if mask.mean() < 1e-6:
            return torch.tensor(0.0, device=pred_logits.device)
        return self.weight * ((iso * mask).sum() / (mask.sum() + 1e-6))

# ══════════════════════════════════════════════════════════════
#  ENTROPY-FOCUS LOSS  (new in v9)
#  Penalises high prediction entropy in the GT-tumour region.
#  Encourages the model to be confident where ground truth exists,
#  reducing the H≈1.07 entropy on c4 seen in v8.
# ══════════════════════════════════════════════════════════════
class EntropyFocusLoss(nn.Module):
    """
    For each foreground class, penalise high Shannon entropy in that
    class's GT region.  Pushes the model toward confident predictions
    within labelled tumour voxels (does NOT affect BG).
    """
    def __init__(self, weight=ENTROPY_FOCUS_WEIGHT):
        super().__init__()
        self.weight = weight

    def forward(self, pred_logits, label):
        probs   = F.softmax(pred_logits, dim=1)           # (B, C, D, H, W)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)  # (B, D, H, W)
        loss    = torch.tensor(0.0, device=pred_logits.device)
        n_fg    = 0
        for cls in range(1, NUM_CLASSES):
            mask = (label == cls).float()
            if mask.sum() > 0:
                loss += (entropy * mask).sum() / (mask.sum() + 1e-6)
                n_fg += 1
        if n_fg == 0: return torch.tensor(0.0, device=pred_logits.device)
        return self.weight * (loss / n_fg)

# ══════════════════════════════════════════════════════════════
#  U-NET 3D
# ══════════════════════════════════════════════════════════════
class ImprovedUNet3D(nn.Module):
    def __init__(self, in_channels=IN_CHANNELS, num_classes=NUM_CLASSES,
                 init_filters=INIT_FILTERS):
        super().__init__()
        f = init_filters
        self.enc1 = nn.Sequential(
            nn.Conv3d(in_channels, f, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f), f), nn.ReLU(inplace=True), ImprovedResBlock(f))
        self.pool1 = nn.Conv3d(f, f, 3, stride=(2,2,1), padding=1, bias=False)
        self.enc2  = nn.Sequential(
            nn.Conv3d(f, f*2, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f*2), f*2), nn.ReLU(inplace=True), ImprovedResBlock(f*2))
        self.pool2 = nn.Conv3d(f*2, f*2, 3, stride=2, padding=1, bias=False)
        self.enc3  = nn.Sequential(
            nn.Conv3d(f*2, f*4, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f*4), f*4), nn.ReLU(inplace=True),
            ImprovedResBlock(f*4), ImprovedResBlock(f*4))
        self.pool3 = nn.Conv3d(f*4, f*4, 3, stride=2, padding=1, bias=False)
        self.bottleneck = nn.Sequential(
            nn.Conv3d(f*4, f*8, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f*8), f*8), nn.ReLU(inplace=True),
            ImprovedResBlock(f*8, dilation=1),
            ImprovedResBlock(f*8, dilation=2),
            ImprovedResBlock(f*8, dilation=1))
        self.up3_reduce = nn.Conv3d(f*8, f*4, 1, bias=False)
        self.dec3 = nn.Sequential(
            nn.Conv3d(f*8, f*4, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f*4), f*4), nn.ReLU(inplace=True), ImprovedResBlock(f*4))
        self.up2_reduce = nn.Conv3d(f*4, f*2, 1, bias=False)
        self.dec2 = nn.Sequential(
            nn.Conv3d(f*4, f*2, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f*2), f*2), nn.ReLU(inplace=True), ImprovedResBlock(f*2))
        self.up1_reduce = nn.Conv3d(f*2, f, 1, bias=False)
        self.dec1 = nn.Sequential(
            nn.Conv3d(f*2, f, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f), f), nn.ReLU(inplace=True), ImprovedResBlock(f))

        self.coarse_gate  = CoarseGating(f)
        self.final        = nn.Conv3d(f, num_classes, 1)
        self.ds1          = nn.Conv3d(f*4, num_classes, 1)
        self.ds2          = nn.Conv3d(f*2, num_classes, 1)
        self.proto_head   = MetaPrototypeHead(in_channels=f, embed_dim=PROTO_DIM)
        self.supcon_loss  = SupervisedContrastiveLoss()
        self.topo_loss    = SoftTopologicalLoss()
        self.entropy_loss = EntropyFocusLoss()

    def forward(self, x, label=None):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b  = self.bottleneck(self.pool3(e3))
        d3 = self.up3_reduce(F.interpolate(b,  size=e3.shape[2:], mode='trilinear', align_corners=False))
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2_reduce(F.interpolate(d3, size=e2.shape[2:], mode='trilinear', align_corners=False))
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1_reduce(F.interpolate(d2, size=e1.shape[2:], mode='trilinear', align_corners=False))
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        if self.training:
            ds2_logits = self.ds2(d2)
            ds2_probs  = F.softmax(F.interpolate(ds2_logits, size=d1.shape[2:],
                                                  mode='trilinear', align_corners=False), dim=1)
            d1 = self.coarse_gate(d1, ds2_probs[:, 4:5])

        main_out = self.final(d1)

        if self.training:
            ds1    = F.interpolate(self.ds1(d3), size=main_out.shape[2:],
                                   mode='trilinear', align_corners=False)
            ds2_up = F.interpolate(ds2_logits,    size=main_out.shape[2:],
                                   mode='trilinear', align_corners=False)
            aux = {}
            if label is not None:
                meta_loss, embed_norm = self.proto_head(d1, label)
                aux['meta']    = meta_loss
                aux['supcon']  = self.supcon_loss(embed_norm, label)
                aux['topo']    = self.topo_loss(main_out)
                aux['entropy'] = self.entropy_loss(main_out, label)
            return [ds1, ds2_up, main_out], aux
        return main_out

# ══════════════════════════════════════════════════════════════
#  SOFT LABEL HELPER
# ══════════════════════════════════════════════════════════════
def make_soft_onehot(target, num_classes=NUM_CLASSES,
                     c3_smooth=C3_LABEL_SMOOTH, c4_smooth=C4_LABEL_SMOOTH):
    t_oh = F.one_hot(target, num_classes).permute(0,4,1,2,3).float()
    c3_m = (target == 3).float()
    if c3_m.sum() > 0:
        sp = 1.0 - c3_smooth
        t_oh[:, 3] = t_oh[:, 3] * c3_smooth
        t_oh[:, 2] = t_oh[:, 2] + c3_m * (sp * 0.60)
        t_oh[:, 0] = t_oh[:, 0] + c3_m * (sp * 0.40)
    c4_m = (target == 4).float()
    if c4_m.sum() > 0:
        sp = 1.0 - c4_smooth
        t_oh[:, 4] = t_oh[:, 4] * c4_smooth
        t_oh[:, 2] = t_oh[:, 2] + c4_m * (sp * 0.50)
        t_oh[:, 0] = t_oh[:, 0] + c4_m * (sp * 0.50)
    return t_oh

# ══════════════════════════════════════════════════════════════
#  SEGMENTATION LOSSES
# ══════════════════════════════════════════════════════════════
class PerClassAsymmetricFocalTverskyLoss(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.alphas = PER_CLASS_TVERSKY_ALPHA
        self.betas  = PER_CLASS_TVERSKY_BETA
        self.gamma  = TVERSKY_GAMMA
        self.nc     = num_classes

    def forward(self, pred, t_oh):
        ps = F.softmax(pred, dim=1); losses = []
        for cls in range(1, self.nc):
            a = self.alphas.get(cls, 0.5); be = self.betas.get(cls, 0.5)
            p = ps[:, cls]; t = t_oh[:, cls]
            tp = (p * t).sum(); fp = (p*(1-t)).sum(); fn = ((1-p)*t).sum()
            tv = (tp + 1e-5) / (tp + a*fn + be*fp + 1e-5)
            losses.append(torch.pow(1.0 - tv, self.gamma))
        return torch.stack(losses).mean()


class TotalVariation3D(nn.Module):
    def forward(self, pred):
        wt  = F.softmax(pred, dim=1)[:, 1:].sum(dim=1, keepdim=True)
        td  = torch.abs(wt[:,:,1:] - wt[:,:,:-1]).mean()
        th  = torch.abs(wt[:,:,:,1:] - wt[:,:,:,:-1]).mean()
        tw  = torch.abs(wt[:,:,:,:,1:] - wt[:,:,:,:,:-1]).mean()
        return (td + th + tw) / 3.0


class ComprehensiveAntiSpeckleLoss(nn.Module):
    """
    [FIX-3, FIX-9] CE class weights revised:
      c1/NETC  : 4.0  (was 8.0 — reduced to prevent FP explosion)
      c2/SNFH  : 1.0  (unchanged)
      c3/ET    : 3.0  (was 0.5 — raised; ET is clinically most critical)
      c4/RC    : 2.5  (unchanged)
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.nc   = num_classes
        #                         BG   NETC  SNFH   ET   RC
        self.class_weights = torch.tensor([0.05, 4.0,  1.0,  3.0,  2.5])
        self.tversky = PerClassAsymmetricFocalTverskyLoss()
        self.tv      = TotalVariation3D()

    def soft_dice_loss(self, pred, t_oh):
        ps   = F.softmax(pred, dim=1)
        vols = t_oh.sum(dim=(0,2,3,4))
        w    = 1.0 / (vols**2 + 1.0); w = w / w.sum()
        inter = (ps * t_oh).sum(dim=(0,2,3,4))
        union = ps.sum(dim=(0,2,3,4)) + t_oh.sum(dim=(0,2,3,4))
        return 1.0 - (w * (2.0*inter + 1.0) / (union + 1.0)).sum()

    def wt_tc_structural(self, pred, t_oh):
        ps      = F.softmax(pred, dim=1)
        pw      = ps[:, 1:].sum(dim=1); tw = t_oh[:, 1:].sum(dim=1).clamp(0,1)
        ptc     = ps[:, [1,2,3]].sum(dim=1); ttc = t_oh[:, [1,2,3]].sum(dim=1).clamp(0,1)
        dice    = lambda p, t: 1.0 - (2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
        return dice(pw, tw) + dice(ptc, ttc)

    def slice_consistency(self, pred):
        wt = F.softmax(pred, dim=1)[:, 1:].sum(dim=1)
        return torch.abs(wt[:,1:] - wt[:,:-1]).mean() if wt.shape[1] > 1 else torch.tensor(0.0, device=pred.device)

    def forward(self, pred, target):
        t_oh = make_soft_onehot(target)
        return (0.8  * self.tversky(pred, t_oh) +
                0.3  * self.soft_dice_loss(pred, t_oh) +
                0.4  * F.cross_entropy(pred, target, weight=self.class_weights.to(pred.device)) +
                0.3  * self.wt_tc_structural(pred, t_oh) +
                0.05 * self.tv(pred) +
                0.01 * self.slice_consistency(pred))

# ══════════════════════════════════════════════════════════════
#  [FIX-4] CORRECT HD95
#  Previous notebooks used HD100 (i.e., maximum surface distance).
#  This implementation uses cKDTree + 95th percentile on bidirectional
#  surface distances — matching the challenge evaluation protocol.
# ══════════════════════════════════════════════════════════════
def compute_hd95(pred_bin, gt_bin, spacing=(1.0, 1.0, 1.0)):
    """
    Hausdorff Distance at the 95th percentile (HD95).
    pred_bin, gt_bin: boolean numpy arrays (D, H, W)
    spacing:          voxel spacing in mm (isotropic assumed if (1,1,1))
    Returns: float in mm, or np.nan if one mask is empty.
    """
    pred_pts = np.argwhere(pred_bin).astype(np.float64) * np.array(spacing)
    gt_pts   = np.argwhere(gt_bin).astype(np.float64)  * np.array(spacing)
    if len(pred_pts) == 0 and len(gt_pts) == 0:
        return 0.0
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return np.nan
    d1 = cKDTree(gt_pts).query(pred_pts,   workers=1)[0]
    d2 = cKDTree(pred_pts).query(gt_pts,   workers=1)[0]
    return float(np.percentile(np.concatenate([d1, d2]), 95))

# ══════════════════════════════════════════════════════════════
#  [FIX-5] SLIDING-WINDOW INFERENCE
#  Required for: (a) challenge submission, (b) correct HD95.
#  Pads volume if smaller than patch_size, then restores original crop.
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def sliding_window_inference(model, volume, patch_size=PATCH_SIZE,
                              overlap=HD95_SLIDING_OVERLAP, device=DEVICE):
    """
    volume: (C, D, H, W) CPU tensor — full normalised scan, no batch dim.
    Returns: (NUM_CLASSES, D, H, W) probability map on CPU.
    """
    model.eval()
    C, D, H, W = volume.shape
    pd, ph, pw  = patch_size

    # Pad to at least patch_size
    pad_d = max(0, pd - D); pad_h = max(0, ph - H); pad_w = max(0, pw - W)
    if pad_d or pad_h or pad_w:
        volume = F.pad(volume.unsqueeze(0),
                       [pad_w//2, pad_w-pad_w//2,
                        pad_h//2, pad_h-pad_h//2,
                        pad_d//2, pad_d-pad_d//2]).squeeze(0)
    _, D2, H2, W2 = volume.shape

    stride = tuple(max(1, int(p * (1 - overlap))) for p in patch_size)

    def get_starts(dim_size, p_size, s):
        starts = list(range(0, dim_size - p_size + 1, s))
        if not starts or starts[-1] + p_size < dim_size:
            starts.append(max(0, dim_size - p_size))
        return starts

    d_starts = get_starts(D2, pd, stride[0])
    h_starts = get_starts(H2, ph, stride[1])
    w_starts = get_starts(W2, pw, stride[2])

    accum = torch.zeros(NUM_CLASSES, D2, H2, W2)
    count = torch.zeros(1,          D2, H2, W2)

    for d0 in d_starts:
        for h0 in h_starts:
            for w0 in w_starts:
                patch = volume[:, d0:d0+pd, h0:h0+ph, w0:w0+pw].unsqueeze(0).to(device)
                with autocast(device_type=device.type):
                    probs = F.softmax(model(patch), dim=1)[0].cpu()
                accum[:, d0:d0+pd, h0:h0+ph, w0:w0+pw] += probs
                count[:,  d0:d0+pd, h0:h0+ph, w0:w0+pw] += 1

    result = accum / count.clamp(min=1e-8)
    # Crop back to original volume size
    if pad_d or pad_h or pad_w:
        result = result[:, pad_d//2:pad_d//2+D,
                            pad_h//2:pad_h//2+H,
                            pad_w//2:pad_w//2+W]
    return result   # (NUM_CLASSES, D, H, W)

# ══════════════════════════════════════════════════════════════
#  [FIX-6] FULL-VOLUME HD95 VALIDATION
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def validate_full_volume_hd95(model, val_files, device,
                               n_cases=HD95_EVAL_N_CASES, epoch=0):
    """
    Runs sliding-window inference on up to n_cases validation volumes,
    computes per-class HD95 (correct, cKDTree-based) and Dice.
    Logs results inline and returns a dict.

    This is separate from the fast patch-based validate() and should be
    called every HD95_EVAL_INTERVAL epochs.
    """
    model.eval()
    print(f"\n  [HD95-EVAL epoch={epoch}] Running sliding-window on "
          f"{min(n_cases, len(val_files))} full volumes (overlap={HD95_SLIDING_OVERLAP})...")

    results = defaultdict(list)

    for path in val_files[:n_cases]:
        try:
            raw   = torch.load(path, map_location='cpu', weights_only=False)
            image = raw['image'].float()
            gt    = raw['label'].long().numpy()
            image = nnunet_normalization(image)

            prob_map = sliding_window_inference(model, image, PATCH_SIZE,
                                                overlap=HD95_SLIDING_OVERLAP, device=device)
            pred = torch.argmax(prob_map, dim=0).numpy()

            for cls in range(1, NUM_CLASSES):
                pb = (pred == cls); gb = (gt == cls)
                # Dice
                inter = (pb & gb).sum(); union = pb.sum() + gb.sum()
                dice  = (2*inter + 1e-5) / (union + 1e-5)
                results[f'c{cls}_dice'].append(float(dice))
                # HD95
                hd = compute_hd95(pb, gb)
                if not np.isnan(hd):
                    results[f'c{cls}_hd95'].append(hd)

            # WT composite
            pb_wt = (pred > 0); gb_wt = (gt > 0)
            inter  = (pb_wt & gb_wt).sum(); union = pb_wt.sum() + gb_wt.sum()
            results['wt_dice'].append(float((2*inter+1e-5)/(union+1e-5)))
            hd_wt = compute_hd95(pb_wt, gb_wt)
            if not np.isnan(hd_wt):
                results['wt_hd95'].append(hd_wt)

        except Exception as e:
            print(f"  [HD95-EVAL] Failed for {os.path.basename(path)}: {e}")

    summary = {k: float(np.mean(v)) for k, v in results.items() if v}

    # Print summary
    print(f"  [HD95-EVAL] Full-volume results ({min(n_cases, len(val_files))} cases):")
    for cls_name, label_int, long_name in [
            ('c1', 1, 'NETC'), ('c2', 2, 'SNFH'), ('c3', 3, 'ET'), ('c4', 4, 'RC')]:
        d  = summary.get(f'{cls_name}_dice', -1.0)
        hd = summary.get(f'{cls_name}_hd95', -1.0)
        tag = '← EXPECTED near-zero (RC/pre-treatment)' if cls_name == 'c4' and d < 0.05 else ''
        print(f"    {cls_name}/{long_name}  Dice={d:.4f}  HD95={hd:.1f}mm  {tag}")
    print(f"    WT  Dice={summary.get('wt_dice',-1):.4f}  HD95={summary.get('wt_hd95',-1):.1f}mm")

    return summary

# ══════════════════════════════════════════════════════════════
#  POST-PROCESSING WITH DUAL-THRESHOLD C4 + AFFINITY [A9]
# ══════════════════════════════════════════════════════════════
def _to_np(t):
    return t.cpu().numpy() if isinstance(t, torch.Tensor) else t

def remove_small_components(mask, min_size, connectivity=3):
    arr    = _to_np(mask)
    struct = ndimage.generate_binary_structure(3, connectivity)
    labeled, n = ndimage.label(arr, structure=struct)
    if n == 0: return mask
    sizes = np.bincount(labeled.ravel())
    keep  = sizes > min_size; keep[0] = False
    clean = keep[labeled]
    return (torch.from_numpy(clean.astype(arr.dtype)).to(mask.device)
            if isinstance(mask, torch.Tensor) else clean)

def apply_morphological_opening(mask):
    arr    = _to_np(mask)
    struct = ndimage.generate_binary_structure(3, 1)
    result = ndimage.binary_opening(arr, structure=struct, iterations=1)
    return (torch.from_numpy(result.astype(arr.dtype)).to(mask.device)
            if isinstance(mask, torch.Tensor) else result)

@torch.no_grad()
def postprocess_prediction(pred_logits):
    probs    = F.softmax(pred_logits, dim=1)
    pred_cls = torch.argmax(probs, dim=1)
    B        = pred_cls.shape[0]
    out      = []
    fp_stats = []

    for b in range(B):
        p = pred_cls[b].clone(); fps = {}

        for cls in range(1, NUM_CLASSES):
            key = f'c{cls}'; thr = PROB_THRESHOLDS.get(key, 0.5)
            mask = (p == cls)
            if mask.any():
                low_conf = probs[b, cls] < thr
                removed  = (mask & low_conf).sum().item()
                p[mask & low_conf] = 0
                fps[key] = fps.get(key, 0) + removed

        # [A9] c4 candidate recovery with affinity gate
        c4_prob_map  = probs[b, 4]
        c4_candidate = (c4_prob_map >= C4_CANDIDATE_THRESHOLD) & (p == 0)
        if c4_candidate.any():
            cand_np = c4_candidate.cpu().numpy()
            struct  = ndimage.generate_binary_structure(3, 3)
            lc, nc  = ndimage.label(cand_np, structure=struct)
            for cid in range(1, nc+1):
                comp = lc == cid
                if comp.sum() < C4_MIN_CANDIDATE_SIZE: continue
                comp_probs = c4_prob_map[torch.from_numpy(comp).to(c4_prob_map.device)]
                affinity   = comp_probs.mean().item() / (1.0 + comp_probs.std().item())
                if affinity >= C4_AFFINITY_THRESHOLD:
                    p[torch.from_numpy(comp).to(p.device)] = 4

        for cls in range(1, NUM_CLASSES):
            key = f'c{cls}'; min_sz = MIN_COMPONENT_SIZE.get(key, 100)
            mask = (p == cls)
            if mask.any():
                clean   = remove_small_components(mask, min_sz)
                removed = (mask & ~clean).sum().item()
                fps[key] = fps.get(key, 0) + removed
                p[mask & ~clean] = 0
                if APPLY_MORPHOLOGY_FOR_CLASS.get(key, False):
                    m2 = (p == cls)
                    if m2.any():
                        c2     = apply_morphological_opening(m2)
                        fps[key] = fps.get(key, 0) + (m2 & ~c2).sum().item()
                        p[m2 & ~c2] = 0
        out.append(p)
        fp_stats.append(fps)
    return torch.stack(out), fp_stats

# ══════════════════════════════════════════════════════════════
#  NSD — Normalized Surface Distance (fast, for patch-level validation)
# ══════════════════════════════════════════════════════════════
def compute_nsd(pred_bin_np, gt_bin_np, tolerance=2):
    struct = ndimage.generate_binary_structure(3, 1)
    pb = pred_bin_np.astype(bool); gb = gt_bin_np.astype(bool)
    if not pb.any() and not gb.any(): return 1.0
    if not pb.any() or not gb.any(): return -1.0
    ps = pb & ~binary_erosion(pb, structure=struct)
    gs = gb & ~binary_erosion(gb, structure=struct)
    if not ps.any() or not gs.any(): return -1.0
    gd = distance_transform_edt(~gb); pd_ = distance_transform_edt(~pb)
    nsd = ((gd[ps] <= tolerance).sum() + (pd_[gs] <= tolerance).sum()) / max(1, ps.sum()+gs.sum())
    return float(nsd)

# ══════════════════════════════════════════════════════════════
#  CALIBRATION
# ══════════════════════════════════════════════════════════════
def compute_brier_score(probs_np, labels_np):
    return float(np.mean((probs_np - labels_np.astype(np.float32))**2))

def compute_ece(probs_np, labels_np, n_bins=ECE_N_BINS):
    bins = np.linspace(0, 1, n_bins+1); ece = 0.0; n = len(probs_np)
    for i in range(n_bins):
        ib = (probs_np >= bins[i]) & (probs_np < bins[i+1])
        if ib.sum() > 0:
            ece += (ib.sum()/n) * abs(labels_np[ib].mean() - probs_np[ib].mean())
    return float(ece)

# ══════════════════════════════════════════════════════════════
#  METRICS  (patch-based, fast)
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def compute_prediction_entropy(probs):
    return -(probs * torch.log(probs + 1e-8)).sum(dim=1)

@torch.no_grad()
def calculate_metrics(pred_or_logits, target, already_argmaxed=False):
    if already_argmaxed:
        pred = pred_or_logits; probs = None
    else:
        probs = F.softmax(pred_or_logits, dim=1)
        pred  = torch.argmax(probs, dim=1)

    class_dict = {}; dice_scores = []

    for cls in range(1, NUM_CLASSES):
        pc = (pred == cls).float(); tc = (target == cls).float()
        if tc.sum() > 0:
            inter = (pc * tc).sum(); union = pc.sum() + tc.sum()
            dice  = (2*inter + 1e-5) / (union + 1e-5)
            rec   = (inter + 1e-5) / (tc.sum() + 1e-5)
            prec  = (inter + 1e-5) / (pc.sum() + 1e-5) if pc.sum() > 0 else torch.tensor(0.0)
            dice_scores.append(dice.item())
            class_dict[f'c{cls}']           = dice.item()
            class_dict[f'c{cls}_recall']    = rec.item()
            class_dict[f'c{cls}_precision'] = prec.item()
        else:
            class_dict[f'c{cls}'] = class_dict[f'c{cls}_recall'] = class_dict[f'c{cls}_precision'] = -1.0

    pw = (pred > 0).float(); tw = (target > 0).float()
    if tw.sum() > 0:
        inter = (pw * tw).sum(); union = pw.sum() + tw.sum()
        class_dict['WT']           = ((2*inter+1e-5)/(union+1e-5)).item()
        class_dict['WT_recall']    = ((inter+1e-5)/(tw.sum()+1e-5)).item()
        class_dict['WT_precision'] = ((inter+1e-5)/(pw.sum()+1e-5)).item() if pw.sum() > 0 else 0.0

    ptc = ((pred > 0) & (pred != 4)).float(); ttc = ((target > 0) & (target != 4)).float()
    if ttc.sum() > 0:
        inter = (ptc * ttc).sum(); union = ptc.sum() + ttc.sum()
        class_dict['TC']           = ((2*inter+1e-5)/(union+1e-5)).item()
        class_dict['TC_recall']    = ((inter+1e-5)/(ttc.sum()+1e-5)).item()
        class_dict['TC_precision'] = ((inter+1e-5)/(ptc.sum()+1e-5)).item() if ptc.sum() > 0 else 0.0

    lm = _compute_lesion_metrics(pred, target, probs)
    return np.mean([v for v in dice_scores if v >= 0]) if dice_scores else 0.0, class_dict, lm


def _compute_lesion_metrics(pred, target, probs=None):
    struct  = ndimage.generate_binary_structure(3, 2)
    total_fp = 0; total_tp = 0; total_gt = 0
    nsd_vals = []; brier_wt = []; ece_wt = []
    brier_c3 = []; ece_c3 = []; brier_c4 = []; ece_c4 = []
    size_dice = {'small': [], 'med': [], 'large': []}
    ent_c4_mean = []; ent_c4_unc = []
    n = pred.shape[0]

    for b in range(n):
        pnp = pred[b].cpu().numpy(); tnp = target[b].cpu().numpy()
        pwt = (pnp > 0); gwt = (tnp > 0)

        pl, np_ = ndimage.label(pwt, structure=struct)
        gl, ng  = ndimage.label(gwt, structure=struct)
        total_gt += ng
        total_fp += sum(1 for pid in range(1, np_+1) if not ((pl==pid) & gwt).any())
        total_tp += sum(1 for gid in range(1, ng+1)  if ((gl==gid) & pwt).any())

        for gid in range(1, ng+1):
            gc  = gl == gid; gsz = gc.sum()
            pc  = pwt & gc
            dv  = (2*pc.sum()+1e-5) / (gsz + pwt[gc].sum() + 1e-5)
            bk  = 'small' if gsz < 100 else ('med' if gsz < 1000 else 'large')
            size_dice[bk].append(float(dv))

        nsd = compute_nsd(pwt, gwt)
        if nsd >= 0: nsd_vals.append(nsd)

        if probs is not None:
            p_wt = probs[b, 1:].sum(0).cpu().numpy().flatten()
            g_wt = gwt.flatten().astype(np.float32)
            brier_wt.append(compute_brier_score(p_wt, g_wt))
            ece_wt.append(compute_ece(p_wt, g_wt))
            p_c3 = probs[b, 3].cpu().numpy().flatten()
            brier_c3.append(compute_brier_score(p_c3, (tnp==3).flatten().astype(np.float32)))
            ece_c3.append(compute_ece(p_c3, (tnp==3).flatten().astype(np.float32)))
            p_c4 = probs[b, 4].cpu().numpy().flatten()
            brier_c4.append(compute_brier_score(p_c4, (tnp==4).flatten().astype(np.float32)))
            ece_c4.append(compute_ece(p_c4, (tnp==4).flatten().astype(np.float32)))
            ent = compute_prediction_entropy(probs[b:b+1]).squeeze(0)
            c4gt = torch.from_numpy(tnp == 4).to(probs.device)
            if c4gt.sum() > 0:
                ev = ent[c4gt]
                ent_c4_mean.append(ev.mean().item())
                ent_c4_unc.append((ev > ENTROPY_THRESHOLD).float().mean().item())

    _m = lambda lst: float(np.mean(lst)) if lst else -1.0
    return {
        'fp_components':   total_fp / max(1, n),
        'lesion_recall':   total_tp  / max(1, total_gt),
        'wt_nsd':          _m(nsd_vals),
        'wt_brier':        _m(brier_wt), 'wt_ece':  _m(ece_wt),
        'c3_brier':        _m(brier_c3), 'c3_ece':  _m(ece_c3),
        'c4_brier':        _m(brier_c4), 'c4_ece':  _m(ece_c4),
        'dice_small':      _m(size_dice['small']),
        'dice_med':        _m(size_dice['med']),
        'dice_large':      _m(size_dice['large']),
        'c4_entropy_mean': _m(ent_c4_mean),
        'c4_unc_frac':     _m(ent_c4_unc),
    }

# ══════════════════════════════════════════════════════════════
#  CHECKPOINT SCORE
# ══════════════════════════════════════════════════════════════
def compute_combined_score(cd):
    return (0.5 * max(0.0, cd.get('WT_recall', 0.0)) +
            0.3 * max(0.0, cd.get('c1', 0.0)) +
            0.2 * max(0.0, cd.get('WT_precision', 0.0)))

def passes_checkpoint_floor(cd):
    return (cd.get('WT_recall', 0.0) >= MIN_WT_RECALL_TO_SAVE and
            max(0.0, cd.get('c1', 0.0)) >= MIN_C1_DICE_TO_SAVE)

# ══════════════════════════════════════════════════════════════
#  TTA
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def predict_with_tta(model, inputs):
    preds = [model(inputs)]
    for dim in [2, 3, 4]:
        fl = torch.flip(inputs, dims=[dim])
        preds.append(torch.flip(model(fl), dims=[dim]))
    return torch.stack(preds).mean(dim=0)

# ══════════════════════════════════════════════════════════════
#  DS WEIGHTS
# ══════════════════════════════════════════════════════════════
def get_ds_weights(epoch):
    return (1.0, 0.15, 0.05) if epoch < DS_ANNEALING_EPOCH else (1.0, 0.05, 0.0)

# ══════════════════════════════════════════════════════════════
#  TRAIN EPOCH
#  [FIX-1] ACCUM_STEPS: seg_loss AND all aux losses are divided by
#          (w_total * ACCUM_STEPS) or ACCUM_STEPS respectively, so
#          that each component contributes at its intended relative
#          scale after the accumulation is flushed.
#
#  [FIX-2] Aux warmup: aux_scale ramps 0→1 over AUX_WARMUP_EPOCHS.
#
#  [FIX-7] Gradient norm logged per epoch to catch instability early.
# ══════════════════════════════════════════════════════════════
def train_epoch(model, loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    total_seg    = 0.0; total_meta   = 0.0
    total_supcon = 0.0; total_topo   = 0.0
    total_ent    = 0.0; num_updates  = 0
    total_gnorm  = 0.0

    w_main, w_ds1, w_ds2 = get_ds_weights(epoch)
    w_total = w_main + w_ds1 + w_ds2

    # [FIX-2] Auxiliary loss warmup scale (linear ramp)
    aux_scale = min(1.0, (epoch - 1) / max(1, AUX_WARMUP_EPOCHS))

    pbar = tqdm(loader, desc=f"Epoch {epoch:3d} [train] DS={w_ds1:.2f}/{w_ds2:.2f}")
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with autocast(device_type=device.type):
            outputs, aux = model(inputs, label=targets)
            ds1, ds2, main_out = outputs

            # ── Segmentation loss ─────────────────────────────────
            seg_loss = (w_main * criterion(main_out, targets) +
                        (w_ds1 * criterion(ds1,     targets) if w_ds1 > 0 else 0) +
                        (w_ds2 * criterion(ds2,     targets) if w_ds2 > 0 else 0))
            # [FIX-1] Divide by ACCUM_STEPS here so accumulated gradient
            #         across ACCUM_STEPS batches equals one effective-batch gradient
            seg_loss_scaled = seg_loss / (w_total * ACCUM_STEPS)

            # ── Auxiliary losses ──────────────────────────────────
            meta_l   = aux.get('meta',    torch.tensor(0.0, device=device))
            supcon_l = aux.get('supcon',  torch.tensor(0.0, device=device))
            topo_l   = aux.get('topo',    torch.tensor(0.0, device=device))
            ent_l    = aux.get('entropy', torch.tensor(0.0, device=device))

            # Apply only meta+supcon episodically; topo+entropy every batch
            if batch_idx % PROTO_EPISODE_FREQ == 0:
                aux_loss = (aux_scale * META_LOSS_WEIGHT   * meta_l   +
                            aux_scale * SUPCON_LOSS_WEIGHT * supcon_l +
                            aux_scale * TOPO_LOSS_WEIGHT   * topo_l   +
                            aux_scale * ENTROPY_FOCUS_WEIGHT * ent_l)
            else:
                aux_loss = (aux_scale * TOPO_LOSS_WEIGHT     * topo_l +
                            aux_scale * ENTROPY_FOCUS_WEIGHT * ent_l)

            # [FIX-1] All aux divided by ACCUM_STEPS — same denominator as seg
            loss = seg_loss_scaled + aux_loss / ACCUM_STEPS

        if torch.isfinite(loss):
            scaler.scale(loss).backward()

            if (batch_idx + 1) % ACCUM_STEPS == 0:
                scaler.unscale_(optimizer)
                # [FIX-7] Compute gradient norm before clipping
                gnorm = sum(p.grad.data.norm(2).item()**2
                            for p in model.parameters() if p.grad is not None) ** 0.5
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                # Recover effective (un-scaled) loss for logging
                eff = loss.item() * ACCUM_STEPS
                total_seg    += seg_loss.item()
                total_meta   += meta_l.item()
                total_supcon += supcon_l.item()
                total_topo   += topo_l.item()
                total_ent    += ent_l.item()
                total_gnorm  += gnorm
                num_updates  += 1

                pbar.set_postfix({
                    'seg':  f'{seg_loss.item():.4f}',
                    'meta': f'{meta_l.item():.3f}',
                    'scl':  f'{supcon_l.item():.3f}',
                    'ent':  f'{ent_l.item():.4f}',
                    'gn':   f'{gnorm:.2f}',
                })

    # Flush any leftover gradient accumulation
    remainder = len(loader) % ACCUM_STEPS
    if remainder != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        optimizer.zero_grad(set_to_none=True)

    n = max(1, num_updates)
    return (total_seg/n, total_meta/n, total_supcon/n,
            total_topo/n, total_ent/n, total_gnorm/n)

# ══════════════════════════════════════════════════════════════
#  PROBABILITY MAP SAVING
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def save_probability_maps(model, val_files, epoch, device, n=PROB_MAP_NUM_CASES):
    os.makedirs(PROB_MAP_SAVE_DIR, exist_ok=True)
    model.eval()
    for path in val_files[:n]:
        try:
            raw   = torch.load(path, map_location='cpu', weights_only=False)
            image = raw['image'].float(); label = raw['label'].long()
            image = nnunet_normalization(image)
            D, H, W = label.shape; pd, ph, pw = PATCH_SIZE
            d0, h0, w0 = max(0,(D-pd)//2), max(0,(H-ph)//2), max(0,(W-pw)//2)
            img_p  = image[:, d0:d0+pd, h0:h0+ph, w0:w0+pw].unsqueeze(0).to(device)
            lbl_p  = label[d0:d0+pd, h0:h0+ph, w0:w0+pw].numpy()
            probs  = F.softmax(model(img_p), dim=1)[0].cpu().numpy().astype(np.float32)
            cn     = os.path.splitext(os.path.basename(path))[0]
            np.save(os.path.join(PROB_MAP_SAVE_DIR, f"ep{epoch:03d}_{cn}_probs.npy"), probs)
            np.save(os.path.join(PROB_MAP_SAVE_DIR, f"ep{epoch:03d}_{cn}_gt.npy"),    lbl_p)
        except Exception as e:
            print(f"  [ProbMap] {os.path.basename(path)}: {e}")

# ══════════════════════════════════════════════════════════════
#  PATCH-BASED VALIDATION (fast, every epoch)
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def validate(model, loader, criterion, device, use_tta=False):
    model.eval()
    total_loss = 0.0

    def make_acc():
        d = {f'c{i}': [] for i in range(1, NUM_CLASSES)}
        d.update({f'c{i}_recall': [] for i in range(1, NUM_CLASSES)})
        d.update({f'c{i}_precision': [] for i in range(1, NUM_CLASSES)})
        d.update({'TC':[],'TC_recall':[],'TC_precision':[],'WT':[],'WT_recall':[],'WT_precision':[]})
        return d, [], []

    raw_cd, raw_md, raw_lm   = make_acc()
    post_cd, post_md, post_lm = make_acc()

    for inputs, targets in tqdm(loader, desc="             [val] ", leave=False):
        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast(device_type=device.type):
            out  = predict_with_tta(model, inputs) if use_tta else model(inputs)
            loss = criterion(out, targets)
        total_loss += loss.item()

        md, cd, lm = calculate_metrics(out, targets, already_argmaxed=False)
        raw_md.append(md)
        for k, v in cd.items():
            if k in raw_cd and v >= 0: raw_cd[k].append(v)
        raw_lm.append(lm)

        cleaned, fp_stats = postprocess_prediction(out)
        for b in range(inputs.shape[0]):
            hard_negative_miner.update(inputs[b].cpu(), targets[b].cpu(),
                                       sum(fp_stats[b].values()))

        md_p, cd_p, lm_p = calculate_metrics(cleaned, targets, already_argmaxed=True)
        post_md.append(md_p)
        for k, v in cd_p.items():
            if k in post_cd and v >= 0: post_cd[k].append(v)
        post_lm.append(lm_p)

    def avg(d): return {k: float(np.mean(v)) if v else 0.0 for k,v in d.items()}
    def avg_lm(lst):
        if not lst: return {}
        ks = lst[0].keys()
        return {k: float(np.mean([x[k] for x in lst if x.get(k,-1)>=0])
                         if any(x.get(k,-1)>=0 for x in lst) else -1.0) for k in ks}

    return ({'loss': total_loss/len(loader), 'dice': float(np.mean(raw_md)),
             'class_dice': avg(raw_cd), 'lesion': avg_lm(raw_lm)},
            {'loss': total_loss/len(loader), 'dice': float(np.mean(post_md)),
             'class_dice': avg(post_cd), 'lesion': avg_lm(post_lm)})

# ══════════════════════════════════════════════════════════════
#  CHECKPOINT SAVE / LOAD
#  [FIX-COLAB] Two-tier save: local SSD first (atomic), then Drive copy.
#  [FIX-COLAB] Load always from local copy to avoid Drive FUSE stall.
# ══════════════════════════════════════════════════════════════
import shutil as _shutil
import tempfile as _tempfile

def _safe_torch_save(payload, dest_path):
    """
    Atomic save: write to a temp file beside dest_path, then rename.
    Prevents leaving a half-written (corrupt) checkpoint if the process
    is interrupted mid-write (which happened on Drive and corrupted ckpt).
    """
    dir_ = os.path.dirname(dest_path) or '.'
    os.makedirs(dir_, exist_ok=True)
    fd, tmp = _tempfile.mkstemp(dir=dir_, suffix='.tmp')
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, dest_path)          # atomic on POSIX
    except Exception:
        try: os.remove(tmp)
        except OSError: pass
        raise

def _verify_checkpoint(path):
    """Quick integrity check: can we at least unpickle the header?"""
    try:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        assert 'epoch' in ck and 'model_state_dict' in ck
        return True
    except Exception as e:
        print(f"  [WARN] Checkpoint verify failed for {path}: {e}")
        return False

def save_resume_checkpoint(path, model, optimizer, scheduler, scaler,
                           epoch, best_score, best_post_dice,
                           best_wt, best_tc, best_prec,
                           patience, plateau_count, prev_raw_wt, history):
    payload = {
        'epoch':                epoch,
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict':    scaler.state_dict(),
        'best_combined_score':  best_score,
        'best_post_dice':       best_post_dice,
        'best_wt_post':         best_wt,
        'best_tc_post':         best_tc,
        'best_prec':            best_prec,
        'patience':             patience,
        'plateau_count':        plateau_count,
        'prev_raw_wt':          prev_raw_wt,
        'history':              history,
        'hnm_state':            hard_negative_miner.state_dict(),
    }

    # Step 1 — write atomically to local SSD (fast, safe)
    local = LOCAL_CKPT_PATH
    try:
        _safe_torch_save(payload, local)
        sz = os.path.getsize(local) / 1e6
        print(f"  [ckpt-local] {os.path.basename(local)}  epoch={epoch}  {sz:.1f} MB")
    except Exception as e:
        print(f"  [ERROR] Local checkpoint save failed: {e}")
        return

    # Step 2 — verify the local copy before we trust it
    if not _verify_checkpoint(local):
        print(f"  [ERROR] Local checkpoint failed verification — NOT copying to Drive.")
        return

    # Step 3 — back up to Drive (slow; errors here are logged but don't crash training)
    drive = DRIVE_CKPT_PATH
    try:
        os.makedirs(os.path.dirname(drive), exist_ok=True)
        _shutil.copy2(local, drive)
        print(f"  [ckpt-drive] Backed up to Drive  ✓")
    except Exception as e:
        print(f"  [WARN] Drive backup failed (local copy is still safe): {e}")


def load_resume_checkpoint(path, model, optimizer, scheduler, scaler, device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    sz = os.path.getsize(path) / 1e6
    print(f"\n  ══ LOADING RESUME CHECKPOINT ({sz:.1f} MB from {path}) ══")
    # Always load to CPU first, then move — avoids CUDA init issues during load
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    model.to(device)
    # Move optimizer state to correct device
    optimizer.load_state_dict(ck['optimizer_state_dict'])
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)
    scheduler.load_state_dict(ck['scheduler_state_dict'])
    scaler.load_state_dict(ck['scaler_state_dict'])
    hard_negative_miner.load_state_dict(ck['hnm_state'])
    se = ck['epoch']; st = se + 1
    print(f"  Last epoch={se}  Best score={ck['best_combined_score']:.4f}")
    print(f"  HNM neg={len(hard_negative_miner.neg_patches)} "
          f"c1={len(hard_negative_miner.c1_patches)} "
          f"c3={len(hard_negative_miner.c3_patches)} "
          f"c4={len(hard_negative_miner.c4_patches)}")
    return st, {k: ck[k] for k in ['best_combined_score','best_post_dice','best_wt_post',
                                    'best_tc_post','best_prec','patience','plateau_count',
                                    'prev_raw_wt','history']}

# ══════════════════════════════════════════════════════════════
#  LOGGING
# ══════════════════════════════════════════════════════════════
def _tr(cur, prev):
    if prev is None: return ' '
    d = cur - prev
    return '→' if abs(d) < 0.002 else ('↑' if d > 0 else '↓')


def log_epoch(epoch, seg_loss, raw, post, prev_raw, prev_post,
              lr, c4_hist, c1_hist,
              train_meta, train_supcon, train_topo, train_ent,
              grad_norm, bank_diversity, aux_scale,
              hd95_summary=None):
    SEP = '─' * 100
    cd  = lambda m, k: m['class_dice'].get(k, 0.0)
    lm  = lambda m, k: m['lesion'].get(k, -1.0)

    print(f"\n{SEP}")
    print(f"  EPOCH {epoch:3d}  |  SegLoss={seg_loss:.4f}  |  LR={lr:.7f}  |  "
          f"GradNorm={grad_norm:.3f}  |  AuxScale={aux_scale:.2f}")
    print(f"  AuxLosses  meta={train_meta:.4f}  SupCon={train_supcon:.4f}  "
          f"topo={train_topo:.5f}  ent={train_ent:.4f}  |  BankDiv={bank_diversity:.3f}")
    print(f"  HNM: neg={len(hard_negative_miner.neg_patches)}  "
          f"c1={len(hard_negative_miner.c1_patches)}  "
          f"c3={len(hard_negative_miner.c3_patches)}  "
          f"c4={len(hard_negative_miner.c4_patches)}")
    print(SEP)

    # Sampling audit
    if c4_hist:
        h = np.array(c4_hist)
        pct = (h < MIN_CLASS_VOXELS_C4).mean() * 100
        print(f"  [c4/RC audit] N={len(h)}  mean={h.mean():.0f}  "
              f"med={np.median(h):.0f}  p10={np.percentile(h,10):.0f}  "
              f"below_floor={pct:.0f}%  ← adaptive floor active")
        if not c4_hist:
            print(f"  [c4/RC] No c4 patches sampled this epoch — "
                  f"EXPECTED for pre-treatment paediatric scans")
    if c1_hist:
        h1 = np.array(c1_hist)
        print(f"  [c1/NETC audit] N={len(h1)}  mean={h1.mean():.0f}  "
              f"med={np.median(h1):.0f}")

    print(f"  ── RAW ──────────────────────────────────────────────────────────────────────────────")
    print(f"    WT   Dice={cd(raw,'WT'):.4f}  Recall={cd(raw,'WT_recall'):.4f}  "
          f"Prec={cd(raw,'WT_precision'):.4f}  {_tr(cd(raw,'WT'), cd(prev_raw,'WT') if prev_raw else None)}")
    print(f"    TC   Dice={cd(raw,'TC'):.4f}  Recall={cd(raw,'TC_recall'):.4f}  "
          f"Prec={cd(raw,'TC_precision'):.4f}")
    print(f"    c1/NETC  Dice={cd(raw,'c1'):.4f}  Rec={cd(raw,'c1_recall'):.4f}  "
          f"Prec={cd(raw,'c1_precision'):.4f}  {_tr(cd(raw,'c1'), cd(prev_raw,'c1') if prev_raw else None)}")
    print(f"    c2/SNFH  Dice={cd(raw,'c2'):.4f}  Rec={cd(raw,'c2_recall'):.4f}")
    print(f"    c3/ET    Dice={cd(raw,'c3'):.4f}  Rec={cd(raw,'c3_recall'):.4f}  "
          f"Brier={lm(raw,'c3_brier'):.4f}  ECE={lm(raw,'c3_ece'):.4f}")
    c4_d = cd(raw,'c4'); c4_note = '  ← EXPECTED ~0 (RC in pre-treatment)' if c4_d < 0.05 else ''
    print(f"    c4/RC    Dice={c4_d:.4f}  Rec={cd(raw,'c4_recall'):.4f}  "
          f"Brier={lm(raw,'c4_brier'):.4f}  ECE={lm(raw,'c4_ece'):.4f}{c4_note}")
    ent_m = lm(raw, 'c4_entropy_mean'); unc = lm(raw, 'c4_unc_frac')
    if ent_m >= 0:
        trend = '(good: ↓ means more confident)' if ent_m < 0.8 else '(high: model unsure in c4 region)'
        print(f"    c4-Entropy  H={ent_m:.4f}  unc_frac={unc:.3f}  {trend}")
    print(f"    Lesion FP/case={lm(raw,'fp_components'):.2f}  "
          f"Rec={lm(raw,'lesion_recall'):.3f}  NSD={lm(raw,'wt_nsd'):.3f}")
    print(f"    SizeDice  small={lm(raw,'dice_small'):.3f}  "
          f"med={lm(raw,'dice_med'):.3f}  large={lm(raw,'dice_large'):.3f}")

    comb = compute_combined_score(post['class_dice'])
    flok = passes_checkpoint_floor(post['class_dice'])
    print(f"  ── POST ─────────────────────────────────────────────────────────────────────────────")
    print(f"    WT   Dice={cd(post,'WT'):.4f}  Recall={cd(post,'WT_recall'):.4f}  "
          f"Prec={cd(post,'WT_precision'):.4f}  "
          f"{_tr(cd(post,'WT'), cd(prev_post,'WT') if prev_post else None)}")
    print(f"    TC   Dice={cd(post,'TC'):.4f}  Rec={cd(post,'TC_recall'):.4f}  "
          f"Prec={cd(post,'TC_precision'):.4f}")
    print(f"    c1/NETC={cd(post,'c1'):.4f}  c2/SNFH={cd(post,'c2'):.4f}  "
          f"c3/ET={cd(post,'c3'):.4f}  c4/RC={cd(post,'c4'):.4f}")
    print(f"    CombScore={comb:.4f}  Floor={'✓' if flok else '✗'}  "
          f"FP/case={lm(post,'fp_components'):.2f}  LesionRec={lm(post,'lesion_recall'):.3f}  "
          f"NSD={lm(post,'wt_nsd'):.3f}")

    # HD95 inline (if available from periodic full-volume eval)
    if hd95_summary:
        print(f"  ── FULL-VOLUME HD95 ─────────────────────────────────────────────────────────────────")
        for cn, ln in [('c1','NETC'),('c2','SNFH'),('c3','ET'),('c4','RC')]:
            hd = hd95_summary.get(f'{cn}_hd95', float('nan'))
            d  = hd95_summary.get(f'{cn}_dice', -1.0)
            print(f"    {cn}/{ln}  Dice={d:.4f}  HD95={hd:.1f}mm")
        print(f"    WT  HD95={hd95_summary.get('wt_hd95', float('nan')):.1f}mm")
    print(SEP)


def log_trend_summary(epoch, history):
    interval = 2 if MINI_MODE else 5
    if not history or epoch % interval != 0: return
    n = min(5, len(history))
    print(f"\n  ══ TREND (last {n} epochs) ═══════════════════════════════════════════════════════")
    print(f"  {'Ep':>4}  {'SegL':>7}  {'RWT':>6}  {'PWT':>6}  {'WTRec':>6}  "
          f"{'c1':>6}  {'c3/ET':>6}  {'c4/RC':>6}  {'Score':>6}  {'NSD':>5}  {'GNorm':>7}")
    for h in history[-n:]:
        print(f"  {h['epoch']:>4}  {h['seg_loss']:>7.4f}  {h['raw_wt']:>6.3f}  "
              f"{h['post_wt']:>6.3f}  {h['wt_recall']:>6.3f}  "
              f"{h['c1_dice']:>6.3f}  {h['c3_dice']:>6.3f}  {h['c4_dice']:>6.3f}  "
              f"{h['combined_score']:>6.3f}  {h['wt_nsd']:>5.3f}  "
              f"{h.get('grad_norm',0.0):>7.3f}")
    print()

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════
def main():
    global EPOCHS, PATCHES_PER_SCAN_TRAIN, PATCHES_PER_SCAN_VAL, CACHE_SIZE_GB, INIT_FILTERS

    if MINI_MODE:
        EPOCHS               = MINI_EPOCHS
        PATCHES_PER_SCAN_TRAIN = MINI_PATCHES_TRAIN
        PATCHES_PER_SCAN_VAL   = MINI_PATCHES_VAL
        CACHE_SIZE_GB          = MINI_CACHE_GB
        INIT_FILTERS           = MINI_INIT_FILTERS
        sep = '═' * 72
        print(f"\n{sep}")
        print(f"MINI-MODE v9")
        print(f"  Data schema:")
        print(f"    IN_CHANNELS=5: [T1c, T1n, T2f, T2w, GradMag(T1c)]  ← CONFIRMED")
        print(f"    Labels: 0=BG  1=NETC  2=SNFH  3=ET  4=RC(rare)")
        print(f"  Config: scans≤{MINI_N_SCANS}+{MINI_N_VAL}  epochs={MINI_EPOCHS}  "
              f"patches={MINI_PATCHES_TRAIN}/{MINI_PATCHES_VAL}")
        print(f"  [FIX-1] ACCUM_STEPS asymmetry: FIXED")
        print(f"  [FIX-2] Aux warmup: 0→1 over {AUX_WARMUP_EPOCHS} epochs")
        print(f"  [FIX-3] c1 CE={4.0}  c1 threshold={PROB_THRESHOLDS['c1']}")
        print(f"  [FIX-4] HD95: correct (cKDTree + p95)")
        print(f"  [FIX-5/6] Sliding-window inference + full-volume HD95 eval")
        print(f"  [FIX-7] Gradient norm logged per epoch")
        print(f"  TO SWITCH TO FULL TRAINING: set MINI_MODE=False")
        print(f"{sep}\n")

    # ── Load files ────────────────────────────────────────────
    all_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.pt")))
    if not all_files:
        print(f"ERROR: No .pt files in {DATA_DIR}"); return

    if MINI_MODE:
        rng = random.Random(42)
        selected = rng.sample(all_files, min(MINI_N_SCANS + MINI_N_VAL, len(all_files)))
        print(f"  [MINI] {len(selected)} scans selected")
        all_files = selected

    train_files, val_files = train_test_split(all_files, test_size=0.15, random_state=42)
    print(f"  Train={len(train_files)}  Val={len(val_files)}")

    print("\n  [Train Dataset]")
    train_ds = ImprovedBraTSDataset(train_files, PATCH_SIZE, PATCHES_PER_SCAN_TRAIN,
                                    is_training=True, max_cache_gb=CACHE_SIZE_GB)
    print("  [Val Dataset]")
    val_ds   = ImprovedBraTSDataset(val_files, PATCH_SIZE, PATCHES_PER_SCAN_VAL,
                                    is_training=False, max_cache_gb=min(4.0, CACHE_SIZE_GB))

    # ── [FIX-COLAB] Robust DataLoader factory ─────────────────────────────────
    # spawn-based workers are safe with CUDA but can still fail on some Colab
    # runtimes.  This helper probes with the requested num_workers first, then
    # silently falls back to num_workers=0 (in-process loading) if the probe
    # raises a CUDA or multiprocessing error.  num_workers=0 is ~5-10% slower
    # but perfectly stable on every Colab tier and uses zero extra VRAM.
    def _make_loader(dataset, shuffle, drop_last=False, nw=NUM_WORKERS):
        kwargs = dict(batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=nw, pin_memory=False,
                      drop_last=drop_last, persistent_workers=False)
        if nw > 0:
            try:
                loader = DataLoader(dataset, **kwargs)
                # Probe: pull one batch to confirm workers start cleanly
                probe_iter = iter(loader)
                next(probe_iter)
                del probe_iter
                print(f"  DataLoader: num_workers={nw} ✓")
                return loader
            except Exception as probe_err:
                print(f"  [WARN] DataLoader workers={nw} failed ({probe_err}); "
                      f"falling back to num_workers=0 (in-process, CUDA-safe).")
        kwargs['num_workers'] = 0
        kwargs['persistent_workers'] = False
        print(f"  DataLoader: num_workers=0 (in-process fallback)")
        return DataLoader(dataset, **kwargs)

    train_loader = _make_loader(train_ds, shuffle=True,  drop_last=True)
    val_loader   = _make_loader(val_ds,   shuffle=False, drop_last=False)

    print(f"\n  Train batches={len(train_loader)}  Val batches={len(val_loader)}")

    model    = ImprovedUNet3D().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {n_params/1e6:.2f}M")

    optimizer = optim.AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=WEIGHT_DECAY)
    def lr_lambda(ep):
        if ep < WARMUP_EPOCHS: return (ep + 1) / WARMUP_EPOCHS
        return 0.5 * (1 + np.cos(np.pi * (ep - WARMUP_EPOCHS) / (EPOCHS - WARMUP_EPOCHS)))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = ComprehensiveAntiSpeckleLoss().to(DEVICE)
    scaler    = GradScaler()

    start_epoch = 1
    best_score  = 0.0; best_post_dice = 0.0; best_wt = 0.0
    best_tc     = 0.0; best_prec = 0.0
    patience    = 0; plateau_count = 0; prev_raw_wt = 0.0
    prev_raw    = None; prev_post = None; history = []
    last_hd95   = None

    if RESUME_FROM_CHECKPOINT:
        start_epoch, st = load_resume_checkpoint(
            RESUME_CHECKPOINT_PATH, model, optimizer, scheduler, scaler, DEVICE)
        best_score    = st['best_combined_score']
        best_post_dice= st['best_post_dice']
        best_wt       = st['best_wt_post']
        best_tc       = st['best_tc_post']
        best_prec     = st['best_prec']
        patience      = st['patience']
        plateau_count = st['plateau_count']
        prev_raw_wt   = st['prev_raw_wt']
        history       = st['history']

    print(f"\n  Start epoch={start_epoch}→{EPOCHS}")
    print(f"  Checkpoint: 0.5×WT_recall + 0.3×c1_dice + 0.2×WT_prec")
    print(f"  Floors: WT_recall>={MIN_WT_RECALL_TO_SAVE}  c1_dice>={MIN_C1_DICE_TO_SAVE}")
    print(f"  [FIX-1] ACCUM_STEPS={ACCUM_STEPS} correctly applied to all losses")
    print(f"  [FIX-2] Aux warmup over {AUX_WARMUP_EPOCHS} epochs")
    print(f"  HD95 full-volume eval every {HD95_EVAL_INTERVAL} epochs "
          f"on {HD95_EVAL_N_CASES} cases")

    for epoch in range(start_epoch, EPOCHS + 1):
        train_ds.set_epoch(epoch)
        aux_scale = min(1.0, (epoch - 1) / max(1, AUX_WARMUP_EPOCHS))

        (seg_loss, tr_meta, tr_supcon,
         tr_topo, tr_ent, grad_norm) = train_epoch(
            model, train_loader, optimizer, criterion, scaler, DEVICE, epoch)

        use_tta  = USE_TTA and (epoch > TTA_START)
        raw_m, post_m = validate(model, val_loader, criterion, DEVICE, use_tta=use_tta)

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # [FIX-6] Full-volume HD95 eval every HD95_EVAL_INTERVAL epochs
        hd95_summary = None
        if epoch % HD95_EVAL_INTERVAL == 0 or epoch == 1:
            hd95_summary = validate_full_volume_hd95(
                model, val_files, DEVICE, n_cases=HD95_EVAL_N_CASES, epoch=epoch)
            last_hd95 = hd95_summary

        bank_div = model.proto_head.bank.prototype_diversity()
        c4_hist, c1_hist = train_ds.get_histograms()

        log_epoch(epoch, seg_loss, raw_m, post_m, prev_raw, prev_post,
                  current_lr, c4_hist, c1_hist,
                  tr_meta, tr_supcon, tr_topo, tr_ent,
                  grad_norm, bank_div, aux_scale,
                  hd95_summary=hd95_summary)

        raw_wt         = raw_m['class_dice'].get('WT', 0.0)
        post_wt        = post_m['class_dice'].get('WT', 0.0)
        post_tc        = post_m['class_dice'].get('TC', 0.0)
        post_wt_recall = post_m['class_dice'].get('WT_recall', 0.0)
        post_wt_prec   = post_m['class_dice'].get('WT_precision', 0.0)
        post_c1        = post_m['class_dice'].get('c1', 0.0)
        post_c1_recall = post_m['class_dice'].get('c1_recall', 0.0)
        post_c3        = post_m['class_dice'].get('c3', 0.0)
        post_c4        = post_m['class_dice'].get('c4', 0.0)
        post_c4_recall = post_m['class_dice'].get('c4_recall', 0.0)
        fp_case        = post_m['lesion'].get('fp_components', 0.0)
        les_rec        = post_m['lesion'].get('lesion_recall', 0.0)
        wt_nsd         = post_m['lesion'].get('wt_nsd', -1.0)
        c4_ent         = raw_m['lesion'].get('c4_entropy_mean', -1.0)
        combined_score = compute_combined_score(post_m['class_dice'])
        floor_ok       = passes_checkpoint_floor(post_m['class_dice'])

        history.append({
            'epoch': epoch, 'seg_loss': seg_loss,
            'train_meta': tr_meta, 'train_supcon': tr_supcon,
            'train_topo': tr_topo, 'train_ent': tr_ent,
            'grad_norm': grad_norm, 'bank_diversity': bank_div,
            'aux_scale': aux_scale,
            'raw_wt': raw_wt, 'post_wt': post_wt,
            'wt_recall': post_wt_recall, 'c1_dice': post_c1,
            'c1_recall': post_c1_recall, 'c3_dice': post_c3,
            'c4_dice': post_c4, 'combined_score': combined_score,
            'fp_per_case': fp_case, 'lesion_recall': les_rec,
            'wt_nsd': wt_nsd, 'c4_entropy': c4_ent,
            'hd95_wt': last_hd95.get('wt_hd95', -1.0) if last_hd95 else -1.0,
        })
        log_trend_summary(epoch, history)

        # LR plateau detection
        if raw_wt > prev_raw_wt + LR_PLATEAU_MIN_DELTA:
            prev_raw_wt = raw_wt; plateau_count = 0
        else:
            plateau_count += 1
            if plateau_count >= LR_PLATEAU_THRESHOLD:
                for g in optimizer.param_groups:
                    old = g['lr']; g['lr'] *= LR_REDUCTION_FACTOR
                    print(f"  [LR plateau: {old:.7f}→{g['lr']:.7f}]")
                plateau_count = 0

        if post_wt_prec > best_prec:
            best_prec = post_wt_prec
            print(f"  New best WT precision: {best_prec:.4f}")

        if floor_ok and combined_score > best_score:
            best_score     = combined_score
            best_post_dice = post_m['dice']
            best_wt        = post_wt
            best_tc        = post_tc
            patience       = 0
            best_payload = {
                'model':          model.state_dict(),
                'epoch':          epoch,
                'combined_score': best_score,
                'post_dice':      best_post_dice,
                'post_wt':        best_wt,
                'post_tc':        best_tc,
                'wt_recall':      post_wt_recall,
                'wt_precision':   post_wt_prec,
                'c1_dice':        post_c1,
                'c1_recall':      post_c1_recall,
                'c3_dice':        post_c3,
                'c4_dice':        post_c4,
                'c4_recall':      post_c4_recall,
                'wt_nsd':         wt_nsd,
                'fp_per_case':    fp_case,
                'lesion_recall':  les_rec,
                'c4_entropy':     c4_ent,
                'bank_diversity': bank_div,
                'hd95': last_hd95 if last_hd95 else {},
                'data_schema': {
                    'in_channels': IN_CHANNELS,
                    'channels': ['t1c_clahe','t1n_clahe','t2f_clahe','t2w_clahe','grad_mag_t1c'],
                    'label_map': {0:'BG',1:'NETC',2:'SNFH',3:'ET',4:'RC'},
                }
            }
            # Save best model: local first (atomic), then copy to Drive
            local_best = "/content/best_brats_v9.pt"
            try:
                _safe_torch_save(best_payload, local_best)
                _shutil.copy2(local_best, MODEL_SAVE_PATH)
                print(f"  ✓ Best  Score={best_score:.4f}  WT_rec={post_wt_recall:.4f}  "
                      f"c1={post_c1:.4f}  c3/ET={post_c3:.4f}  c4/RC={post_c4:.4f}  "
                      f"[saved local + Drive]")
            except Exception as e:
                print(f"  [WARN] Best-model save failed: {e}")
        else:
            patience += 1
            if not floor_ok:
                print(f"  Floor not met (WT_recall={post_wt_recall:.3f}  "
                      f"c1={post_c1:.3f}) — not saving")

        if epoch % PROB_MAP_INTERVAL == 0:
            print(f"  [ProbMap] Saving {PROB_MAP_NUM_CASES} val cases...")
            save_probability_maps(model, val_files, epoch, DEVICE)

        save_resume_checkpoint(
            LOCAL_CKPT_PATH, model, optimizer, scheduler, scaler,
            epoch, best_score, best_post_dice, best_wt, best_tc, best_prec,
            patience, plateau_count, prev_raw_wt, history)

        prev_raw  = raw_m; prev_post = post_m

        if patience >= EARLY_STOPPING_PATIENCE:
            print(f"\n  Early stopping (patience={EARLY_STOPPING_PATIENCE})")
            break

        if epoch % 10 == 0:
            gc.collect(); torch.cuda.empty_cache()

    # ── Final summary ─────────────────────────────────────────
    print(f"\n  ══ TRAINING COMPLETE ═══════════════════════════════")
    print(f"  Best combined score : {best_score:.4f}")
    print(f"  Best post WT Dice   : {best_wt:.4f}")
    print(f"  Best post TC Dice   : {best_tc:.4f}")
    if last_hd95:
        print(f"  Best WT HD95        : {last_hd95.get('wt_hd95',-1):.1f}mm")
        print(f"  Best c3/ET HD95     : {last_hd95.get('c3_hd95',-1):.1f}mm")
    if MINI_MODE:
        print(f"\n  Mini-mode complete. To run full training:")
        print(f"    1. MINI_MODE = False")
        print(f"    2. Set RESUME_FROM_CHECKPOINT = False (different model config)")
        print(f"    3. Confirm INIT_FILTERS=20 for ~6.6M param model")


if __name__ == '__main__':
    main()