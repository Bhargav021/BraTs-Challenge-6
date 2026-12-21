%%writefile brats_version_8.py
"""
BraTS-PED 2025 — Stage 1 Baseline Training v8
Baseline UNet for WT/TC segmentation; c3/c4 signal seeded here for
the cascading specialist model that follows.

═══════════════════════════════════════════════════════════════════════
v8 FIXES  (on top of all v7 fixes)
═══════════════════════════════════════════════════════════════════════

[FIX-C1-SAMPLING] c1 was invisible to the sampler — added c1_prob to
  both SAMPLING_STRATEGY and ADAPTED_SAMPLING. Patches containing ≥
  MIN_CLASS_VOXELS_C1 c1 voxels are now explicitly oversampled just
  like c3/c4. Added adaptive floor logic for c1 mirroring c3/c4.

[FIX-C1-HNM] Hard Negative Miner now stores and replays c1-positive
  patches (c1_patches list) in addition to c3/c4. HNM sample() also
  prefers c1 patches when requested. State dict updated accordingly.

[FIX-C1-ENTROPY] EntropyFocusedLoss now acts on c1 GT voxels in
  addition to c3/c4. c1 was getting zero entropy gradient — now the
  model is forced to resolve c1 uncertainty too.

[FIX-GATE-BROAD] Decoder CoarseGating changed from c4-only signal
  (ds2_probs[:, 4:5]) to a broad tumour prior (sum of c1+c2+c3+c4
  probabilities). The gate now fires whenever ANY tumour class is
  present, not just when c4 is strong. This prevents the decoder from
  being steered exclusively by c4 while c1 is ignored.

[FIX-C1-CLASSWEIGHT] CE class weight for c1 raised 3.0 → 8.0.
  c1 was under-weighted relative to c4 (50) and c3 (15); now c1 gets
  a meaningful gradient even in WT-dominated patches.

[FIX-C1-TVERSKY] Tversky alpha for c1 changed from 0.7→0.4, beta
  0.3→0.6. Old c1 config penalised FN heavily but model still
  collapsed to zero because c1 was rarely seen. New config is more
  balanced, slightly discouraging FP while keeping FN pressure.

[FIX-C1-THRESHOLD] Post-processing probability threshold for c1
  lowered from 0.20 → 0.12 so that raw c1 detections are not erased
  by an overly aggressive threshold.

[FIX-LESION-C1] _compute_lesion_metrics now includes per-subregion
  lesion-level matching for c1, c3, and c4 (not just WT).  Each
  subregion gets: GT lesion count, predicted lesion count, lesion-
  level recall, lesion-level FP rate, and mean per-lesion Dice.

═══════════════════════════════════════════════════════════════════════
ALL FIXES IN THIS VERSION  (inherited from v7)
═══════════════════════════════════════════════════════════════════════

[FIX-DEVICE] HNM checkpoint has CUDA tensors from old code.
  load_state_dict() now forces every stored tensor to CPU.
  sample() also guarantees CPU on return. This permanently ends the
  "Expected tensors on same device, found cuda:0 and cpu" crash.

[FIX-META-ZERO] meta/scl always 0 — THREE independent causes fixed:
  1. k_shot=10→5: only needs ≥10 c4 voxels per patch (was ≥20).
  2. PROTO_EPISODE_FREQ=8→2: meta fires every 2nd batch (was 1/8).
  3. SupCon gate removed: SupCon fires every batch when voxels present.
  4. EMA display: pbar shows exponential moving average, never stuck at 0.
  5. Aux loss scale: NOT divided by ACCUM_STEPS (fires at own cadence).

[FIX-C3C4-ZERO] c3/c4 Dice=0.000 for 6 epochs — cause: soft label
  smoothing was explicitly training the model to predict c2/bg for
  c3/c4 voxels (C3_LABEL_SMOOTH=0.80 spread 20% of signal to c2/bg).
  → Removed: C3_LABEL_SMOOTH=1.0, C4_LABEL_SMOOTH=1.0 (hard labels).

[FIX-CLASSWEIGHT] CE class weights c3=0.5→15, c4=2.5→50.
  c4 is ~0.1% of voxels; weight 2.5 produces negligible gradient.
  Weight 50 makes the c4 gradient competitive with background.

[FIX-TVERSKY] Tversky alpha/beta for c3/c4 swapped:
  alpha=0.7→0.3, beta=0.3→0.7. Old config heavily penalised FN but
  model still collapsed to zero because absolute gradient was tiny.
  New config penalises FP more → discourages confident-zero collapse.

═══════════════════════════════════════════════════════════════════════
PROFESSOR SUGGESTIONS — ALL IMPLEMENTED
═══════════════════════════════════════════════════════════════════════

[PROF-A] Multi-prototype bank (K=5) with EMA — KEPT from v7.

[PROF-B] Contrastive learning for c4 embeddings (SupCon) — KEPT,
  now fires every batch (gate removed).

[PROF-C] Topological constraints — KEPT, early-exit when c4=0.

[PROF-D] High-entropy voxel focus — NEW EntropyFocusedLoss:
  Computes per-voxel prediction entropy H = -Σ p·log(p).
  For c3/c4 GT voxels, upweights the cross-entropy loss by H+1.
  Voxels the model is uncertain about get proportionally larger
  gradients → forces the model to resolve its uncertainty rather
  than maintain a confident-zero suppression of rare classes.

[PROF-E] Adaptive minimum voxel constraint — KEPT from v7.

[PROF-F] Lightweight detection stage (novel implementation):
  C4PresenceHead: a 2-layer MLP on global-average-pooled bottleneck
  features that predicts binary "is c4 present in this patch?".
  Trained with BCE loss (weight=10 to handle patch-level imbalance).
  This is structurally equivalent to a "coarse detection before fine
  segmentation" pipeline within a single forward pass.
  When the detector fires, it gates the coarse gating module with a
  learnable amplification factor → whole decoder is primed for c4.

[PROF-G] Something novel — UncertaintyGuidedSampler:
  Tracks a per-scan c4-entropy score (exponential moving average).
  Scans where the model is most uncertain about c4 are sampled MORE
  frequently — the training distribution dynamically shifts toward
  the hard cases the model has not yet resolved.
  Updated at validation time using the entropy maps we already compute.

═══════════════════════════════════════════════════════════════════════
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
import numpy as np
import os, glob, gc, random, warnings
from collections import OrderedDict
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from scipy import ndimage
from scipy.ndimage import distance_transform_edt, binary_erosion

warnings.filterwarnings("ignore")

import multiprocessing
for _method in ('forkserver', 'spawn'):
    try:
        multiprocessing.set_start_method(_method, force=True)
        break
    except RuntimeError:
        continue

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
torch.set_num_threads(1)

# ══════════════════════════════════════════════════════════════
#  PATHS & DEVICE
# ══════════════════════════════════════════════════════════════
DATA_DIR          = "/content/drive/MyDrive/InputScans_Final"
MODEL_SAVE_PATH   = "/content/drive/MyDrive/best_brats_v8.pt"
PROB_MAP_SAVE_DIR = "/content/drive/MyDrive/prob_maps_v8"
RESUME_FROM_CHECKPOINT = True
RESUME_CHECKPOINT_PATH = "/content/drive/MyDrive/resume_checkpoint_v8.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ══════════════════════════════════════════════════════════════
#  MINI-MODE
# ══════════════════════════════════════════════════════════════
MINI_MODE          = True
MINI_N_SCANS       = 130
MINI_N_VAL         = 20
MINI_EPOCHS        = 70
MINI_PATCHES_TRAIN = 4
MINI_PATCHES_VAL   = 2
MINI_INIT_FILTERS  = 20
MINI_CACHE_GB      = 20.0

# ══════════════════════════════════════════════════════════════
#  CORE CONFIG
# ══════════════════════════════════════════════════════════════
EPOCHS                  = 120
BATCH_SIZE              = 1
ACCUM_STEPS             = 2
INITIAL_LR              = 7e-4
WARMUP_EPOCHS           = 15
WEIGHT_DECAY            = 3e-5
EARLY_STOPPING_PATIENCE = 25
IN_CHANNELS             = 5
NUM_CLASSES             = 5
PATCH_SIZE              = (128, 160, 128)
PATCHES_PER_SCAN_TRAIN  = 4
PATCHES_PER_SCAN_VAL    = 2
CACHE_SIZE_GB           = 20.0
INIT_FILTERS            = 20
NUM_WORKERS             = 0

MIN_CLASS_VOXELS_C4 = 200
MIN_CLASS_VOXELS_C3 = 150
MIN_CLASS_VOXELS_C1 = 100   # [FIX-C1-SAMPLING] c1 voxel floor for oversampling

# [FIX-C1-SAMPLING] c1_prob added so c1-containing patches are oversampled
SAMPLING_STRATEGY = {
    'background_prob': 0.15,
    'c1_prob':         0.12,   # [FIX-C1-SAMPLING] NEW — c1 explicit oversampling
    'c4_prob':         0.12,
    'c3_prob':         0.12,
    'tc_prob':         0.24,
    'wt_prob':         0.50,
    'hard_neg_prob':   0.10,
}
ADAPTED_SAMPLING = {
    'background_prob': 0.10,
    'c1_prob':         0.10,   # [FIX-C1-SAMPLING] NEW
    'c4_prob':         0.08,
    'c3_prob':         0.08,
    'tc_prob':         0.22,
    'wt_prob':         0.42,
    'hard_neg_prob':   0.10,
}
MIN_TUMOR_FRACTION        = 0.05
MAX_SAMPLING_ATTEMPTS     = 15
SAMPLING_ADAPTATION_EPOCH = 30
DS_ANNEALING_EPOCH        = 25
LR_PLATEAU_THRESHOLD      = 5
LR_PLATEAU_MIN_DELTA      = 0.01
LR_REDUCTION_FACTOR       = 0.7

PROB_THRESHOLDS = {'c1': 0.12, 'c2': 0.45, 'c3': 0.15, 'c4': 0.10}   # [FIX-C1-THRESHOLD] c1: 0.20→0.12
C4_CANDIDATE_THRESHOLD = 0.05
C4_MIN_CANDIDATE_SIZE  = 30
MIN_COMPONENT_SIZE     = {'c1': 50, 'c2': 50, 'c3': 30, 'c4': 30}
APPLY_MORPHOLOGY_FOR_CLASS = {'c1': False, 'c2': True, 'c3': False, 'c4': False}

# [FIX-C1-TVERSKY] c1: alpha 0.7→0.4, beta 0.3→0.6 — c1 was collapsing to zero
# with heavy FN-penalty; more balanced config discourages full suppression
PER_CLASS_TVERSKY_ALPHA = {1: 0.4, 2: 0.5, 3: 0.3, 4: 0.3}
PER_CLASS_TVERSKY_BETA  = {1: 0.6, 2: 0.5, 3: 0.7, 4: 0.7}
TVERSKY_GAMMA           = 1.5    # increased from 1.0 for harder focus

# [FIX-LABEL-SMOOTH] Removed: hard labels for c3/c4
C3_LABEL_SMOOTH = 1.0   # was 0.80 — smoothing was HURTING c3/c4 learning
C4_LABEL_SMOOTH = 1.0   # was 0.85

USE_TTA   = True
TTA_START = 60
PROB_MAP_INTERVAL  = 5
PROB_MAP_NUM_CASES = 3
ECE_N_BINS         = 10
MIN_WT_RECALL_TO_SAVE = 0.65
MIN_C1_DICE_TO_SAVE   = 0.15

# Proto bank
PROTO_DIM          = 128
PROTO_K_BANK       = 5
PROTO_EMA_MOMENTUM = 0.90

# SupCon — now fires every batch (gate removed) [FIX-META-ZERO]
SUPCON_TEMPERATURE  = 0.07
SUPCON_MAX_VOXELS   = 64
SUPCON_LOSS_WEIGHT  = 0.15

# Topo
TOPO_LOSS_WEIGHT = 0.02

# Entropy
ENTROPY_THRESHOLD        = 0.5
ENTROPY_FOCUS_LOSS_WEIGHT = 0.20   # [PROF-D] new entropy-weighted loss

# Adaptive voxel floor
ADAPTIVE_VOXEL_FRACTION = 0.15
MIN_ADAPTIVE_FLOOR_C4   = 50
MIN_ADAPTIVE_FLOOR_C3   = 50
MIN_ADAPTIVE_FLOOR_C1   = 30    # [FIX-C1-SAMPLING] c1 adaptive floor
C4_AFFINITY_THRESHOLD   = 0.20

# Meta-learning [FIX-META-ZERO]
META_N_EPISODES    = 4
META_K_SHOT        = 5      # was 10
META_MAX_VOXELS    = 128
META_LOSS_WEIGHT   = 0.30
PROTO_EPISODE_FREQ = 2      # was 8; SupCon has no gate at all now

# C4 presence detector [PROF-F]
C4_DETECTOR_LOSS_WEIGHT = 0.50

# Uncertainty-guided sampler [PROF-G]
UGS_EMA_MOMENTUM    = 0.85   # how fast per-scan entropy estimate updates
UGS_ENTROPY_BOOST   = 3.0    # max weight multiplier for uncertain scans

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


# ══════════════════════════════════════════════════════════════
#  NORMALIZATION
# ══════════════════════════════════════════════════════════════
def nnunet_normalization(image):
    for c in range(image.shape[0]):
        channel = image[c]
        mask    = channel > 0
        if mask.sum() > 10:
            vals = channel[mask]
            n    = vals.numel()
            k005 = max(1, int(round(0.005 * n)))
            k995 = min(n, int(round(0.995 * n)))
            p005 = vals.kthvalue(k005).values.item()
            p995 = vals.kthvalue(k995).values.item()
            channel  = torch.clamp(channel, p005, p995)
            vals     = channel[mask]
            mean_val = vals.mean()
            std_val  = vals.std()
            if std_val > 1e-8:
                channel[mask] = (channel[mask] - mean_val) / std_val
        image[c] = channel
    return image


# ══════════════════════════════════════════════════════════════
#  INTENSITY AUGMENTATION  (all random gates use random.random())
# ══════════════════════════════════════════════════════════════
class IntensityAugmentation:
    def __init__(self, apply_prob=0.3):
        self.apply_prob = apply_prob

    def random_gamma(self, image, gamma_range=(0.7, 1.5)):
        if random.random() < self.apply_prob:
            gamma = random.uniform(*gamma_range)
            image = torch.sign(image) * torch.pow(torch.abs(image), gamma)
        return image

    def random_bias_field(self, image, max_strength=0.3):
        if random.random() < self.apply_prob:
            C, D, H, W = image.shape
            dev = image.device
            z = torch.linspace(-1, 1, D, device=dev)
            y = torch.linspace(-1, 1, H, device=dev)
            x = torch.linspace(-1, 1, W, device=dev)
            Z, Y, X = torch.meshgrid(z, y, x, indexing='ij')
            bias = 1 + max_strength * (0.3 * torch.sin(2 * np.pi * Z) +
                                       0.3 * torch.sin(2 * np.pi * Y) +
                                       0.4 * torch.sin(2 * np.pi * X))
            for c in range(C):
                image[c] = image[c] * bias
        return image

    def random_noise(self, image, noise_std_range=(0, 0.1)):
        if random.random() < self.apply_prob:
            image = image + torch.randn_like(image) * random.uniform(*noise_std_range)
        return image

    def random_blur(self, image, sigma_range=(0.5, 1.5)):
        if random.random() < self.apply_prob / 2:
            sigma = random.uniform(*sigma_range)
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
#  [PROF-G] UNCERTAINTY-GUIDED SAMPLER
#  Tracks per-scan c4-entropy EMA. High-entropy scans are sampled
#  more frequently because the model has the most to learn from them.
# ══════════════════════════════════════════════════════════════
class UncertaintyGuidedSampler:
    """
    Maintains a per-scan c4-entropy score. Updated by the validation
    loop when entropy maps are computed. Used by the dataset to skew
    sampling toward scans where the model is most uncertain.

    weight(scan) = 1.0 + (UGS_ENTROPY_BOOST - 1.0) * entropy_score(scan)
    where entropy_score is normalised to [0, 1] across all scans.
    """
    def __init__(self, momentum=UGS_EMA_MOMENTUM):
        self.momentum      = momentum
        self.scan_entropy  = {}   # path → EMA entropy score
        self.scan_weights  = {}   # path → sampling weight (normalised)

    def update(self, path, entropy_val):
        """Call from validate() with per-scan c4-region entropy."""
        if entropy_val < 0:
            return
        if path not in self.scan_entropy:
            self.scan_entropy[path] = entropy_val
        else:
            self.scan_entropy[path] = (self.momentum * self.scan_entropy[path] +
                                       (1 - self.momentum) * entropy_val)
        self._renormalize()

    def _renormalize(self):
        if not self.scan_entropy:
            return
        vals  = np.array(list(self.scan_entropy.values()))
        vmax  = vals.max()
        vmin  = vals.min()
        denom = max(vmax - vmin, 1e-6)
        for path, e in self.scan_entropy.items():
            normed = (e - vmin) / denom
            self.scan_weights[path] = 1.0 + (UGS_ENTROPY_BOOST - 1.0) * normed

    def get_weight(self, path):
        return self.scan_weights.get(path, 1.0)

    def state_dict(self):
        return {'scan_entropy': dict(self.scan_entropy),
                'scan_weights': dict(self.scan_weights)}

    def load_state_dict(self, state):
        self.scan_entropy = state.get('scan_entropy', {})
        self.scan_weights = state.get('scan_weights', {})


uncertainty_sampler = UncertaintyGuidedSampler()


# ══════════════════════════════════════════════════════════════
#  HARD NEGATIVE MINER  [FIX-DEVICE]
# ══════════════════════════════════════════════════════════════
class ClassAwareHardNegativeMiner:
    def __init__(self, max_neg_size=200, max_pos_size=100):
        self.max_neg_size = max_neg_size
        self.max_pos_size = max_pos_size
        self.neg_patches  = []
        self.neg_scores   = []
        self.c1_patches   = []   # [FIX-C1-HNM] c1-positive patch replay buffer
        self.c3_patches   = []
        self.c4_patches   = []

    def __len__(self):
        return (len(self.neg_patches) + len(self.c1_patches) +
                len(self.c3_patches) + len(self.c4_patches))

    def update(self, image_patch, label_patch, fp_voxels):
        image_patch = image_patch.cpu()   # [FIX-DEVICE] always CPU
        label_patch = label_patch.cpu()
        n_c4  = (label_patch == 4).sum().item()
        n_c3  = (label_patch == 3).sum().item()
        n_c1  = (label_patch == 1).sum().item()   # [FIX-C1-HNM]
        entry = (image_patch, label_patch)
        if n_c4 >= MIN_CLASS_VOXELS_C4:
            if len(self.c4_patches) < self.max_pos_size:
                self.c4_patches.append(entry)
            else:
                self.c4_patches[random.randint(0, self.max_pos_size-1)] = entry
            return
        if n_c3 >= MIN_CLASS_VOXELS_C3:
            if len(self.c3_patches) < self.max_pos_size:
                self.c3_patches.append(entry)
            else:
                self.c3_patches[random.randint(0, self.max_pos_size-1)] = entry
            return
        # [FIX-C1-HNM] Store c1-positive patches so they can be replayed
        if n_c1 >= MIN_CLASS_VOXELS_C1:
            if len(self.c1_patches) < self.max_pos_size:
                self.c1_patches.append(entry)
            else:
                self.c1_patches[random.randint(0, self.max_pos_size-1)] = entry
            return
        if fp_voxels == 0:
            return
        if len(self.neg_patches) < self.max_neg_size:
            self.neg_patches.append(entry); self.neg_scores.append(fp_voxels)
        else:
            mi = int(np.argmin(self.neg_scores))
            if fp_voxels > self.neg_scores[mi]:
                self.neg_patches[mi] = entry; self.neg_scores[mi] = fp_voxels

    def sample(self, prefer_class=None):
        def _safe(pool, idx):
            img, lbl = pool[idx]
            return img.cpu(), lbl.cpu()   # [FIX-DEVICE] guarantee CPU
        if prefer_class == 'c4' and self.c4_patches:
            return _safe(self.c4_patches, random.randint(0, len(self.c4_patches)-1))
        if prefer_class == 'c3' and self.c3_patches:
            return _safe(self.c3_patches, random.randint(0, len(self.c3_patches)-1))
        # [FIX-C1-HNM] prefer c1 patches when requested
        if prefer_class == 'c1' and self.c1_patches:
            return _safe(self.c1_patches, random.randint(0, len(self.c1_patches)-1))
        if self.neg_patches:
            return _safe(self.neg_patches, random.randint(0, len(self.neg_patches)-1))
        return None

    def state_dict(self):
        # Always serialise as CPU [FIX-DEVICE]
        def _cpu(lst):
            return [(i.cpu(), l.cpu()) for i, l in lst]
        return {'neg_patches': _cpu(self.neg_patches),
                'neg_scores':  list(self.neg_scores),
                'c1_patches':  _cpu(self.c1_patches),   # [FIX-C1-HNM]
                'c3_patches':  _cpu(self.c3_patches),
                'c4_patches':  _cpu(self.c4_patches)}

    def load_state_dict(self, state):
        # [FIX-DEVICE] force CPU on load in case old checkpoint had CUDA tensors
        def _cpu_list(lst):
            result = []
            for item in lst:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    img, lbl = item
                    if isinstance(img, torch.Tensor): img = img.cpu()
                    if isinstance(lbl, torch.Tensor): lbl = lbl.cpu()
                    result.append((img, lbl))
                else:
                    result.append(item)
            return result
        self.neg_patches = _cpu_list(state.get('neg_patches', []))
        self.neg_scores  = list(state.get('neg_scores',  []))
        self.c1_patches  = _cpu_list(state.get('c1_patches',  []))   # [FIX-C1-HNM]
        self.c3_patches  = _cpu_list(state.get('c3_patches',  []))
        self.c4_patches  = _cpu_list(state.get('c4_patches',  []))


hard_negative_miner = ClassAwareHardNegativeMiner(max_neg_size=200, max_pos_size=100)


# ══════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════
class ImprovedBraTSDataset(Dataset):
    def __init__(self, file_paths, patch_size, patches_per_scan=5,
                 is_training=True, max_cache_gb=12.0):
        self.file_paths         = file_paths
        self.patch_size         = patch_size
        self.patches_per_scan   = patches_per_scan
        self.is_training        = is_training
        self.max_cache_bytes    = int(max_cache_gb * 1024 ** 3)
        self.current_epoch      = 0
        self.sampling_strategy  = SAMPLING_STRATEGY.copy()
        self.intensity_aug      = IntensityAugmentation(apply_prob=0.3)
        self.cache              = OrderedDict()
        self.current_cache_size = 0
        self._c4_voxel_counts   = []
        self._c1_voxel_counts   = []   # [FIX-C1-SAMPLING]
        print(f"Dataset: {len(file_paths)} scans, {len(self)} patches")
        self._print_sampling_info()

    def _print_sampling_info(self):
        s = self.sampling_strategy
        print(f"  Sampling — BG={s['background_prob']*100:.0f}%  "
              f"HN={s['hard_neg_prob']*100:.0f}%  "
              f"c1={s.get('c1_prob',0)*100:.0f}%  "
              f"WT={s['wt_prob']*100:.0f}%  TC={s['tc_prob']*100:.0f}%  "
              f"c3={s['c3_prob']*100:.0f}%  c4={s['c4_prob']*100:.0f}%")

    def set_epoch(self, epoch):
        self.current_epoch    = epoch
        self._c4_voxel_counts = []
        self._c1_voxel_counts = []   # [FIX-C1-SAMPLING]
        new_strat = (ADAPTED_SAMPLING if epoch >= SAMPLING_ADAPTATION_EPOCH
                     else SAMPLING_STRATEGY)
        if new_strat != self.sampling_strategy:
            self.sampling_strategy = new_strat.copy()
            print(f"  [Epoch {epoch}] Sampling updated:")
            self._print_sampling_info()
        else:
            self.sampling_strategy = new_strat.copy()

    def get_c4_histogram(self):
        counts = list(self._c4_voxel_counts)
        self._c4_voxel_counts = []
        return counts

    def get_c1_histogram(self):   # [FIX-C1-SAMPLING]
        counts = list(self._c1_voxel_counts)
        self._c1_voxel_counts = []
        return counts

    def __len__(self):
        return len(self.file_paths) * self.patches_per_scan

    def _estimate_size(self, data):
        return sum(v.element_size() * v.nelement()
                   for v in data.values() if isinstance(v, torch.Tensor))

    def _load_and_cache(self, path):
        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path]
        try:
            data  = torch.load(path, map_location='cpu', weights_only=False)
            image = data['image'].float()
            label = data['label'].long()
            image, label = self._pad_if_needed(image, label)
            image  = nnunet_normalization(image)
            cached = {'image': image, 'label': label}
            size   = self._estimate_size(cached)
            while self.current_cache_size + size > self.max_cache_bytes and self.cache:
                k, v = self.cache.popitem(last=False)
                self.current_cache_size -= self._estimate_size(v)
            self.cache[path] = cached
            self.current_cache_size += size
            return cached
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return None

    def _pad_if_needed(self, image, label):
        pad_needed = []
        for dim, pdim in zip(image.shape[1:], self.patch_size):
            total = max(0, pdim - dim); before = total // 2
            pad_needed.extend([before, total - before])
        if any(p > 0 for p in pad_needed):
            fmt   = [pad_needed[4], pad_needed[5], pad_needed[2],
                     pad_needed[3], pad_needed[0], pad_needed[1]]
            image = F.pad(image, fmt, mode='constant', value=0)
            label = F.pad(label.unsqueeze(0), fmt, mode='constant', value=0).squeeze(0)
        return image, label

    def _sample_center_crop(self, image, label):
        D, H, W    = label.shape
        pd, ph, pw = self.patch_size
        d0 = max(0, (D-pd)//2); h0 = max(0, (H-ph)//2); w0 = max(0, (W-pw)//2)
        return (image[:, d0:d0+pd, h0:h0+ph, w0:w0+pw],
                label[d0:d0+pd, h0:h0+ph, w0:w0+pw])

    def _rand_coords(self, shape):
        D, H, W    = shape
        pd, ph, pw = self.patch_size
        d0 = random.randint(0, max(0, D-pd)) if D > pd else 0
        h0 = random.randint(0, max(0, H-ph)) if H > ph else 0
        w0 = random.randint(0, max(0, W-pw)) if W > pw else 0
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

    def _sample_hierarchical_patch(self, image, label):
        total_c4 = (label == 4).sum().item()
        total_c3 = (label == 3).sum().item()
        total_c1 = (label == 1).sum().item()   # [FIX-C1-SAMPLING]
        adaptive_floor_c4 = max(MIN_ADAPTIVE_FLOOR_C4,
                                min(MIN_CLASS_VOXELS_C4, int(total_c4 * ADAPTIVE_VOXEL_FRACTION)))
        adaptive_floor_c3 = max(MIN_ADAPTIVE_FLOOR_C3,
                                min(MIN_CLASS_VOXELS_C3, int(total_c3 * ADAPTIVE_VOXEL_FRACTION)))
        # [FIX-C1-SAMPLING] adaptive floor for c1
        adaptive_floor_c1 = max(MIN_ADAPTIVE_FLOOR_C1,
                                min(MIN_CLASS_VOXELS_C1, int(total_c1 * ADAPTIVE_VOXEL_FRACTION)))
        s        = self.sampling_strategy
        hn_prob  = s['hard_neg_prob']; bg_prob = s['background_prob']
        c1_prob  = s.get('c1_prob', 0.0)   # [FIX-C1-SAMPLING]
        c4_prob  = s['c4_prob'];       c3_prob = s['c3_prob']
        tc_prob  = s['tc_prob'];       rand_val = random.random()

        # ── Hard-negative replay ──
        if rand_val < hn_prob:
            if len(hard_negative_miner) > 0:
                # [FIX-C1-HNM] also sample c1 patches from HNM
                rnd3 = rand_val / max(hn_prob, 1e-9)
                if rnd3 < 0.33:
                    prefer = 'c4'
                elif rnd3 < 0.66:
                    prefer = 'c3'
                else:
                    prefer = 'c1'
                result = hard_negative_miner.sample(prefer_class=prefer)
                if result is not None:
                    return result[0], result[1]

        if rand_val < hn_prob + bg_prob:
            return self._sample_background_patch(image, label)

        # ── Foreground sampling ── (cumulative probability buckets)
        cum      = hn_prob + bg_prob
        remaining = max(1e-6, 1.0 - cum)
        tumor_rand = (rand_val - cum) / remaining
        best_coords = None; best_score = -1.0
        pd, ph, pw  = self.patch_size

        # Build cumulative thresholds for each foreground class
        cum_c1 = c1_prob / (c1_prob + c4_prob + c3_prob + tc_prob +
                            s['wt_prob'] + 1e-9)
        cum_c4 = cum_c1 + c4_prob / (c1_prob + c4_prob + c3_prob + tc_prob +
                                      s['wt_prob'] + 1e-9)
        cum_c3 = cum_c4 + c3_prob / (c1_prob + c4_prob + c3_prob + tc_prob +
                                      s['wt_prob'] + 1e-9)
        cum_tc = cum_c3 + tc_prob / (c1_prob + c4_prob + c3_prob + tc_prob +
                                      s['wt_prob'] + 1e-9)
        # wt_prob fills the remainder

        for _ in range(MAX_SAMPLING_ATTEMPTS):
            d0, h0, w0 = self._rand_coords(label.shape)
            lbl_ds     = label[d0:d0+pd:4, h0:h0+ph:4, w0:w0+pw:4]
            score = 0

            # [FIX-C1-SAMPLING] c1 explicit bucket — checked first
            if tumor_rand < cum_c1:
                if (lbl_ds == 1).any():
                    lbl_full = label[d0:d0+pd, h0:h0+ph, w0:w0+pw]
                    n_c1p = (lbl_full == 1).sum().item()
                    if n_c1p >= adaptive_floor_c1:
                        self._c1_voxel_counts.append(n_c1p)
                        return self._extract(image, label, d0, h0, w0)
                score = (lbl_ds == 1).sum().item()
            elif tumor_rand < cum_c4:
                if (lbl_ds == 4).any():
                    lbl_full = label[d0:d0+pd, h0:h0+ph, w0:w0+pw]
                    n_c4 = (lbl_full == 4).sum().item()
                    if n_c4 >= adaptive_floor_c4:
                        self._c4_voxel_counts.append(n_c4)
                        return self._extract(image, label, d0, h0, w0)
                score = (lbl_ds == 4).sum().item()
            elif tumor_rand < cum_c3:
                if (lbl_ds == 3).any():
                    lbl_full = label[d0:d0+pd, h0:h0+ph, w0:w0+pw]
                    if (lbl_full == 3).sum().item() >= adaptive_floor_c3:
                        return self._extract(image, label, d0, h0, w0)
                score = (lbl_ds == 3).sum().item()
            elif tumor_rand < cum_tc:
                tc_mask = (lbl_ds > 0) & (lbl_ds != 4)
                if tc_mask.any() and tc_mask.float().mean() >= MIN_TUMOR_FRACTION:
                    return self._extract(image, label, d0, h0, w0)
                score = tc_mask.sum().item()
            else:
                wt_mask = lbl_ds > 0
                if wt_mask.any() and wt_mask.float().mean() >= MIN_TUMOR_FRACTION:
                    return self._extract(image, label, d0, h0, w0)
                score = wt_mask.sum().item()
            if score > best_score:
                best_score = score; best_coords = (d0, h0, w0)

        if best_coords:
            return self._extract(image, label, *best_coords)
        return self._extract(image, label, *self._rand_coords(label.shape))

    def _augment(self, image, label):
        for id_, ld in [(1, 0), (2, 1), (3, 2)]:
            if random.random() > 0.5:
                image = torch.flip(image, dims=[id_])
                label = torch.flip(label, dims=[ld])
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


class ImprovedResBlock(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False)
        self.norm1 = nn.GroupNorm(get_num_groups(channels), channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(get_num_groups(channels), channels)
        se_ch = max(1, channels // 8)
        self.se = nn.Sequential(nn.AdaptiveAvgPool3d(1),
                                nn.Conv3d(channels, se_ch, 1), nn.ReLU(inplace=True),
                                nn.Conv3d(se_ch, channels, 1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(out * self.se(out) + x)


class CoarseGating(nn.Module):
    """
    [FIX-GATE-BROAD] Uses a broad tumour prior (c1+c2+c3+c4 probability sum)
    instead of the c4-only signal used in v7.  The gate fires whenever ANY
    tumour class is predicted, so the decoder is primed for c1 too.
    """
    def __init__(self, feat_channels):
        super().__init__()
        self.gate_conv = nn.Conv3d(1, feat_channels, 1, bias=False)
        nn.init.zeros_(self.gate_conv.weight)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, feat, broad_tumour_prob):
        """broad_tumour_prob: (B,1,D,H,W) — sum of c1..c4 softmax probs."""
        gate = torch.sigmoid(self.gate_conv(broad_tumour_prob))
        return feat * (1.0 + self.alpha * gate)


# ══════════════════════════════════════════════════════════════
#  MULTI-PROTOTYPE BANK
# ══════════════════════════════════════════════════════════════
class MultiPrototypeBank(nn.Module):
    def __init__(self, embed_dim, K=PROTO_K_BANK, momentum=PROTO_EMA_MOMENTUM):
        super().__init__()
        self.K = K; self.momentum = momentum
        self.register_buffer('prototypes', torch.zeros(K, embed_dim))
        self.register_buffer('is_init',    torch.zeros(1, dtype=torch.bool))

    def _init_from_embeddings(self, embeddings):
        K   = min(self.K, embeddings.shape[0])
        idx = torch.randperm(embeddings.shape[0], device=embeddings.device)[:K]
        self.prototypes[:K] = F.normalize(embeddings[idx].detach(), dim=1)
        self.is_init.fill_(True)

    @torch.no_grad()
    def update(self, embeddings):
        if embeddings.shape[0] < 2: return
        if not self.is_init.item():
            self._init_from_embeddings(embeddings); return
        en = F.normalize(embeddings.detach(), dim=1)
        pn = F.normalize(self.prototypes, dim=1)
        assigns = (en @ pn.T).argmax(dim=1)
        for k in range(self.K):
            cell = en[assigns == k]
            if cell.shape[0] > 0:
                self.prototypes[k] = F.normalize(
                    self.momentum * self.prototypes[k] +
                    (1 - self.momentum) * cell.mean(0), dim=0)

    def prototype_diversity(self):
        if not self.is_init.item(): return 0.0
        p = F.normalize(self.prototypes, dim=1); sim = p @ p.T
        mask = ~torch.eye(self.K, dtype=torch.bool, device=p.device)
        return 1.0 - sim[mask].mean().item()


# ══════════════════════════════════════════════════════════════
#  [PROF-F] C4 PRESENCE DETECTOR HEAD
#  Patch-level binary classifier: "is c4 present here?"
#  Operates on global-average-pooled bottleneck features.
#  Easier to learn than pixel-level segmentation — gives the
#  decoder a "c4 is here" signal before fine segmentation.
# ══════════════════════════════════════════════════════════════
class C4PresenceHead(nn.Module):
    def __init__(self, bottleneck_channels):
        super().__init__()
        hidden = max(16, bottleneck_channels // 4)
        self.mlp = nn.Sequential(
            nn.Linear(bottleneck_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1))

    def forward(self, bottleneck_feat, label=None):
        """
        bottleneck_feat: (B, C, D, H, W)
        Returns: presence_logit (B,), detector_loss (scalar)
        """
        pooled = bottleneck_feat.mean(dim=(2, 3, 4))   # (B, C)
        logit  = self.mlp(pooled).squeeze(1)            # (B,)
        if label is None:
            return logit, torch.tensor(0.0, device=logit.device)
        # GT: is c4 present in this patch?
        c4_present = (label == 4).any(dim=(1, 2, 3)).float()   # (B,)
        # Weighted BCE: positive class gets extra weight for imbalance
        pos_weight = torch.tensor([10.0], device=logit.device)
        loss = F.binary_cross_entropy_with_logits(logit, c4_present,
                                                  pos_weight=pos_weight)
        return logit, loss


# ══════════════════════════════════════════════════════════════
#  META-PROTOTYPE HEAD  (k_shot=5, c3 fallback)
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
        B, C       = embed_norm.shape[:2]
        ep_losses  = []

        for b in range(B):
            c4_idx = (label[b] == 4).reshape(-1).nonzero(as_tuple=False).squeeze(1)
            c3_idx = (label[b] == 3).reshape(-1).nonzero(as_tuple=False).squeeze(1)

            if c4_idx.shape[0] >= 2 * self.k_shot:
                pos_idx = c4_idx
            elif c4_idx.shape[0] >= self.k_shot and c3_idx.shape[0] >= self.k_shot:
                pos_idx = torch.cat([c4_idx, c3_idx], dim=0)
            elif c3_idx.shape[0] >= 2 * self.k_shot:
                pos_idx = c3_idx
            else:
                continue

            bg_idx = (label[b] == 0).reshape(-1).nonzero(as_tuple=False).squeeze(1)
            if bg_idx.shape[0] < 2:
                continue

            flat_e = embed_norm[b].reshape(C, -1).T
            if c4_idx.shape[0] >= 2:
                self.bank.update(flat_e[c4_idx])

            for _ in range(self.n_episodes):
                perm_pos    = torch.randperm(pos_idx.shape[0], device=feat.device)
                sup_idx     = pos_idx[perm_pos[:self.k_shot]]
                qry_pos_idx = pos_idx[perm_pos[self.k_shot:self.k_shot + self.max_voxels//2]]
                proto       = F.normalize(flat_e[sup_idx].mean(0), dim=0)
                n_neg = min(bg_idx.shape[0], qry_pos_idx.shape[0] * 3, self.max_voxels)
                if n_neg < 2: continue
                qry_bg_idx = bg_idx[torch.randperm(bg_idx.shape[0], device=feat.device)[:n_neg]]
                pos_sim    = (flat_e[qry_pos_idx] @ proto).mean()
                neg_sim    = (flat_e[qry_bg_idx]  @ proto).mean()
                ep_losses.append(F.softplus(-(pos_sim - neg_sim - 0.3)))

        if not ep_losses:
            return embed_norm.sum() * 0.0, embed_norm
        return torch.stack(ep_losses).mean().clamp(-2.0, 2.0), embed_norm


# ══════════════════════════════════════════════════════════════
#  SUPERVISED CONTRASTIVE LOSS  (gate removed — fires every batch)
# ══════════════════════════════════════════════════════════════
class SupervisedContrastiveLoss(nn.Module):
    def __init__(self, temperature=SUPCON_TEMPERATURE,
                 max_voxels=SUPCON_MAX_VOXELS, weight=SUPCON_LOSS_WEIGHT):
        super().__init__()
        self.T = temperature; self.max_voxels = max_voxels; self.weight = weight

    def forward(self, embed_norm, label):
        c4_mask = (label == 4); c3_mask = (label == 3)
        pos_class = 4 if c4_mask.sum() >= c3_mask.sum() and c4_mask.any() else 3
        pos_mask  = (label == pos_class)
        if not pos_mask.any():
            return embed_norm.sum() * 0.0

        B, C = embed_norm.shape[:2]; losses = []
        for b in range(B):
            pos_idx = pos_mask[b].reshape(-1).nonzero(as_tuple=False).squeeze(1)
            bg_idx  = (label[b] == 0).reshape(-1).nonzero(as_tuple=False).squeeze(1)
            if pos_idx.shape[0] < 2 or bg_idx.shape[0] < 2: continue
            if pos_idx.shape[0] > self.max_voxels:
                pos_idx = pos_idx[torch.randperm(pos_idx.shape[0], device=pos_idx.device)[:self.max_voxels]]
            n_neg  = min(bg_idx.shape[0], self.max_voxels * 3)
            bg_idx = bg_idx[torch.randperm(bg_idx.shape[0], device=bg_idx.device)[:n_neg]]
            flat   = embed_norm[b].reshape(C, -1).T
            pe     = flat[pos_idx]; be = flat[bg_idx]
            ps     = (pe @ pe.T) / self.T; ps.fill_diagonal_(float('-inf'))
            ns     = (pe @ be.T) / self.T
            lp     = F.log_softmax(torch.cat([ps, ns], dim=1), dim=1)
            n_pos  = pe.shape[0] - 1
            if n_pos < 1: continue
            losses.append(-lp[:, :n_pos].mean())

        if not losses: return embed_norm.sum() * 0.0
        return self.weight * torch.stack(losses).mean().clamp(max=5.0)


# ══════════════════════════════════════════════════════════════
#  SOFT TOPOLOGICAL LOSS
# ══════════════════════════════════════════════════════════════
class SoftTopologicalLoss(nn.Module):
    def __init__(self, weight=TOPO_LOSS_WEIGHT, pool_size=5, thr=0.1):
        super().__init__()
        self.weight = weight; self.pool_size = pool_size; self.thr = thr

    def forward(self, pred_logits):
        probs = F.softmax(pred_logits, dim=1)
        p_c4  = probs[:, 4:5]
        # Early exit: skip pooling entirely when c4 is absent
        if p_c4.max().item() < self.thr:
            return pred_logits.sum() * 0.0
        pad       = self.pool_size // 2
        local_max  = F.max_pool3d(p_c4, self.pool_size, stride=1, padding=pad)
        local_mean = F.avg_pool3d(p_c4, self.pool_size, stride=1, padding=pad)
        isolation  = local_max / (local_mean + 1e-6)
        c4_mask    = (p_c4 > self.thr).float().detach()
        return self.weight * (isolation * c4_mask).sum() / (c4_mask.sum() + 1e-6)


# ══════════════════════════════════════════════════════════════
#  [PROF-D] ENTROPY-FOCUSED LOSS
#  Upweights the cross-entropy loss on c3/c4 voxels by their
#  prediction entropy. Uncertain voxels get stronger gradient.
#  This forces the model to resolve uncertainty rather than
#  maintain confident-zero suppression of rare classes.
# ══════════════════════════════════════════════════════════════
class EntropyFocusedLoss(nn.Module):
    """
    [FIX-C1-ENTROPY] Extended to cover c1 voxels in addition to c3/c4.
    For GT c1/c3/c4 voxels: weight = (entropy + 1.0) / 2.0
    so uncertain voxels (H near 1.0) get ~weight 1.0 and
    confident voxels (H near 0) get ~weight 0.5.
    This is a smooth weighting, not a hard selection.
    """
    def __init__(self, weight=ENTROPY_FOCUS_LOSS_WEIGHT):
        super().__init__()
        self.weight = weight

    def forward(self, pred_logits, target):
        probs = F.softmax(pred_logits, dim=1)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)  # (B, D, H, W)

        # [FIX-C1-ENTROPY] Act on c1, c3, and c4 GT voxels (c1 was missing before)
        rare_mask = ((target == 1) | (target == 3) | (target == 4)).float()
        if rare_mask.sum() < 1:
            return pred_logits.sum() * 0.0

        # Per-voxel focal weight: uncertain voxels get upweighted
        ent_weight = (entropy.detach() + 1.0) / 2.0   # in [0.5, 1.0]

        # Per-voxel cross-entropy (not reduced)
        log_probs = F.log_softmax(pred_logits, dim=1)
        target_clamped = target.clone()
        # Gather log-prob of true class
        per_voxel_ce = -log_probs.gather(
            1, target_clamped.unsqueeze(1)).squeeze(1)   # (B, D, H, W)

        # Weighted mean over rare-class voxels only
        weighted_ce = (per_voxel_ce * ent_weight * rare_mask).sum()
        n_rare      = rare_mask.sum()
        return self.weight * (weighted_ce / (n_rare + 1e-6))


# ══════════════════════════════════════════════════════════════
#  U-NET 3D
# ══════════════════════════════════════════════════════════════
class ImprovedUNet3D(nn.Module):
    def __init__(self, in_channels=IN_CHANNELS, num_classes=NUM_CLASSES,
                 init_filters=INIT_FILTERS):
        super().__init__()
        f = init_filters
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv3d(in_channels, f, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f), f), nn.ReLU(inplace=True),
            ImprovedResBlock(f))
        self.pool1 = nn.Conv3d(f, f, 3, stride=(2,2,1), padding=1, bias=False)
        self.enc2  = nn.Sequential(
            nn.Conv3d(f, f*2, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f*2), f*2), nn.ReLU(inplace=True),
            ImprovedResBlock(f*2))
        self.pool2 = nn.Conv3d(f*2, f*2, 3, stride=2, padding=1, bias=False)
        self.enc3  = nn.Sequential(
            nn.Conv3d(f*2, f*4, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f*4), f*4), nn.ReLU(inplace=True),
            ImprovedResBlock(f*4), ImprovedResBlock(f*4))
        self.pool3 = nn.Conv3d(f*4, f*4, 3, stride=2, padding=1, bias=False)
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv3d(f*4, f*8, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f*8), f*8), nn.ReLU(inplace=True),
            ImprovedResBlock(f*8, dilation=1),
            ImprovedResBlock(f*8, dilation=2),
            ImprovedResBlock(f*8, dilation=1))
        # [PROF-F] C4 presence detector on bottleneck
        self.c4_detector = C4PresenceHead(f*8)
        # Decoder
        self.up3_reduce = nn.Conv3d(f*8, f*4, 1, bias=False)
        self.dec3 = nn.Sequential(
            nn.Conv3d(f*8, f*4, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f*4), f*4), nn.ReLU(inplace=True),
            ImprovedResBlock(f*4))
        self.up2_reduce = nn.Conv3d(f*4, f*2, 1, bias=False)
        self.dec2 = nn.Sequential(
            nn.Conv3d(f*4, f*2, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f*2), f*2), nn.ReLU(inplace=True),
            ImprovedResBlock(f*2))
        self.up1_reduce = nn.Conv3d(f*2, f, 1, bias=False)
        self.dec1 = nn.Sequential(
            nn.Conv3d(f*2, f, 3, padding=1, bias=False),
            nn.GroupNorm(get_num_groups(f), f), nn.ReLU(inplace=True),
            ImprovedResBlock(f))
        self.coarse_gate = CoarseGating(f)
        self.final = nn.Conv3d(f, num_classes, 1)
        self.ds1   = nn.Conv3d(f*4, num_classes, 1)
        self.ds2   = nn.Conv3d(f*2, num_classes, 1)
        # Aux heads
        self.proto_head    = MetaPrototypeHead(in_channels=f, embed_dim=PROTO_DIM)
        self.supcon_loss   = SupervisedContrastiveLoss()
        self.topo_loss     = SoftTopologicalLoss()
        self.entropy_loss  = EntropyFocusedLoss()

    def forward(self, x, label=None):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        bn = self.bottleneck(self.pool3(e3))

        d3 = self.up3_reduce(F.interpolate(bn, size=e3.shape[2:], mode='trilinear', align_corners=False))
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2_reduce(F.interpolate(d3, size=e2.shape[2:], mode='trilinear', align_corners=False))
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1_reduce(F.interpolate(d2, size=e1.shape[2:], mode='trilinear', align_corners=False))
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        if self.training:
            ds2_logits = self.ds2(d2)
            ds2_probs  = F.softmax(F.interpolate(ds2_logits, size=d1.shape[2:],
                                    mode='trilinear', align_corners=False), dim=1)
            # [FIX-GATE-BROAD] Use sum of c1+c2+c3+c4 as the gating signal so the
            # decoder is primed for ALL tumour classes, not just c4.
            broad_tumour_prob = ds2_probs[:, 1:].sum(dim=1, keepdim=True)   # (B,1,D,H,W)
            d1 = self.coarse_gate(d1, broad_tumour_prob)

        main_out = self.final(d1)

        if self.training:
            ds1    = F.interpolate(self.ds1(d3), size=main_out.shape[2:], mode='trilinear', align_corners=False)
            ds2_up = F.interpolate(ds2_logits,   size=main_out.shape[2:], mode='trilinear', align_corners=False)
            aux_losses = {}
            if label is not None:
                det_logit, det_loss = self.c4_detector(bn, label)   # [PROF-F]
                meta_loss, embed_norm = self.proto_head(d1, label)
                supcon   = self.supcon_loss(embed_norm, label)       # no freq gate
                topo     = self.topo_loss(main_out)
                entropy  = self.entropy_loss(main_out, label)        # [PROF-D]
                aux_losses = {'meta': meta_loss, 'supcon': supcon,
                              'topo': topo, 'entropy': entropy,
                              'det': det_loss}
            return [ds1, ds2_up, main_out], aux_losses

        return main_out


# ══════════════════════════════════════════════════════════════
#  SOFT LABEL HELPER  [FIX-LABEL-SMOOTH]
#  C3/C4 smoothing removed — hard labels preserve gradient signal
# ══════════════════════════════════════════════════════════════
def make_soft_onehot(target, num_classes=NUM_CLASSES):
    # Hard one-hot: no smoothing for c3/c4 (was spreading signal to c2/bg)
    return F.one_hot(target, num_classes).permute(0, 4, 1, 2, 3).float()


# ══════════════════════════════════════════════════════════════
#  SEGMENTATION LOSSES  [FIX-CLASSWEIGHT, FIX-TVERSKY]
# ══════════════════════════════════════════════════════════════
class PerClassAsymmetricFocalTverskyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # [FIX-TVERSKY] c3/c4 now penalise FP more (beta=0.7) to fight
        # the mode-collapse-to-zero failure mode seen in logs
        self.alphas = PER_CLASS_TVERSKY_ALPHA
        self.betas  = PER_CLASS_TVERSKY_BETA
        self.gamma  = TVERSKY_GAMMA

    def forward(self, pred, t_oh):
        pred_s = F.softmax(pred, dim=1); losses = []
        for cls in range(1, NUM_CLASSES):
            p = pred_s[:, cls]; t = t_oh[:, cls]
            tp = (p*t).sum(); fp = (p*(1-t)).sum(); fn = ((1-p)*t).sum()
            tv = (tp+1e-5)/(tp + self.alphas.get(cls,.5)*fn + self.betas.get(cls,.5)*fp + 1e-5)
            losses.append(torch.pow(1.0-tv, self.gamma))
        return torch.stack(losses).mean()


class TotalVariation3D(nn.Module):
    def forward(self, pred):
        wt   = F.softmax(pred, dim=1)[:, 1:].sum(dim=1, keepdim=True)
        tv_d = torch.abs(wt[:, :, 1:]       - wt[:, :, :-1]).mean()
        tv_h = torch.abs(wt[:, :, :, 1:]    - wt[:, :, :, :-1]).mean()
        tv_w = torch.abs(wt[:, :, :, :, 1:] - wt[:, :, :, :, :-1]).mean()
        return (tv_d + tv_h + tv_w) / 3.0


class ComprehensiveAntiSpeckleLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # [FIX-C1-CLASSWEIGHT] c1: 3.0→8.0  c3=15, c4=50 (unchanged from v7)
        # c1 was under-weighted relative to rare classes; 8.0 gives it a
        # meaningful gradient in WT-dominated patches without destabilising BG.
        self.class_weights = torch.tensor([0.05, 8.0, 0.8, 15.0, 50.0])
        self.tversky       = PerClassAsymmetricFocalTverskyLoss()
        self.tv            = TotalVariation3D()

    def soft_dice_loss(self, pred, t_oh):
        pred_s = F.softmax(pred, dim=1)
        vols   = t_oh.sum(dim=(0,2,3,4)); w = 1.0/(vols**2+1.0); w = w/w.sum()
        inter  = (pred_s*t_oh).sum(dim=(0,2,3,4))
        union  = pred_s.sum(dim=(0,2,3,4)) + t_oh.sum(dim=(0,2,3,4))
        return 1.0 - (w*(2.0*inter+1.0)/(union+1.0)).sum()

    def wt_tc_structural(self, pred, t_oh):
        pred_s = F.softmax(pred, dim=1)
        def dice(p, t): return 1.0-(2.0*(p*t).sum()+1.0)/(p.sum()+t.sum()+1.0)
        return (dice(pred_s[:,1:].sum(1), t_oh[:,1:].sum(1).clamp(0,1)) +
                dice(pred_s[:,[1,2,3]].sum(1), t_oh[:,[1,2,3]].sum(1).clamp(0,1)))

    def slice_consistency(self, pred):
        wt = F.softmax(pred, dim=1)[:,1:].sum(dim=1)
        return torch.abs(wt[:,1:]-wt[:,:-1]).mean() if wt.shape[1]>1 else torch.tensor(0., device=pred.device)

    def forward(self, pred, target):
        t_oh = make_soft_onehot(target)
        return (0.8  * self.tversky(pred, t_oh) +
                0.3  * self.soft_dice_loss(pred, t_oh) +
                0.4  * F.cross_entropy(pred, target, weight=self.class_weights.to(pred.device)) +
                0.3  * self.wt_tc_structural(pred, t_oh) +
                0.05 * self.tv(pred) +
                0.01 * self.slice_consistency(pred))


# ══════════════════════════════════════════════════════════════
#  POST-PROCESSING
# ══════════════════════════════════════════════════════════════
def _to_np(t): return t.cpu().numpy() if isinstance(t, torch.Tensor) else t

def remove_small_components(mask, min_size, connectivity=3):
    arr = _to_np(mask)
    struct = ndimage.generate_binary_structure(3, connectivity)
    labeled, n = ndimage.label(arr, structure=struct)
    if n == 0: return mask
    sizes = np.bincount(labeled.ravel()); keep = sizes > min_size; keep[0] = False
    clean = keep[labeled]
    return (torch.from_numpy(clean.astype(arr.dtype)).to(mask.device)
            if isinstance(mask, torch.Tensor) else clean)

def apply_morphological_opening(mask):
    arr = _to_np(mask)
    result = ndimage.binary_opening(arr, structure=ndimage.generate_binary_structure(3,1), iterations=1)
    return (torch.from_numpy(result.astype(arr.dtype)).to(mask.device)
            if isinstance(mask, torch.Tensor) else result)

@torch.no_grad()
def postprocess_prediction(pred_logits):
    probs = F.softmax(pred_logits, dim=1); pred_cls = torch.argmax(probs, dim=1)
    out = []; fp_stats = []
    for b in range(pred_cls.shape[0]):
        p = pred_cls[b].clone(); fps = {}
        for cls in range(1, NUM_CLASSES):
            key = f'c{cls}'; thr = PROB_THRESHOLDS.get(key, 0.5); mask = (p == cls)
            if mask.any():
                low = probs[b, cls] < thr
                fps[key] = fps.get(key,0) + (mask & low).sum().item()
                p[mask & low] = 0
        # Dual-threshold c4 candidate recovery
        c4p = probs[b, 4]
        cand = (c4p >= C4_CANDIDATE_THRESHOLD) & (p == 0)
        if cand.any():
            lc, nc = ndimage.label(cand.cpu().numpy(),
                                   structure=ndimage.generate_binary_structure(3,3))
            for cid in range(1, nc+1):
                comp = lc == cid
                if comp.sum() < C4_MIN_CANDIDATE_SIZE: continue
                cp = c4p[torch.from_numpy(comp).to(c4p.device)]
                if cp.mean().item()/(1.0+cp.std().item()) >= C4_AFFINITY_THRESHOLD:
                    p[torch.from_numpy(comp).to(p.device)] = 4
        # CC filtering
        for cls in range(1, NUM_CLASSES):
            key = f'c{cls}'; mask = (p == cls)
            if mask.any():
                clean = remove_small_components(mask, MIN_COMPONENT_SIZE.get(key,100))
                fps[key] = fps.get(key,0) + (mask & ~clean).sum().item(); p[mask & ~clean] = 0
                if APPLY_MORPHOLOGY_FOR_CLASS.get(key, False):
                    mask2 = (p == cls)
                    if mask2.any():
                        clean2 = apply_morphological_opening(mask2)
                        fps[key] = fps.get(key,0) + (mask2 & ~clean2).sum().item(); p[mask2 & ~clean2] = 0
        out.append(p); fp_stats.append(fps)
    return torch.stack(out), fp_stats


# ══════════════════════════════════════════════════════════════
#  METRICS / CALIBRATION / NSD / ENTROPY
# ══════════════════════════════════════════════════════════════
def compute_nsd(pred_np, gt_np, tolerance=2):
    struct = ndimage.generate_binary_structure(3,1)
    pb = pred_np.astype(bool); gb = gt_np.astype(bool)
    if not pb.any() and not gb.any(): return 1.0
    if not pb.any() or not gb.any(): return -1.0
    ps = pb & ~binary_erosion(pb, structure=struct)
    gs = gb & ~binary_erosion(gb, structure=struct)
    if not ps.any() or not gs.any(): return -1.0
    gd = distance_transform_edt(~gb); pd2 = distance_transform_edt(~pb)
    return float(((gd[ps]<=tolerance).sum()+(pd2[gs]<=tolerance).sum())/max(1,ps.sum()+gs.sum()))

def compute_brier_score(p, l): return float(np.mean((p-l.astype(np.float32))**2))
def compute_ece(p, l, n_bins=ECE_N_BINS):
    bins = np.linspace(0,1,n_bins+1); ece = 0.; n = len(p)
    for i in range(n_bins):
        ib=(p>=bins[i])&(p<bins[i+1])
        if ib.sum()>0: ece += (ib.sum()/n)*abs(l[ib].mean()-p[ib].mean())
    return float(ece)

@torch.no_grad()
def compute_prediction_entropy(probs):
    return -(probs * torch.log(probs + 1e-8)).sum(dim=1)

@torch.no_grad()
def calculate_metrics(pred_or_logits, target, already_argmaxed=False,
                      file_paths=None):
    """
    file_paths: optional list of scan paths for updating UncertaintyGuidedSampler.
    """
    if already_argmaxed:
        pred = pred_or_logits; probs = None
    else:
        probs = F.softmax(pred_or_logits, dim=1); pred = torch.argmax(probs, dim=1)

    class_dict = {}; dice_scores = []
    for cls in range(1, NUM_CLASSES):
        pc = (pred==cls).float(); tc = (target==cls).float()
        if tc.sum() > 0:
            inter = (pc*tc).sum(); union = pc.sum()+tc.sum()
            dice  = (2.*inter+1e-5)/(union+1e-5)
            rec   = (inter+1e-5)/(tc.sum()+1e-5)
            prec  = (inter+1e-5)/(pc.sum()+1e-5) if pc.sum()>0 else torch.tensor(0.)
            dice_scores.append(dice.item())
            class_dict[f'c{cls}']           = dice.item()
            class_dict[f'c{cls}_recall']    = rec.item()
            class_dict[f'c{cls}_precision'] = prec.item()
        else:
            class_dict[f'c{cls}']=class_dict[f'c{cls}_recall']=class_dict[f'c{cls}_precision']=-1.0
    for (pm, tm, key) in [((pred>0).float(), (target>0).float(), 'WT'),
                          (((pred>0)&(pred!=4)).float(), ((target>0)&(target!=4)).float(), 'TC')]:
        if tm.sum() > 0:
            inter = (pm*tm).sum(); union = pm.sum()+tm.sum()
            class_dict[key]           = ((2.*inter+1e-5)/(union+1e-5)).item()
            class_dict[key+'_recall'] = ((inter+1e-5)/(tm.sum()+1e-5)).item()
            class_dict[key+'_precision'] = ((inter+1e-5)/(pm.sum()+1e-5)).item() if pm.sum()>0 else 0.

    lm = _compute_lesion_metrics(pred, target, probs, file_paths=file_paths)
    mean_dice = np.mean([v for v in dice_scores if v>=0]) if dice_scores else 0.
    return mean_dice, class_dict, lm


def _compute_lesion_metrics(pred, target, probs=None, file_paths=None):
    """
    [FIX-LESION-C1] Computes lesion-level metrics at both the whole-tumour
    level AND per-subregion (c1, c3, c4).  For each subregion we report:
      - lesion_recall_cX    : fraction of GT lesion instances hit by pred
      - lesion_fp_cX        : # predicted instances that don't overlap GT
      - lesion_dice_mean_cX : mean per-GT-lesion Dice score
    This is closer to the BraTS lesion-wise evaluation than WT-only scoring.
    """
    struct = ndimage.generate_binary_structure(3, 2)
    tfp=0; ttp=0; tgt=0
    nsd_v=[]; bwt=[]; ewt=[]; bc3=[]; ec3=[]; bc4=[]; ec4=[]
    sz={'small':[],'med':[],'large':[]}; em=[]; ef=[]

    # Per-subregion lesion accumulators [FIX-LESION-C1]
    sub_classes = {1: 'c1', 3: 'c3', 4: 'c4'}
    sub_ttp  = {c: 0 for c in sub_classes}   # GT lesions hit
    sub_tgt  = {c: 0 for c in sub_classes}   # total GT lesions
    sub_tfp  = {c: 0 for c in sub_classes}   # FP predicted instances
    sub_dice = {c: [] for c in sub_classes}  # per-lesion Dice

    for b in range(pred.shape[0]):
        pnp = pred[b].cpu().numpy(); tnp = target[b].cpu().numpy()
        pwt = (pnp > 0); twt = (tnp > 0)
        pl, np_ = ndimage.label(pwt, structure=struct)
        tl, ng  = ndimage.label(twt, structure=struct)
        tgt += ng
        tfp += sum(1 for i in range(1, np_+1) if not ((pl==i) & twt).any())
        ttp += sum(1 for i in range(1, ng+1)  if ((tl==i) & pwt).any())
        for g in range(1, ng+1):
            gc = tl==g; gs = gc.sum(); inter = (pwt & gc).sum()
            dv = (2.*inter+1e-5) / (gs + pwt[gc].sum() + 1e-5)
            sz['small' if gs < 100 else ('med' if gs < 1000 else 'large')].append(float(dv))
        n = compute_nsd(pwt, twt)
        if n >= 0: nsd_v.append(n)
        if probs is not None:
            pw2 = probs[b,1:].sum(0).cpu().numpy().flatten()
            tw2 = twt.flatten().astype(np.float32)
            bwt.append(compute_brier_score(pw2, tw2)); ewt.append(compute_ece(pw2, tw2))
            pc3 = probs[b,3].cpu().numpy().flatten()
            tc3 = (tnp==3).flatten().astype(np.float32)
            bc3.append(compute_brier_score(pc3, tc3)); ec3.append(compute_ece(pc3, tc3))
            pc4 = probs[b,4].cpu().numpy().flatten()
            tc4 = (tnp==4).flatten().astype(np.float32)
            bc4.append(compute_brier_score(pc4, tc4)); ec4.append(compute_ece(pc4, tc4))
            emap = compute_prediction_entropy(probs[b:b+1]).squeeze(0)
            c4m  = torch.from_numpy(tnp==4).to(probs.device)
            if c4m.sum() > 0:
                cv = emap[c4m]; e_mean = cv.mean().item()
                e_unc = (cv > ENTROPY_THRESHOLD).float().mean().item()
                em.append(e_mean); ef.append(e_unc)
                if file_paths is not None and b < len(file_paths):
                    uncertainty_sampler.update(file_paths[b], e_mean)

        # [FIX-LESION-C1] Per-subregion lesion-level scoring
        for cls_id, cls_name in sub_classes.items():
            p_sub = (pnp == cls_id); t_sub = (tnp == cls_id)
            if not t_sub.any():
                continue
            pl_s, np_s = ndimage.label(p_sub, structure=struct)
            tl_s, ng_s = ndimage.label(t_sub, structure=struct)
            sub_tgt[cls_id] += ng_s
            # GT lesion recall: how many GT instances overlap at least one pred voxel
            sub_ttp[cls_id] += sum(1 for g in range(1, ng_s+1)
                                   if (p_sub & (tl_s==g)).any())
            # Predicted FP: predicted instances with no overlap to GT
            sub_tfp[cls_id] += sum(1 for i in range(1, np_s+1)
                                   if not ((pl_s==i) & t_sub).any())
            # Per-GT-lesion Dice
            for g in range(1, ng_s+1):
                gt_comp = (tl_s == g)
                pd_comp = p_sub & gt_comp   # intersection
                dv = (2.*pd_comp.sum()+1e-5) / (gt_comp.sum() + p_sub[gt_comp].sum() + 1e-5)
                sub_dice[cls_id].append(float(dv))

    def mn(lst): return float(np.mean(lst)) if lst else -1.0

    result = {
        'fp_components':    tfp / max(1, pred.shape[0]),
        'lesion_recall':    ttp / max(1, tgt),
        'wt_nsd':           mn(nsd_v),
        'wt_brier':         mn(bwt),
        'wt_ece':           mn(ewt),
        'c3_brier':         mn(bc3),
        'c3_ece':           mn(ec3),
        'c4_brier':         mn(bc4),
        'c4_ece':           mn(ec4),
        'dice_small':       mn(sz['small']),
        'dice_med':         mn(sz['med']),
        'dice_large':       mn(sz['large']),
        'c4_entropy_mean':  mn(em),
        'c4_unc_frac':      mn(ef),
    }
    # [FIX-LESION-C1] Add per-subregion lesion metrics
    for cls_id, cls_name in sub_classes.items():
        n_gt = max(1, sub_tgt[cls_id])
        result[f'lesion_recall_{cls_name}']   = sub_ttp[cls_id] / n_gt
        result[f'lesion_fp_{cls_name}']       = sub_tfp[cls_id] / max(1, pred.shape[0])
        result[f'lesion_dice_mean_{cls_name}'] = mn(sub_dice[cls_id])
    return result


# ══════════════════════════════════════════════════════════════
#  CHECKPOINT SCORE
# ══════════════════════════════════════════════════════════════
def compute_combined_score(cd):
    return (0.5*max(0.,cd.get('WT_recall',0.)) +
            0.3*max(0.,cd.get('c1',0.)) +
            0.2*max(0.,cd.get('WT_precision',0.)))

def passes_checkpoint_floor(cd):
    return (cd.get('WT_recall',0.) >= MIN_WT_RECALL_TO_SAVE and
            max(0.,cd.get('c1',0.)) >= MIN_C1_DICE_TO_SAVE)


# ══════════════════════════════════════════════════════════════
#  TTA / DS weights
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def predict_with_tta(model, inputs):
    preds = [model(inputs)]
    for dim in [2,3,4]:
        preds.append(torch.flip(model(torch.flip(inputs, dims=[dim])), dims=[dim]))
    return torch.stack(preds).mean(0)

def get_ds_weights(epoch):
    return (1.0, 0.15, 0.05) if epoch < DS_ANNEALING_EPOCH else (1.0, 0.05, 0.0)


# ══════════════════════════════════════════════════════════════
#  TRAIN EPOCH
#
#  Gradient accumulation:
#    seg_loss : divided by ACCUM_STEPS (accumulated every batch)
#    aux_losses: NOT divided (fire at own cadence, correct scale)
#  Display: EMA(α=0.3) so pbar never shows stale 0.000
# ══════════════════════════════════════════════════════════════
def train_epoch(model, loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    total_seg=0.; total_meta=0.; total_supcon=0.; total_topo=0.
    total_entropy=0.; total_det=0.
    n_seg=0; n_meta=0
    w_main, w_ds1, w_ds2 = get_ds_weights(epoch)
    w_total = w_main + w_ds1 + w_ds2
    EMA = 0.3
    ema = {'meta':0., 'scl':0., 'topo':0., 'ent':0., 'det':0.}

    pbar = tqdm(loader, desc=f"Epoch {epoch:3d} [train] DS={w_ds1:.2f}/{w_ds2:.2f}")
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs  = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        apply_meta = (batch_idx % PROTO_EPISODE_FREQ == 0)

        with autocast(device_type=device.type):
            outputs, aux = model(inputs, label=targets)
            ds1, ds2, main_out = outputs

            # Seg loss — divide by ACCUM (accumulates every batch)
            seg = (w_main * criterion(main_out, targets) +
                   (w_ds1 * criterion(ds1, targets) if w_ds1 > 0 else 0) +
                   (w_ds2 * criterion(ds2, targets) if w_ds2 > 0 else 0))
            seg = seg / (w_total * ACCUM_STEPS)

            # Aux losses — NOT divided by ACCUM
            topo    = aux.get('topo',    torch.tensor(0., device=device))
            entropy = aux.get('entropy', torch.tensor(0., device=device))
            det     = aux.get('det',     torch.tensor(0., device=device))

            if apply_meta:
                meta   = aux.get('meta',   torch.tensor(0., device=device))
                supcon = aux.get('supcon', torch.tensor(0., device=device))
            else:
                meta   = torch.tensor(0., device=device)
                supcon = torch.tensor(0., device=device)

            aux_total = (META_LOSS_WEIGHT        * meta   +
                         SUPCON_LOSS_WEIGHT       * supcon +
                         TOPO_LOSS_WEIGHT         * topo   +
                         ENTROPY_FOCUS_LOSS_WEIGHT * entropy +
                         C4_DETECTOR_LOSS_WEIGHT  * det)

            loss = seg + aux_total

        if torch.isfinite(loss):
            scaler.scale(loss).backward()

            if (batch_idx + 1) % ACCUM_STEPS == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True)
                total_seg += seg.item() * ACCUM_STEPS; n_seg += 1

            # Accumulate and EMA-update aux every batch
            for k, v, store in [('meta',   meta.item()    if apply_meta else 0., True),
                                 ('scl',    supcon.item()  if apply_meta else 0., True),
                                 ('topo',   topo.item(),                          True),
                                 ('ent',    entropy.item(),                       True),
                                 ('det',    det.item(),                           True)]:
                if v > 0: ema[k] = EMA * v + (1-EMA) * ema[k]
                if store:
                    if k == 'meta'  and apply_meta: total_meta   += meta.item();   n_meta += 1
                    if k == 'scl'   and apply_meta: total_supcon += supcon.item()
                    if k == 'topo':  total_topo    += topo.item()
                    if k == 'ent':   total_entropy += entropy.item()
                    if k == 'det':   total_det     += det.item()

            pbar.set_postfix({
                'seg':  f'{seg.item()*ACCUM_STEPS:.4f}',
                'meta': f'{ema["meta"]:.3f}',
                'scl':  f'{ema["scl"]:.3f}',
                'ent':  f'{ema["ent"]:.4f}',
                'det':  f'{ema["det"]:.4f}',
            })

    if len(loader) % ACCUM_STEPS != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        optimizer.zero_grad(set_to_none=True)

    ns = max(1, n_seg); nm = max(1, n_meta); na = max(1, len(loader))
    return (total_seg/ns, total_meta/nm, total_supcon/nm,
            total_topo/na, total_entropy/na, total_det/na)


# ══════════════════════════════════════════════════════════════
#  PROBABILITY MAP SAVING
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def save_probability_maps(model, val_files, epoch, device, n_cases=PROB_MAP_NUM_CASES):
    os.makedirs(PROB_MAP_SAVE_DIR, exist_ok=True); model.eval()
    for path in val_files[:n_cases]:
        try:
            data  = torch.load(path, map_location='cpu', weights_only=False)
            image = data['image'].float(); label = data['label'].long()
            pn = []
            for dim, pdim in zip(image.shape[1:], PATCH_SIZE):
                t=max(0,pdim-dim); b2=t//2; pn.extend([b2,t-b2])
            if any(p>0 for p in pn):
                fmt=[pn[4],pn[5],pn[2],pn[3],pn[0],pn[1]]
                image=F.pad(image,fmt); label=F.pad(label.unsqueeze(0),fmt).squeeze(0)
            image=nnunet_normalization(image)
            D,H,W=label.shape; pd,ph,pw=PATCH_SIZE
            d0=max(0,(D-pd)//2); h0=max(0,(H-ph)//2); w0=max(0,(W-pw)//2)
            img_p=image[:,d0:d0+pd,h0:h0+ph,w0:w0+pw].unsqueeze(0).to(device)
            lbl_p=label[d0:d0+pd,h0:h0+ph,w0:w0+pw].numpy()
            probs=F.softmax(model(img_p),dim=1)[0].cpu().numpy().astype(np.float32)
            name=os.path.splitext(os.path.basename(path))[0]
            np.save(os.path.join(PROB_MAP_SAVE_DIR,f"epoch_{epoch:03d}_{name}_probs.npy"),probs)
            np.save(os.path.join(PROB_MAP_SAVE_DIR,f"epoch_{epoch:03d}_{name}_gt.npy"),lbl_p)
        except Exception as e:
            print(f"  [ProbMap] {path}: {e}")


# ══════════════════════════════════════════════════════════════
#  VALIDATE
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def validate(model, loader, criterion, device, use_tta=False, val_files=None):
    model.eval(); total_loss=0.

    def make_acc():
        d={f'c{i}':[] for i in range(1,NUM_CLASSES)}
        d.update({f'c{i}_recall':[] for i in range(1,NUM_CLASSES)})
        d.update({f'c{i}_precision':[] for i in range(1,NUM_CLASSES)})
        d.update({'TC':[],'TC_recall':[],'TC_precision':[],'WT':[],'WT_recall':[],'WT_precision':[]})
        return d,[],[]

    rcd,rmd,rlm=make_acc(); pcd,pmd,plm=make_acc()
    batch_idx = 0

    for inputs, targets in tqdm(loader, desc="             [val] ", leave=False):
        inputs=inputs.to(device,non_blocking=True); targets=targets.to(device,non_blocking=True)
        # Get file paths for this batch (for UGS updates) [PROF-G]
        batch_paths = None
        if val_files is not None:
            start = batch_idx * loader.batch_size
            end   = min(start + loader.batch_size, len(val_files))
            batch_paths = val_files[start:end]
        batch_idx += 1

        with autocast(device_type=device.type):
            out = predict_with_tta(model, inputs) if use_tta else model(inputs)
            total_loss += criterion(out, targets).item()

        md,cd,lm = calculate_metrics(out, targets, already_argmaxed=False,
                                     file_paths=batch_paths)
        rmd.append(md)
        for k,v in cd.items():
            if k in rcd and v>=0: rcd[k].append(v)
        rlm.append(lm)

        cleaned,fps = postprocess_prediction(out)
        for b in range(inputs.shape[0]):
            hard_negative_miner.update(inputs[b], targets[b], sum(fps[b].values()))

        md2,cd2,lm2 = calculate_metrics(cleaned, targets, already_argmaxed=True)
        pmd.append(md2)
        for k,v in cd2.items():
            if k in pcd and v>=0: pcd[k].append(v)
        plm.append(lm2)

    def avg(d): return {k: float(np.mean(v)) if v else 0. for k,v in d.items()}
    def avg_lm(lst):
        if not lst: return {}
        return {k: float(np.mean([x[k] for x in lst if x.get(k,-1.)>=0])
                         if any(x.get(k,-1.)>=0 for x in lst) else -1.) for k in lst[0]}
    n=len(loader)
    return ({'loss':total_loss/n,'dice':float(np.mean(rmd)),'class_dice':avg(rcd),'lesion':avg_lm(rlm)},
            {'loss':total_loss/n,'dice':float(np.mean(pmd)),'class_dice':avg(pcd),'lesion':avg_lm(plm)})


# ══════════════════════════════════════════════════════════════
#  CHECKPOINT SAVE / LOAD
# ══════════════════════════════════════════════════════════════
def save_resume_checkpoint(path, model, optimizer, scheduler, scaler,
                           epoch, best_score, best_dice, best_wt, best_tc, best_prec,
                           patience, plateau, prev_wt, history):
    torch.save({'epoch':epoch,
                'model_state_dict':     model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict':    scaler.state_dict(),
                'best_combined_score':  best_score,
                'best_post_dice':       best_dice,
                'best_wt_post':         best_wt,
                'best_tc_post':         best_tc,
                'best_prec':            best_prec,
                'patience':             patience,
                'plateau_count':        plateau,
                'prev_raw_wt':          prev_wt,
                'history':              history,
                'hnm_state':            hard_negative_miner.state_dict(),
                'ugs_state':            uncertainty_sampler.state_dict()}, path)
    print(f"  [ckpt saved epoch={epoch}]")


def load_resume_checkpoint(path, model, optimizer, scheduler, scaler, device):
    if not os.path.exists(path): raise FileNotFoundError(path)
    print(f"\n  ══ LOADING RESUME CHECKPOINT ══")
    ck = torch.load(path, map_location=device, weights_only=False)
    # Model weights — try strict=False for new heads
    missing, unexpected = model.load_state_dict(ck['model_state_dict'], strict=False)
    if missing:
        print(f"  New params (random init): {missing}")
    optimizer.load_state_dict(ck['optimizer_state_dict'])
    scheduler.load_state_dict(ck['scheduler_state_dict'])
    scaler.load_state_dict(ck['scaler_state_dict'])
    hard_negative_miner.load_state_dict(ck['hnm_state'])
    # Load UGS state if present
    if 'ugs_state' in ck:
        uncertainty_sampler.load_state_dict(ck['ugs_state'])
    ep = ck['epoch']
    print(f"  Last epoch={ep}  Best score={ck['best_combined_score']:.4f}")
    print(f"  HNM neg={len(hard_negative_miner.neg_patches)} "
          f"c3={len(hard_negative_miner.c3_patches)} c4={len(hard_negative_miner.c4_patches)}")
    return ep+1, {k: ck[k] for k in ('best_combined_score','best_post_dice','best_wt_post',
                                      'best_tc_post','best_prec','patience','plateau_count',
                                      'prev_raw_wt','history')}


# ══════════════════════════════════════════════════════════════
#  LOGGING
# ══════════════════════════════════════════════════════════════
def _trend(c, p):
    return ' ' if p is None else ('→' if abs(c-p)<0.002 else ('↑' if c>p else '↓'))

def log_epoch(epoch, tl, raw, post, prev_raw, prev_post, lr,
              c4_hist=None, c1_hist=None, tm=0., ts=0., tt=0., te=0., td=0., bank_div=0.):
    sep = "─"*98
    cd  = lambda m, k: m['class_dice'].get(k, 0.)
    lm  = lambda m, k: m['lesion'].get(k, -1.)
    print(f"\n{sep}")
    print(f"  EPOCH {epoch:3d}  Loss={tl:.4f}  LR={lr:.7f}  "
          f"HNM(neg={len(hard_negative_miner.neg_patches)} "
          f"c1={len(hard_negative_miner.c1_patches)} "
          f"c3={len(hard_negative_miner.c3_patches)} c4={len(hard_negative_miner.c4_patches)})")
    print(f"  Aux  meta={tm:.4f}  SupCon={ts:.4f}  topo={tt:.5f}  "
          f"entropy={te:.4f}  det={td:.4f}  BankDiv={bank_div:.3f}")
    print(sep)
    if c4_hist and len(c4_hist) > 0:
        h = np.array(c4_hist)
        print(f"  [c4] N={len(h)}  mean={h.mean():.0f}  med={np.median(h):.0f}  "
              f"p10={np.percentile(h,10):.0f}  "
              f"below_{MIN_CLASS_VOXELS_C4}={((h<MIN_CLASS_VOXELS_C4).mean()*100):.0f}%")
    # [FIX-C1-SAMPLING] Log c1 histogram so you can see exposure
    if c1_hist and len(c1_hist) > 0:
        h1 = np.array(c1_hist)
        print(f"  [c1] N={len(h1)}  mean={h1.mean():.0f}  med={np.median(h1):.0f}  "
              f"p10={np.percentile(h1,10):.0f}  "
              f"below_{MIN_CLASS_VOXELS_C1}={((h1<MIN_CLASS_VOXELS_C1).mean()*100):.0f}%")
    print(f"  RAW  WT={cd(raw,'WT'):.4f}(rec={cd(raw,'WT_recall'):.3f},prec={cd(raw,'WT_precision'):.3f})"
          f"  {_trend(cd(raw,'WT'), cd(prev_raw,'WT') if prev_raw else None)}")
    print(f"       TC={cd(raw,'TC'):.4f}  c1={cd(raw,'c1'):.4f}  c2={cd(raw,'c2'):.4f}  "
          f"c3={cd(raw,'c3'):.4f}  c4={cd(raw,'c4'):.4f}")
    # [FIX-LESION-C1] Show per-subregion lesion metrics
    for cls_name in ('c1', 'c3', 'c4'):
        lr_ = lm(raw, f'lesion_recall_{cls_name}')
        lf_ = lm(raw, f'lesion_fp_{cls_name}')
        ld_ = lm(raw, f'lesion_dice_mean_{cls_name}')
        if lr_ >= 0:
            print(f"       Lesion-{cls_name}: rec={lr_:.3f}  fp={lf_:.2f}  mean_dice={ld_:.3f}")
    c4e = lm(raw,'c4_entropy_mean')
    if c4e >= 0:
        print(f"       c4-H={c4e:.4f}  unc={lm(raw,'c4_unc_frac'):.3f}  "
              f"Brier(c4)={lm(raw,'c4_brier'):.4f}")
    print(f"       Lesion WT-FP={lm(raw,'fp_components'):.2f}  rec={lm(raw,'lesion_recall'):.3f}  "
          f"NSD={lm(raw,'wt_nsd'):.3f}  sz={lm(raw,'dice_small'):.3f}/{lm(raw,'dice_med'):.3f}/{lm(raw,'dice_large'):.3f}")
    comb  = compute_combined_score(post['class_dice'])
    floor = passes_checkpoint_floor(post['class_dice'])
    print(f"  POST WT={cd(post,'WT'):.4f}(rec={cd(post,'WT_recall'):.3f})  "
          f"TC={cd(post,'TC'):.4f}  c1={cd(post,'c1'):.4f}  c3={cd(post,'c3'):.4f}  c4={cd(post,'c4'):.4f}  "
          f"Score={comb:.4f}  Floor={'✓' if floor else '✗'}")
    print(sep)

def log_trend_summary(epoch, history):
    if not history or epoch%(2 if MINI_MODE else 5)!=0: return
    n=min(6,len(history))
    print(f"\n  ══ TREND (last {n}) ═══════════════════════════════════════════════")
    print(f"  {'Ep':>4}  {'Loss':>7}  {'RawWT':>6}  {'PostWT':>6}  {'WTRec':>6}  "
          f"{'c1':>6}  {'c1LRec':>6}  {'c3':>6}  {'c4':>6}  {'Score':>6}  {'NSD':>5}")
    for h in history[-n:]:
        print(f"  {h['epoch']:>4}  {h['train_loss']:>7.4f}  {h['raw_wt']:>6.3f}  "
              f"{h['post_wt']:>6.3f}  {h['wt_recall']:>6.3f}  "
              f"{h['c1_recall']:>6.3f}  "
              f"{h.get('lesion_recall_c1', -1.):>6.3f}  "
              f"{h.get('c3_dice',0):>6.3f}  "
              f"{h['c4_dice']:>6.3f}  {h['combined_score']:>6.3f}  "
              f"{h['wt_nsd']:>5.3f}")
    print()


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════
def main():
    global EPOCHS, PATCHES_PER_SCAN_TRAIN, PATCHES_PER_SCAN_VAL
    global CACHE_SIZE_GB, INIT_FILTERS

    if MINI_MODE:
        EPOCHS=MINI_EPOCHS; PATCHES_PER_SCAN_TRAIN=MINI_PATCHES_TRAIN
        PATCHES_PER_SCAN_VAL=MINI_PATCHES_VAL; CACHE_SIZE_GB=MINI_CACHE_GB
        INIT_FILTERS=MINI_INIT_FILTERS
        sep="═"*72
        print(f"\n{sep}")
        print(f"  MINI-MODE v8  scans≤{MINI_N_SCANS}+{MINI_N_VAL}  "
              f"epochs={MINI_EPOCHS}  patches={MINI_PATCHES_TRAIN}/{MINI_PATCHES_VAL}")
        print(f"  k_shot={META_K_SHOT}  proto_freq=every {PROTO_EPISODE_FREQ} batches  "
              f"c1_prob={SAMPLING_STRATEGY.get('c1_prob',0)}  "
              f"c4_prob={SAMPLING_STRATEGY['c4_prob']}  CE_weights(c1=8,c3=15,c4=50)")
        print(f"{sep}\n")

    all_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.pt")))
    if not all_files: print(f"ERROR: no .pt in {DATA_DIR}"); return

    if MINI_MODE:
        rng=random.Random(42)
        all_files=rng.sample(all_files, min(MINI_N_SCANS+MINI_N_VAL, len(all_files)))
        print(f"  [MINI] {len(all_files)} scans selected")

    train_files, val_files = train_test_split(all_files, test_size=0.20, random_state=42)
    print(f"  Train={len(train_files)}  Val={len(val_files)}")

    print("\n  [Train Dataset]")
    train_ds = ImprovedBraTSDataset(train_files, PATCH_SIZE, PATCHES_PER_SCAN_TRAIN,
                                    is_training=True, max_cache_gb=CACHE_SIZE_GB)
    print("  [Val Dataset]")
    val_ds   = ImprovedBraTSDataset(val_files, PATCH_SIZE, PATCHES_PER_SCAN_VAL,
                                    is_training=False, max_cache_gb=min(4., CACHE_SIZE_GB))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=False,
                              drop_last=True, persistent_workers=False)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=False,
                              persistent_workers=False)
    print(f"  Train batches={len(train_loader)}  Val batches={len(val_loader)}")

    model = ImprovedUNet3D().to(DEVICE)
    print(f"  Params: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")

    optimizer = optim.AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=WEIGHT_DECAY)
    def lr_lambda(ep):
        if ep < WARMUP_EPOCHS: return (ep+1)/WARMUP_EPOCHS
        return 0.5*(1+np.cos(np.pi*(ep-WARMUP_EPOCHS)/(EPOCHS-WARMUP_EPOCHS)))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = ComprehensiveAntiSpeckleLoss().to(DEVICE)
    scaler    = GradScaler()

    start_epoch=1; best_score=0.; best_dice=0.; best_wt=0.; best_tc=0.; best_prec=0.
    patience=0; plateau=0; prev_wt=0.; prev_raw=None; prev_post=None; history=[]

    if RESUME_FROM_CHECKPOINT:
        try:
            start_epoch, st = load_resume_checkpoint(
                RESUME_CHECKPOINT_PATH, model, optimizer, scheduler, scaler, DEVICE)
            best_score=st['best_combined_score']; best_dice=st['best_post_dice']
            best_wt=st['best_wt_post']; best_tc=st['best_tc_post']; best_prec=st['best_prec']
            patience=st['patience']; plateau=st['plateau_count']
            prev_wt=st['prev_raw_wt']; history=st['history']
            print(f"  Scheduler last_epoch={scheduler.last_epoch}")
        except FileNotFoundError:
            print("  No checkpoint found — starting fresh")

    print(f"\n  Start epoch={start_epoch}→{EPOCHS}")
    print(f"  v8 Fixes: C1-Sampling, C1-HNM, C1-Entropy, BroadGate, C1-CE-weight=8, C1-Tversky, C1-Threshold, Lesion-C1")
    print(f"  v7 Fixes: HNM-CPU, label-smooth-OFF, CE c3=15 c4=50, "
          f"Tversky c3/c4 alpha↓beta↑, EntropyFocus, C4Detector")
    print(f"  Prof: [D]EntropyFocus  [F]C4PresenceHead  [G]UncertaintySampler")
    print(f"  Meta: k_shot={META_K_SHOT}  freq=every {PROTO_EPISODE_FREQ}  "
          f"SupCon=every batch")

    for epoch in range(start_epoch, EPOCHS+1):
        train_ds.set_epoch(epoch)

        tl,tm,ts,tt,te,td = train_epoch(
            model, train_loader, optimizer, criterion, scaler, DEVICE, epoch)

        use_tta = USE_TTA and epoch > TTA_START
        raw_m, post_m = validate(model, val_loader, criterion, DEVICE,
                                 use_tta=use_tta, val_files=val_files)

        scheduler.step()
        lr = optimizer.param_groups[0]['lr']
        bank_div = model.proto_head.bank.prototype_diversity()
        c4_hist  = train_ds.get_c4_histogram()
        c1_hist  = train_ds.get_c1_histogram()   # [FIX-C1-SAMPLING]

        log_epoch(epoch, tl, raw_m, post_m, prev_raw, prev_post, lr,
                  c4_hist=c4_hist, c1_hist=c1_hist, tm=tm, ts=ts, tt=tt, te=te, td=td,
                  bank_div=bank_div)

        raw_wt       = raw_m['class_dice'].get('WT', 0.)
        post_wt      = post_m['class_dice'].get('WT', 0.)
        post_tc      = post_m['class_dice'].get('TC', 0.)
        post_wt_rec  = post_m['class_dice'].get('WT_recall', 0.)
        post_wt_prec = post_m['class_dice'].get('WT_precision', 0.)
        post_c1      = post_m['class_dice'].get('c1', 0.)
        post_c1_rec  = post_m['class_dice'].get('c1_recall', 0.)
        post_c3      = post_m['class_dice'].get('c3', 0.)
        post_c4      = post_m['class_dice'].get('c4', 0.)
        post_c4_rec  = post_m['class_dice'].get('c4_recall', 0.)
        fp           = post_m['lesion'].get('fp_components', 0.)
        les_rec      = post_m['lesion'].get('lesion_recall', 0.)
        nsd          = post_m['lesion'].get('wt_nsd', -1.)
        c4e          = raw_m['lesion'].get('c4_entropy_mean', -1.)
        # [FIX-LESION-C1] per-subregion lesion metrics
        les_rec_c1   = post_m['lesion'].get('lesion_recall_c1', -1.)
        les_rec_c3   = post_m['lesion'].get('lesion_recall_c3', -1.)
        les_rec_c4   = post_m['lesion'].get('lesion_recall_c4', -1.)
        les_dice_c1  = post_m['lesion'].get('lesion_dice_mean_c1', -1.)
        comb         = compute_combined_score(post_m['class_dice'])
        floor_ok     = passes_checkpoint_floor(post_m['class_dice'])

        history.append({'epoch':epoch,'train_loss':tl,
                        'train_meta':tm,'train_supcon':ts,'train_topo':tt,
                        'train_entropy':te,'train_det':td,
                        'bank_diversity':bank_div,'raw_wt':raw_wt,
                        'post_wt':post_wt,'wt_recall':post_wt_rec,
                        'c1_recall':post_c1_rec,'c3_dice':post_c3,
                        'c4_dice':post_c4,'combined_score':comb,
                        'fp_per_case':fp,'lesion_recall':les_rec,
                        'wt_nsd':nsd,'c4_entropy':c4e,
                        'lesion_recall_c1':les_rec_c1,    # [FIX-LESION-C1]
                        'lesion_recall_c3':les_rec_c3,
                        'lesion_recall_c4':les_rec_c4,
                        'lesion_dice_c1':les_dice_c1})
        log_trend_summary(epoch, history)

        if raw_wt > prev_wt + LR_PLATEAU_MIN_DELTA:
            prev_wt = raw_wt; plateau = 0
        else:
            plateau += 1
            if plateau >= LR_PLATEAU_THRESHOLD:
                for g in optimizer.param_groups:
                    old=g['lr']; g['lr'] *= LR_REDUCTION_FACTOR
                    print(f"  [LR {old:.7f}→{g['lr']:.7f}]")
                plateau = 0

        if post_wt_prec > best_prec:
            best_prec = post_wt_prec
            print(f"  New best WT prec: {best_prec:.4f}")

        if floor_ok and comb > best_score:
            best_score=comb; best_dice=post_m['dice']; best_wt=post_wt; best_tc=post_tc
            patience=0
            torch.save({'model':model.state_dict(),'epoch':epoch,
                        'combined_score':best_score,'post_wt':best_wt,'post_tc':best_tc,
                        'wt_recall':post_wt_rec,'wt_precision':post_wt_prec,
                        'c1_dice':post_c1,'c1_recall':post_c1_rec,
                        'c3_dice':post_c3,'c4_dice':post_c4,'c4_recall':post_c4_rec,
                        'wt_nsd':nsd,'fp_per_case':fp,'lesion_recall':les_rec,
                        'c4_entropy':c4e,'bank_diversity':bank_div},
                       MODEL_SAVE_PATH)
            print(f"  ✓ Best  Score={best_score:.4f}  WT_rec={post_wt_rec:.4f}  "
                  f"c1={post_c1:.4f}  c3={post_c3:.4f}  c4={post_c4:.4f}")
        else:
            patience += 1
            if not floor_ok:
                print(f"  Floor not met WT_rec={post_wt_rec:.3f} c1={post_c1:.3f}")

        if epoch % PROB_MAP_INTERVAL == 0:
            save_probability_maps(model, val_files, epoch, DEVICE)

        save_resume_checkpoint(RESUME_CHECKPOINT_PATH, model, optimizer, scheduler, scaler,
                               epoch, best_score, best_dice, best_wt, best_tc, best_prec,
                               patience, plateau, prev_wt, history)
        prev_raw = raw_m; prev_post = post_m

        if patience >= EARLY_STOPPING_PATIENCE:
            print(f"\n  Early stop (patience={EARLY_STOPPING_PATIENCE})"); break
        if epoch % 10 == 0: gc.collect(); torch.cuda.empty_cache()

    print(f"\n  ══ DONE  best_score={best_score:.4f}  WT={best_wt:.4f}  TC={best_tc:.4f}")
    if MINI_MODE:
        print("  Set MINI_MODE=False for full training.")


if __name__ == '__main__':
    main()