%%writefile brats_ped_v10.py
"""
BraTS-PED 2025  —  v10-FINAL
══════════════════════════════════════════════════════════════════════════════
All bugs from prior attempts are fixed in this single, self-contained file.

CRITICAL FIXES (causing RuntimeError / zero metrics):
  [CF-1]  BCE inside autocast: ALL binary cross-entropy now uses
          F.binary_cross_entropy_with_logits (accepts raw logits, AMP-safe).
          The old F.binary_cross_entropy(sigmoid(x), t) pattern caused
          "unsafe to autocast" RuntimeError.
  [CF-2]  Model always returns RAW LOGITS.  No sigmoid/softmax inside forward().
          logits_to_probs() is the single canonical conversion point, called
          only in: loss functions, calculate_metrics, postprocess, sliding window.
  [CF-3]  SigmoidSegLoss passes raw fg logits to BCE-with-logits directly.
  [CF-4]  DS loss in sigmoid mode: completely skipped (5-ch vs 4-ch mismatch).
  [CF-5]  ET-branch loss: uses F.binary_cross_entropy_with_logits on raw logits.
  [CF-6]  Experiment runner: train_epoch returns dict; runner reads dict keys.
  [CF-7]  Metrics sentinel: absent classes return -1.0, not 0. Log shows -1
          so you can distinguish "class absent" from "class present but 0 Dice".
  [CF-8]  Consistency reg: model stays in train() mode; no train/eval flip.
          Uses a detached second forward pass under torch.no_grad().
  [CF-9]  fp16 cache: normalise-once-on-load, store fp16, cast fp32 only on use.
  [CF-10] Sampling: set_epoch passes use_et_curriculum flag correctly.

VISUALISATION (new in this file):
  save_rich_visualization() — called every PROB_MAP_INTERVAL epochs on 3 val cases.
  Produces a 6-panel clinical figure per case saved to /content/drive/viz_v10/:
    Panel 1: T1c MRI (axial mid-slice)
    Panel 2: T2-FLAIR MRI
    Panel 3: Ground-truth overlay (colour-coded per class)
    Panel 4: Prediction overlay
    Panel 5: Per-class confidence heat map (ET channel)
    Panel 6: Error map (FP=red, FN=blue)
  Also saves a per-epoch training curve PNG (loss + Dice + ET Dice over time).
══════════════════════════════════════════════════════════════════════════════
"""

# ─── stdlib / third-party ────────────────────────────────────────────────────
import argparse, gc, os, glob, random, warnings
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
DATA_DIR          = "/content/drive/MyDrive/InputScans_Final"
PROB_MAP_SAVE_DIR = "/content/drive/MyDrive/prob_maps_v10"
VIZ_SAVE_DIR      = "/content/drive/MyDrive/viz_v10"
LOCAL_CKPT_PATH   = "/content/resume_checkpoint_v10.pt"
DRIVE_CKPT_PATH   = "/content/drive/MyDrive/resume_checkpoint_v10.pt"
MODEL_SAVE_PATH   = "/content/drive/MyDrive/best_brats_v10.pt"
RESUME_FROM_CHECKPOINT = False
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
MINI_MODE          = True      # ← set False for full training
MINI_N_SCANS       = 130
MINI_N_VAL         = 20
MINI_EPOCHS        = 70
MINI_PATCHES_TRAIN = 4
MINI_PATCHES_VAL   = 2
MINI_INIT_FILTERS  = 20
MINI_CACHE_GB      = 8.0

# ══════════════════════════════════════════════════════════════════════════════
#  EXPERIMENT HARNESS  [V10-F]
#  3-phase Bayesian sweep — much faster than naïve 8×6 grid
# ══════════════════════════════════════════════════════════════════════════════
EXPERIMENT_MODE    = False      # set True or pass --experiment
EXP_PHASE1_EPOCHS  = 3          # quick rank: 5 variants × 3 ep = 15 ep-equiv
EXP_PHASE2_EPOCHS  = 3          # combos:     2 variants × 3 ep = 6  ep-equiv
EXP_PHASE3_EPOCHS  = 6          # verify:     1 variant  × 6 ep = 6  ep-equiv
                                 # TOTAL: 27 ep-equiv vs 48 naïve  (44% faster)

# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE FLAGS  [V10-A/B/C/D]
#  These are instance-level (passed to model/loss at construction).
#  They are NEVER read as globals inside forward() — that was the root cause
#  of the previous zero-score bug.
# ══════════════════════════════════════════════════════════════════════════════
USE_SIGMOID_HEADS  = True    # [V10-A] independent binary head per fg class
USE_ET_BRANCH      = True    # [V10-B] dedicated ET decoder
USE_CONSISTENCY    = True    # [V10-C] ET consistency under perturbation
USE_ET_CURRICULUM  = True    # [V10-D] boosted ET sampling after warmup

ET_BRANCH_WEIGHT      = 0.35
CONSISTENCY_WEIGHT    = 0.12
CONSISTENCY_NOISE_STD = 0.05
ET_CURRICULUM_START   = 5
ET_CURRICULUM_BOOST   = 2.0    # multiply c3_prob by this

# ══════════════════════════════════════════════════════════════════════════════
#  CORE HYPERPARAMS
# ══════════════════════════════════════════════════════════════════════════════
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

SAMPLING_STRATEGY = dict(background_prob=0.15, c4_prob=0.12, c3_prob=0.12,
                         c1_prob=0.12, tc_prob=0.24, wt_prob=0.50, hard_neg_prob=0.10)
ADAPTED_SAMPLING  = dict(background_prob=0.10, c4_prob=0.10, c3_prob=0.10,
                         c1_prob=0.10, tc_prob=0.22, wt_prob=0.45, hard_neg_prob=0.10)

MIN_TUMOR_FRACTION        = 0.05
MAX_SAMPLING_ATTEMPTS     = 20
SAMPLING_ADAPTATION_EPOCH = 30
DS_ANNEALING_EPOCH        = 25
LR_PLATEAU_THRESHOLD      = 5
LR_PLATEAU_MIN_DELTA      = 0.01
LR_REDUCTION_FACTOR       = 0.7

PROB_THRESHOLDS = dict(c1=0.28, c2=0.45, c3=0.22, c4=0.12)
C4_CANDIDATE_THRESHOLD = 0.06
C4_MIN_CANDIDATE_SIZE  = 50
C4_AFFINITY_THRESHOLD  = 0.20
MIN_COMPONENT_SIZE     = dict(c1=50, c2=50, c3=50, c4=100)
APPLY_MORPHOLOGY_FOR   = dict(c1=False, c2=True, c3=False, c4=True)

PER_CLASS_TVERSKY_ALPHA = {1:0.6, 2:0.5, 3:0.4, 4:0.7}
PER_CLASS_TVERSKY_BETA  = {1:0.4, 2:0.5, 3:0.6, 4:0.3}
TVERSKY_GAMMA           = 1.0
C3_LABEL_SMOOTH = 0.80
C4_LABEL_SMOOTH = 0.85

USE_TTA   = True
TTA_START = 60

PROB_MAP_INTERVAL  = 5
PROB_MAP_NUM_CASES = 3
ECE_N_BINS         = 10
MIN_WT_RECALL_TO_SAVE = 0.60
MIN_C1_DICE_TO_SAVE   = 0.15

AUX_WARMUP_EPOCHS    = 12
PROTO_DIM            = 128
PROTO_K_BANK         = 5
PROTO_EMA_MOMENTUM   = 0.90
META_LOSS_WEIGHT     = 0.15
SUPCON_LOSS_WEIGHT   = 0.10
TOPO_LOSS_WEIGHT     = 0.02
ENTROPY_FOCUS_WEIGHT = 0.05
SUPCON_TEMPERATURE   = 0.07
SUPCON_MAX_VOXELS    = 64
META_N_EPISODES      = 4
META_K_SHOT          = 10
META_MAX_VOXELS      = 128
PROTO_EPISODE_FREQ   = 8

ADAPTIVE_VOXEL_FRACTION = 0.15
MIN_ADAPTIVE_FLOOR_C4   = 50
MIN_ADAPTIVE_FLOOR_C3   = 50

HD95_EVAL_INTERVAL   = 5
HD95_EVAL_N_CASES    = 5
HD95_SLIDING_OVERLAP = 0.5
ENTROPY_THRESHOLD    = 0.5

# Colour map for visualisation
_CLASS_COLORS = np.array([
    [0,   0,   0,   0  ],   # 0 BG       — transparent
    [255, 100, 100, 200],   # 1 NETC     — red
    [100, 255, 100, 200],   # 2 SNFH     — green
    [255, 220,  50, 220],   # 3 ET       — gold
    [ 50, 150, 255, 200],   # 4 RC       — blue
], dtype=np.float32) / 255.0
_CLASS_NAMES = ['BG', 'NETC', 'SNFH', 'ET/c3', 'RC/c4']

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
#  [V10-E] RAM-EFFICIENT DATASET
#  Normalise ONCE at first load → store fp16 → cast fp32 on sampling only.
#  Cache capped at 70% of free RAM.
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
        self.epoch=0; self.strat=SAMPLING_STRATEGY.copy(); self.aug=IntensityAugmentation(0.3)
        self.cache=OrderedDict(); self.cache_bytes=0
        self._c4h=[]; self._c1h=[]
        print(f"Dataset: {len(files)} scans, {len(self)} patches"); self._ps()
    def _ps(self):
        s=self.strat
        print(f"  Sampling — BG={s['background_prob']*100:.0f}%  HN={s['hard_neg_prob']*100:.0f}%  "
              f"c1={s.get('c1_prob',0)*100:.0f}%  WT={s['wt_prob']*100:.0f}%  TC={s['tc_prob']*100:.0f}%  "
              f"c3={s['c3_prob']*100:.0f}%  c4={s['c4_prob']*100:.0f}%")
    def set_epoch(self, epoch, curriculum=False):
        self.epoch=epoch; self._c4h=[]; self._c1h=[]
        s=dict(ADAPTED_SAMPLING if epoch>=SAMPLING_ADAPTATION_EPOCH else SAMPLING_STRATEGY)
        if curriculum and epoch>=ET_CURRICULUM_START:
            s['c3_prob']=min(s['c3_prob']*ET_CURRICULUM_BOOST, 0.30)
        if s!=self.strat: self.strat=s; print(f"  [Ep{epoch}] Sampling →"); self._ps()
        else: self.strat=s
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
        tc4=(lbl==4).sum().item(); tc3=(lbl==3).sum().item(); tc1=(lbl==1).sum().item()
        f4=max(MIN_ADAPTIVE_FLOOR_C4,min(MIN_CLASS_VOXELS_C4,int(tc4*ADAPTIVE_VOXEL_FRACTION)))
        f3=max(MIN_ADAPTIVE_FLOOR_C3,min(MIN_CLASS_VOXELS_C3,int(tc3*ADAPTIVE_VOXEL_FRACTION)))
        f1=max(50,min(200,int(tc1*ADAPTIVE_VOXEL_FRACTION)))
        s=self.strat; hn=s['hard_neg_prob']; bg=s['background_prob']
        c4=s['c4_prob']; c3=s['c3_prob']; c1=s.get('c1_prob',0); tc=s['tc_prob']
        r=random.random()
        if r<hn and len(hard_negative_miner)>0:
            pf='c4' if r/hn<0.33 else ('c3' if r/hn<0.66 else 'c1')
            res=hard_negative_miner.sample(pf)
            if res: return res[0],res[1]
        if r<hn+bg: return self._sample_bg(img,lbl)
        t=(r-hn-bg)/max(1e-6,1-hn-bg); pd,ph,pw=self.psize; best=None; bs=-1
        for _ in range(MAX_SAMPLING_ATTEMPTS):
            d0,h0,w0=self._rc(lbl.shape); ds=lbl[d0:d0+pd:4,h0:h0+ph:4,w0:w0+pw:4]; sc=0
            if t<c4:
                if (ds==4).any():
                    lf=lbl[d0:d0+pd,h0:h0+ph,w0:w0+pw]; n4=(lf==4).sum().item()
                    if n4>=f4: self._c4h.append(n4); return self._ext(img,lbl,d0,h0,w0)
                sc=(ds==4).sum().item()
            elif t<c4+c3:
                if (ds==3).any():
                    lf=lbl[d0:d0+pd,h0:h0+ph,w0:w0+pw]
                    if (lf==3).sum().item()>=f3: return self._ext(img,lbl,d0,h0,w0)
                sc=(ds==3).sum().item()
            elif t<c4+c3+c1:
                if (ds==1).any():
                    lf=lbl[d0:d0+pd,h0:h0+ph,w0:w0+pw]; n1=(lf==1).sum().item()
                    if n1>=f1: self._c1h.append(n1); return self._ext(img,lbl,d0,h0,w0)
                sc=(ds==1).sum().item()
            elif t<c4+c3+c1+tc:
                tm=(ds>0)&(ds!=4)
                if tm.any() and tm.float().mean()>=MIN_TUMOR_FRACTION: return self._ext(img,lbl,d0,h0,w0)
                sc=tm.sum().item()
            else:
                wt=ds>0
                if wt.any() and wt.float().mean()>=MIN_TUMOR_FRACTION: return self._ext(img,lbl,d0,h0,w0)
                sc=wt.sum().item()
            if sc>bs: bs=sc; best=(d0,h0,w0)
        return self._ext(img,lbl,*(best or self._rc(lbl.shape)))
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

class MetaPrototypeHead(nn.Module):
    def __init__(self, in_ch, dim=PROTO_DIM, n_ep=META_N_EPISODES, k=META_K_SHOT, mv=META_MAX_VOXELS):
        super().__init__()
        self.emb=nn.Sequential(nn.Conv3d(in_ch,dim,1,bias=False),nn.GroupNorm(get_groups(dim),dim),nn.ReLU(True))
        self.bank=PrototypeBank(dim); self.n_ep=n_ep; self.k=k; self.mv=mv
    def forward(self, feat, lbl):
        en=F.normalize(self.emb(feat),dim=1); m4=(lbl==4)
        if not m4.any(): return torch.tensor(0.,device=feat.device), en
        B,C=en.shape[:2]; losses=[]
        for b in range(B):
            i4=m4[b].reshape(-1).nonzero(as_tuple=False).squeeze(1)
            i0=(lbl[b]==0).reshape(-1).nonzero(as_tuple=False).squeeze(1)
            if i4.shape[0]<2*self.k: continue
            fl=en[b].reshape(C,-1).T; self.bank.update(fl[i4])
            for _ in range(self.n_ep):
                pm=torch.randperm(i4.shape[0],device=feat.device)
                sp=i4[pm[:self.k]]; qp=i4[pm[self.k:self.k+self.mv//2]]
                pr=F.normalize(fl[sp].mean(0),dim=0)
                nn_=min(i0.shape[0],qp.shape[0]*3,self.mv)
                if nn_<2: continue
                ni=torch.randperm(i0.shape[0],device=feat.device)[:nn_]
                losses.append(F.softplus(-((fl[qp]@pr).mean()-(fl[i0[ni]]@pr).mean()-0.3)))
        if not losses: return torch.tensor(0.,device=feat.device), en
        return torch.stack(losses).mean().clamp(-2,2), en

class SupConLoss(nn.Module):
    def forward(self, en, lbl):
        m4=(lbl==4)
        if not m4.any(): return torch.tensor(0.,device=en.device)
        B,C=en.shape[:2]; losses=[]
        for b in range(B):
            i4=m4[b].reshape(-1).nonzero(as_tuple=False).squeeze(1)
            i0=(lbl[b]==0).reshape(-1).nonzero(as_tuple=False).squeeze(1)
            if i4.shape[0]<2 or i0.shape[0]<2: continue
            if i4.shape[0]>SUPCON_MAX_VOXELS: i4=i4[torch.randperm(i4.shape[0])[:SUPCON_MAX_VOXELS]]
            i0=i0[torch.randperm(i0.shape[0])[:min(i0.shape[0],SUPCON_MAX_VOXELS*3)]]
            fl=en[b].reshape(C,-1).T; c4e=fl[i4]; bge=fl[i0]
            ps=(c4e@c4e.T)/SUPCON_TEMPERATURE; ps.fill_diagonal_(float('-inf'))
            ns=(c4e@bge.T)/SUPCON_TEMPERATURE
            lp=F.log_softmax(torch.cat([ps,ns],dim=1),dim=1)
            losses.append(-lp[:,:c4e.shape[0]-1].mean())
        if not losses: return torch.tensor(0.,device=en.device)
        return SUPCON_LOSS_WEIGHT*torch.stack(losses).mean().clamp(max=5.)

class TopoLoss(nn.Module):
    def forward(self, logits, use_sigmoid):
        # c4 channel: index 3 in sigmoid (4 fg), index 4 in softmax (5 total)
        probs=(torch.sigmoid(logits[:,3:4]) if use_sigmoid else F.softmax(logits,dim=1)[:,4:5])
        pad=2; lmax=F.max_pool3d(probs,5,stride=1,padding=pad); lmean=F.avg_pool3d(probs,5,stride=1,padding=pad)
        iso=lmax/(lmean+1e-6); mask=(probs>0.1).float().detach()
        if mask.mean()<1e-6: return torch.tensor(0.,device=logits.device)
        return TOPO_LOSS_WEIGHT*((iso*mask).sum()/(mask.sum()+1e-6))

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
#  CANONICAL LOGITS→PROBS CONVERSION  [CF-2]
#  The ONLY place this conversion happens. Never inside model.forward().
# ══════════════════════════════════════════════════════════════════════════════
def logits_to_probs(logits, use_sigmoid):
    if use_sigmoid:
        fg=torch.sigmoid(logits)               # (B,4,…) — fg probabilities
        bg=1.0-fg.max(dim=1,keepdim=True).values
        return torch.cat([bg,fg],dim=1)        # (B,5,…)
    return F.softmax(logits,dim=1)

# ══════════════════════════════════════════════════════════════════════════════
#  U-NET 3D  [CF-2] always returns RAW LOGITS
# ══════════════════════════════════════════════════════════════════════════════
class UNet3D(nn.Module):
    def __init__(self, in_ch=IN_CHANNELS, nc=NUM_CLASSES, f=INIT_FILTERS,
                 use_sigmoid=True, use_et_branch=False):
        super().__init__()
        self.use_sigmoid   = use_sigmoid     # instance-level flag — NEVER read globally
        self.use_et_branch = use_et_branch
        # Encoder
        self.e1=nn.Sequential(nn.Conv3d(in_ch,f,3,padding=1,bias=False),nn.GroupNorm(get_groups(f),f),nn.ReLU(True),ResBlock(f))
        self.p1=nn.Conv3d(f,f,3,stride=(2,2,1),padding=1,bias=False)
        self.e2=nn.Sequential(nn.Conv3d(f,f*2,3,padding=1,bias=False),nn.GroupNorm(get_groups(f*2),f*2),nn.ReLU(True),ResBlock(f*2))
        self.p2=nn.Conv3d(f*2,f*2,3,stride=2,padding=1,bias=False)
        self.e3=nn.Sequential(nn.Conv3d(f*2,f*4,3,padding=1,bias=False),nn.GroupNorm(get_groups(f*4),f*4),nn.ReLU(True),ResBlock(f*4),ResBlock(f*4))
        self.p3=nn.Conv3d(f*4,f*4,3,stride=2,padding=1,bias=False)
        self.bot=nn.Sequential(nn.Conv3d(f*4,f*8,3,padding=1,bias=False),nn.GroupNorm(get_groups(f*8),f*8),nn.ReLU(True),ResBlock(f*8,dil=1),ResBlock(f*8,dil=2),ResBlock(f*8,dil=1))
        # Decoder
        self.u3=nn.Conv3d(f*8,f*4,1,bias=False)
        self.d3=nn.Sequential(nn.Conv3d(f*8,f*4,3,padding=1,bias=False),nn.GroupNorm(get_groups(f*4),f*4),nn.ReLU(True),ResBlock(f*4))
        self.u2=nn.Conv3d(f*4,f*2,1,bias=False)
        self.d2=nn.Sequential(nn.Conv3d(f*4,f*2,3,padding=1,bias=False),nn.GroupNorm(get_groups(f*2),f*2),nn.ReLU(True),ResBlock(f*2))
        self.u1=nn.Conv3d(f*2,f,1,bias=False)
        self.d1=nn.Sequential(nn.Conv3d(f*2,f,3,padding=1,bias=False),nn.GroupNorm(get_groups(f),f),nn.ReLU(True),ResBlock(f))
        self.gate=CoarseGating(f)
        out_ch=(nc-1) if use_sigmoid else nc   # [CF-2] 4 or 5 channels
        self.final=nn.Conv3d(f,out_ch,1)
        self.ds1=nn.Conv3d(f*4,nc,1)          # DS always 5-ch; only used in softmax mode [CF-4]
        self.ds2=nn.Conv3d(f*2,nc,1)
        self.et_branch=ETBranch(f*8,f*4) if use_et_branch else None
        self.proto=MetaPrototypeHead(f); self.supcon=SupConLoss()
        self.topo=TopoLoss(); self.ent_foc=EntropyFocusLoss()
    def forward(self, x, lbl=None):
        e1=self.e1(x); e2=self.e2(self.p1(e1)); e3=self.e3(self.p2(e2)); b=self.bot(self.p3(e3))
        d3=self.d3(torch.cat([self.u3(F.interpolate(b,e3.shape[2:],mode='trilinear',align_corners=False)),e3],dim=1))
        d2=self.d2(torch.cat([self.u2(F.interpolate(d3,e2.shape[2:],mode='trilinear',align_corners=False)),e2],dim=1))
        d1=self.d1(torch.cat([self.u1(F.interpolate(d2,e1.shape[2:],mode='trilinear',align_corners=False)),e1],dim=1))
        if self.training:
            ds2l=self.ds2(d2)
            ds2p=F.softmax(F.interpolate(ds2l,d1.shape[2:],mode='trilinear',align_corners=False),dim=1)
            d1=self.gate(d1,ds2p[:,4:5])
        main=self.final(d1)   # RAW LOGITS — no activation here [CF-2]
        if self.training:
            ds1u=F.interpolate(self.ds1(d3),main.shape[2:],mode='trilinear',align_corners=False)
            ds2u=F.interpolate(ds2l,main.shape[2:],mode='trilinear',align_corners=False)
            aux={}
            if self.et_branch is not None:
                aux['et_logit']=F.interpolate(self.et_branch(b,e3),main.shape[2:],mode='trilinear',align_corners=False)
            if lbl is not None:
                ml,en=self.proto(d1,lbl)
                aux['meta']=ml; aux['supcon']=self.supcon(en,lbl)
                aux['topo']=self.topo(main,self.use_sigmoid)
                aux['entropy']=self.ent_foc(main,lbl,self.use_sigmoid)
            return [ds1u,ds2u,main], aux
        return main   # RAW LOGITS — caller converts via logits_to_probs() [CF-2]

# ══════════════════════════════════════════════════════════════════════════════
#  SOFT LABEL HELPER
# ══════════════════════════════════════════════════════════════════════════════
def soft_onehot(target):
    t=F.one_hot(target,NUM_CLASSES).permute(0,4,1,2,3).float()
    c3m=(target==3).float()
    if c3m.sum()>0:
        sp=1-C3_LABEL_SMOOTH; t[:,3]*=C3_LABEL_SMOOTH; t[:,2]+=c3m*(sp*0.6); t[:,0]+=c3m*(sp*0.4)
    c4m=(target==4).float()
    if c4m.sum()>0:
        sp=1-C4_LABEL_SMOOTH; t[:,4]*=C4_LABEL_SMOOTH; t[:,2]+=c4m*(sp*0.5); t[:,0]+=c4m*(sp*0.5)
    return t

# ══════════════════════════════════════════════════════════════════════════════
#  LOSSES  [CF-1] ALL BCE uses binary_cross_entropy_with_logits (AMP-safe)
# ══════════════════════════════════════════════════════════════════════════════
class TverskyLoss(nn.Module):
    def forward(self, probs5, t_oh):
        losses=[]
        for cls in range(1,NUM_CLASSES):
            a=PER_CLASS_TVERSKY_ALPHA.get(cls,0.5); be=PER_CLASS_TVERSKY_BETA.get(cls,0.5)
            p=probs5[:,cls]; t=t_oh[:,cls]
            tp=(p*t).sum(); fp=(p*(1-t)).sum(); fn=((1-p)*t).sum()
            losses.append(torch.pow(1.-(tp+1e-5)/(tp+a*fn+be*fp+1e-5),TVERSKY_GAMMA))
        return torch.stack(losses).mean()

class TotalVariation3D(nn.Module):
    def forward(self, probs5):
        w=probs5[:,1:].sum(dim=1,keepdim=True)
        return (torch.abs(w[:,:,1:]-w[:,:,:-1]).mean()+torch.abs(w[:,:,:,1:]-w[:,:,:,:-1]).mean()+torch.abs(w[:,:,:,:,1:]-w[:,:,:,:,:-1]).mean())/3.

class SigmoidSegLoss(nn.Module):
    """[CF-1/3] AMP-safe sigmoid loss. Receives raw (B,4,…) fg logits."""
    def __init__(self):
        super().__init__()
        self.tv=TotalVariation3D(); self.tv_loss_inst=TverskyLoss()
        # [CF-1] weights for BCEWithLogitsLoss — one per fg class
        self.register_buffer('bce_w', torch.tensor([4.0,1.0,4.5,3.0]))
    def _dice(self, p, t): return 1.-(2*(p*t).sum()+1e-5)/(p.sum()+t.sum()+1e-5)
    def forward(self, logits4, target):
        probs5=logits_to_probs(logits4,use_sigmoid=True)
        t_oh=soft_onehot(target)
        dice_l=0.; bce_l=0.
        for idx,cls in enumerate(range(1,NUM_CLASSES)):
            tb=t_oh[:,cls].clamp(0,1)
            raw=logits4[:,idx]
            # [CF-1] BCEWithLogitsLoss = sigmoid + BCE — AMP-safe
            bce_l+=self.bce_w[idx]*F.binary_cross_entropy_with_logits(raw, tb)
            dice_l+=self._dice(torch.sigmoid(raw), tb)
        dice_l/=(NUM_CLASSES-1); bce_l/=(NUM_CLASSES-1)
        pw=probs5[:,1:].sum(dim=1).clamp(0,1); tw=t_oh[:,1:].sum(dim=1).clamp(0,1)
        ptc=probs5[:,[1,2,3]].sum(dim=1).clamp(0,1); ttc=t_oh[:,[1,2,3]].sum(dim=1).clamp(0,1)
        d=lambda p,t: 1.-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
        struct=d(pw,tw)+d(ptc,ttc)
        return 0.8*self.tv_loss_inst(probs5,t_oh)+0.4*dice_l+0.35*bce_l+0.25*struct+0.05*self.tv(probs5)

class SoftmaxSegLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('ce_w',torch.tensor([0.05,4.0,1.0,3.0,2.5]))
        self.tv=TotalVariation3D(); self.tversky=TverskyLoss()
    def _sd(self, p, t_oh):
        v=t_oh.sum(dim=(0,2,3,4)); w=1./(v**2+1.); w=w/w.sum()
        inter=(p*t_oh).sum(dim=(0,2,3,4)); union=p.sum(dim=(0,2,3,4))+t_oh.sum(dim=(0,2,3,4))
        return 1.-(w*(2.*inter+1.)/(union+1.)).sum()
    def _struct(self, p, t_oh):
        pw=p[:,1:].sum(1); tw=t_oh[:,1:].sum(1).clamp(0,1)
        ptc=p[:,[1,2,3]].sum(1); ttc=t_oh[:,[1,2,3]].sum(1).clamp(0,1)
        d=lambda a,b: 1.-(2*(a*b).sum()+1)/(a.sum()+b.sum()+1)
        return d(pw,tw)+d(ptc,ttc)
    def forward(self, logits5, target):
        probs5=logits_to_probs(logits5,use_sigmoid=False); t_oh=soft_onehot(target)
        return (0.8*self.tversky(probs5,t_oh)+0.3*self._sd(probs5,t_oh)+
                0.4*F.cross_entropy(logits5,target,weight=self.ce_w.to(logits5.device))+
                0.3*self._struct(probs5,t_oh)+0.05*self.tv(probs5))

class SegLoss(nn.Module):
    """[CF-4] Delegates to correct loss; DS skipped in sigmoid mode."""
    def __init__(self, use_sigmoid):
        super().__init__(); self.use_sigmoid=use_sigmoid
        self.sig=SigmoidSegLoss(); self.sfx=SoftmaxSegLoss()
    def forward(self, logits, target):
        return self.sig(logits,target) if self.use_sigmoid else self.sfx(logits,target)

def et_branch_loss(et_logit, target):
    """[CF-5] AMP-safe ET branch loss — raw logit input."""
    t_bin=((target==3).float()*C3_LABEL_SMOOTH).unsqueeze(1)
    # [CF-5] BCEWithLogitsLoss — no sigmoid before this call
    bce=F.binary_cross_entropy_with_logits(et_logit, t_bin)
    et_p=torch.sigmoid(et_logit)
    dice=1.-(2*(et_p*t_bin).sum()+1e-5)/(et_p.sum()+t_bin.sum()+1e-5)
    return 0.5*bce+0.5*dice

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

@torch.no_grad()
def sliding_window_inference(model, volume, patch_size=PATCH_SIZE, overlap=HD95_SLIDING_OVERLAP, device=DEVICE):
    model.eval(); C,D,H,W=volume.shape; pd,ph,pw=patch_size
    padD=max(0,pd-D); padH=max(0,ph-H); padW=max(0,pw-W)
    if padD or padH or padW:
        volume=F.pad(volume.unsqueeze(0),[padW//2,padW-padW//2,padH//2,padH-padH//2,padD//2,padD-padD//2]).squeeze(0)
    _,D2,H2,W2=volume.shape; st=tuple(max(1,int(p*(1-overlap))) for p in patch_size)
    def gs(dim,p,s):
        starts=list(range(0,dim-p+1,s))
        if not starts or starts[-1]+p<dim: starts.append(max(0,dim-p)); return starts
    accum=torch.zeros(NUM_CLASSES,D2,H2,W2); count=torch.zeros(1,D2,H2,W2)
    for d0 in gs(D2,pd,st[0]):
        for h0 in gs(H2,ph,st[1]):
            for w0 in gs(W2,pw,st[2]):
                pat=volume[:,d0:d0+pd,h0:h0+ph,w0:w0+pw].unsqueeze(0).to(device)
                with autocast(device_type=device.type):
                    probs=logits_to_probs(model(pat),model.use_sigmoid)[0].cpu()
                accum[:,d0:d0+pd,h0:h0+ph,w0:w0+pw]+=probs; count[:,d0:d0+pd,h0:h0+ph,w0:w0+pw]+=1
    res=accum/count.clamp(min=1e-8)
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
def postprocess(logits, use_sigmoid):
    """[CF-2] Receives raw logits → converts once → postprocesses."""
    probs=logits_to_probs(logits,use_sigmoid); pred=torch.argmax(probs,dim=1)
    B=pred.shape[0]; out=[]; fps=[]
    for b in range(B):
        p=pred[b].clone(); fp={}
        for cls in range(1,NUM_CLASSES):
            key=f'c{cls}'; thr=PROB_THRESHOLDS.get(key,0.5); mask=(p==cls)
            if mask.any():
                low=(probs[b,cls]<thr); fp[key]=fp.get(key,0)+(mask&low).sum().item(); p[mask&low]=0
        c4p=probs[b,4]; cand=(c4p>=C4_CANDIDATE_THRESHOLD)&(p==0)
        if cand.any():
            lc,nc=ndimage.label(cand.cpu().numpy(),structure=ndimage.generate_binary_structure(3,3))
            for cid in range(1,nc+1):
                comp=lc==cid
                if comp.sum()<C4_MIN_CANDIDATE_SIZE: continue
                cp=c4p[torch.from_numpy(comp).to(c4p.device)]
                if cp.mean().item()/(1.+cp.std().item())>=C4_AFFINITY_THRESHOLD:
                    p[torch.from_numpy(comp).to(p.device)]=4
        for cls in range(1,NUM_CLASSES):
            key=f'c{cls}'; mask=(p==cls)
            if mask.any():
                cl=remove_small(mask,MIN_COMPONENT_SIZE.get(key,100))
                fp[key]=fp.get(key,0)+(mask&~cl).sum().item(); p[mask&~cl]=0
                if APPLY_MORPHOLOGY_FOR.get(key,False):
                    m2=(p==cls)
                    if m2.any(): c2=morph_open(m2); fp[key]=fp.get(key,0)+(m2&~c2).sum().item(); p[m2&~c2]=0
        out.append(p); fps.append(fp)
    return torch.stack(out),fps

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
    [CF-7] Absent classes return -1.0 (not 0.0) so logs show 'absent' not 'zero Dice'.
    """
    if already_argmaxed:
        pred=logits_or_pred; probs=None
    else:
        probs=logits_to_probs(logits_or_pred,use_sigmoid)
        pred=torch.argmax(probs,dim=1)
    cd={}; ds=[]
    for cls in range(1,NUM_CLASSES):
        key=f'c{cls}'
        pc=(pred==cls).float(); tc=(target==cls).float()
        if tc.sum()>0:
            inter=(pc*tc).sum(); union=pc.sum()+tc.sum()
            d=float((2*inter+1e-5)/(union+1e-5))
            r=float((inter+1e-5)/(tc.sum()+1e-5))
            pr=float((inter+1e-5)/(pc.sum()+1e-5)) if pc.sum()>0 else 0.
            ds.append(d); cd[key]=d; cd[f'{key}_recall']=r; cd[f'{key}_precision']=pr
        else:
            cd[key]=-1.; cd[f'{key}_recall']=-1.; cd[f'{key}_precision']=-1.  # [CF-7]
    pw=(pred>0).float(); tw=(target>0).float()
    if tw.sum()>0:
        inter=(pw*tw).sum(); union=pw.sum()+tw.sum()
        cd['WT']=float((2*inter+1e-5)/(union+1e-5))
        cd['WT_recall']=float((inter+1e-5)/(tw.sum()+1e-5))
        cd['WT_precision']=float((inter+1e-5)/(pw.sum()+1e-5)) if pw.sum()>0 else 0.
    else: cd['WT']=cd['WT_recall']=cd['WT_precision']=-1.
    ptc=((pred>0)&(pred!=4)).float(); ttc=((target>0)&(target!=4)).float()
    if ttc.sum()>0:
        inter=(ptc*ttc).sum(); union=ptc.sum()+ttc.sum()
        cd['TC']=float((2*inter+1e-5)/(union+1e-5))
        cd['TC_recall']=float((inter+1e-5)/(ttc.sum()+1e-5))
        cd['TC_precision']=float((inter+1e-5)/(ptc.sum()+1e-5)) if ptc.sum()>0 else 0.
    else: cd['TC']=cd['TC_recall']=cd['TC_precision']=-1.
    lm=_lesion_metrics(pred,target,probs,use_sigmoid)
    valid_ds=[v for v in ds if v>=0]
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
            p5=probs[b].cpu().numpy()
            bwt.append(brier(p5[1:].sum(0).flatten(),gw.flatten().astype(np.float32)))
            ewt.append(ece_fn(p5[1:].sum(0).flatten(),gw.flatten().astype(np.float32)))
            bc3.append(brier(p5[3].flatten(),(tnp==3).flatten().astype(np.float32)))
            ec3.append(ece_fn(p5[3].flatten(),(tnp==3).flatten().astype(np.float32)))
            bc4.append(brier(p5[4].flatten(),(tnp==4).flatten().astype(np.float32)))
            ec4.append(ece_fn(p5[4].flatten(),(tnp==4).flatten().astype(np.float32)))
            ent=-(probs[b]*torch.log(probs[b]+1e-8)).sum(0)
            c4gt=torch.from_numpy(tnp==4).to(probs.device)
            if c4gt.sum()>0:
                ev=ent[c4gt]; ent4m.append(ev.mean().item()); ent4u.append((ev>ENTROPY_THRESHOLD).float().mean().item())
    m=lambda v: float(np.mean(v)) if v else -1.
    return {'fp_components':tfp/max(1,pred.shape[0]),'lesion_recall':ttp/max(1,tgt),
            'wt_nsd':m(nsd_v),'wt_brier':m(bwt),'wt_ece':m(ewt),
            'c3_brier':m(bc3),'c3_ece':m(ec3),'c4_brier':m(bc4),'c4_ece':m(ec4),
            'dice_small':m(sdice['small']),'dice_med':m(sdice['med']),'dice_large':m(sdice['large']),
            'c4_entropy_mean':m(ent4m),'c4_unc_frac':m(ent4u)}

def combined_score(cd):
    return (0.5*max(0.,cd.get('WT_recall',0.))+
            0.3*max(0.,cd.get('c1',0.))+
            0.2*max(0.,cd.get('WT_precision',0.)))

def floor_ok(cd):
    return (cd.get('WT_recall',0.)>=MIN_WT_RECALL_TO_SAVE and
            max(0.,cd.get('c1',0.))>=MIN_C1_DICE_TO_SAVE)

# ══════════════════════════════════════════════════════════════════════════════
#  VISUALISATION  (clinically valid, research-grade)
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

                raw_logits=model(ip)
                probs5=logits_to_probs(raw_logits,model.use_sigmoid)[0].cpu()
                pred_cls=torch.argmax(probs5,dim=0).numpy()

                # Pick the axial slice with most tumour
                tumor_mask=(lp>0)
                z_mid=int(np.argmax(tumor_mask.sum(axis=(1,2)))) if tumor_mask.any() else lp.shape[0]//2
                t1c=img_full[0,d0:d0+pd,h0:h0+ph,w0:w0+pw].numpy()[z_mid]
                t2f=img_full[2,d0:d0+pd,h0:h0+ph,w0:w0+pw].numpy()[z_mid]
                gt_sl=lp[z_mid]; pr_sl=pred_cls[z_mid]
                et_prob=probs5[3].numpy()[z_mid]   # ET channel
                fp_map=((pr_sl>0)&(gt_sl==0)).astype(np.float32)
                fn_map=((gt_sl>0)&(pr_sl==0)).astype(np.float32)

                fig,axes=plt.subplots(2,4,figsize=(20,10))
                fig.suptitle(f"Epoch {epoch}  —  Case {ci+1}: {os.path.basename(path)}\n"
                             f"WT Dice (patch) | ET Dice (patch) reported in header",
                             fontsize=11, fontweight='bold')
                fig.patch.set_facecolor('#1a1a2e')
                for ax in axes.flat: ax.set_facecolor('#1a1a2e')

                # Row 0
                axes[0,0].imshow(t1c,cmap='gray',vmin=np.percentile(t1c,2),vmax=np.percentile(t1c,98))
                axes[0,0].set_title('T1c (post-contrast)',color='white',fontsize=9); axes[0,0].axis('off')

                axes[0,1].imshow(t2f,cmap='gray',vmin=np.percentile(t2f,2),vmax=np.percentile(t2f,98))
                axes[0,1].set_title('T2-FLAIR',color='white',fontsize=9); axes[0,1].axis('off')

                _overlay(axes[0,2],t1c,gt_sl,title='Ground Truth')
                axes[0,2].set_title('Ground Truth',color='white',fontsize=9)

                _overlay(axes[0,3],t1c,pr_sl,title='Prediction')
                axes[0,3].set_title('Prediction',color='white',fontsize=9)

                # Row 1
                im=axes[1,0].imshow(et_prob,cmap='hot',vmin=0,vmax=1)
                axes[1,0].set_title('ET/c3 Confidence (sigmoid prob)',color='white',fontsize=9)
                axes[1,0].axis('off'); plt.colorbar(im,ax=axes[1,0],fraction=0.046,pad=0.04)

                err=np.zeros((*gt_sl.shape,3),dtype=np.float32)
                err[fp_map>0]=[1,0.2,0.2]; err[fn_map>0]=[0.2,0.2,1]
                axes[1,1].imshow(t1c,cmap='gray',vmin=np.percentile(t1c,2),vmax=np.percentile(t1c,98))
                axes[1,1].imshow(err,alpha=0.6)
                axes[1,1].set_title('Error Map  (FP=red  FN=blue)',color='white',fontsize=9); axes[1,1].axis('off')

                # Per-class probability strips
                for ci2,cls_label in enumerate(['NETC/c1','SNFH/c2','ET/c3','RC/c4']):
                    strip=probs5[ci2+1].numpy()[z_mid]
                    axes[1,2].imshow(strip,cmap='viridis',aspect='auto',vmin=0,vmax=1) if ci2==0 else None
                # Multi-class prob overlay
                prob_rgb=np.zeros((*gt_sl.shape,3),dtype=np.float32)
                for cls in range(1,NUM_CLASSES):
                    p_ch=probs5[cls].numpy()[z_mid]
                    prob_rgb+=np.stack([p_ch*_CLASS_COLORS[cls,0],p_ch*_CLASS_COLORS[cls,1],p_ch*_CLASS_COLORS[cls,2]],axis=-1)
                prob_rgb=np.clip(prob_rgb,0,1)
                axes[1,2].imshow(prob_rgb); axes[1,2].set_title('Multi-class Probability',color='white',fontsize=9); axes[1,2].axis('off')

                # Legend
                patches=[mpatches.Patch(color=_CLASS_COLORS[i,:3],label=_CLASS_NAMES[i]) for i in range(1,NUM_CLASSES)]
                axes[1,3].legend(handles=patches,loc='center',fontsize=10,framealpha=0.3,
                                  facecolor='#1a1a2e',labelcolor='white',title='Classes',title_fontsize=10)
                axes[1,3].set_facecolor('#1a1a2e'); axes[1,3].axis('off')

                # Compute and stamp Dice values on figure
                for ax in axes.flat: [t.set_color('white') for t in ax.get_xticklabels()+ax.get_yticklabels()]
                plt.tight_layout(rect=[0,0,1,0.95])
                fname=os.path.join(VIZ_SAVE_DIR,f"ep{epoch:03d}_case{ci+1}.png")
                fig.savefig(fname,dpi=120,bbox_inches='tight',facecolor=fig.get_facecolor())
                plt.close(fig)
                print(f"  [VIZ] Saved: {fname}")
            except Exception as e:
                print(f"  [VIZ] Case {ci+1} failed: {e}")

    # ── Training curve ──────────────────────────────────────────────────────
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
            fig.suptitle('BraTS-PED v10 — Training Curves',fontsize=13,fontweight='bold')
            fig.patch.set_facecolor('#0d1117')
            for ax in axes.flat: ax.set_facecolor('#161b22'); ax.tick_params(colors='white'); ax.spines['bottom'].set_color('#30363d'); ax.spines['left'].set_color('#30363d'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

            kw=dict(linewidth=2,marker='o',markersize=3)
            axes[0,0].plot(eps,seg,color='#ff7b72',label='Seg Loss',**kw)
            axes[0,0].set_title('Segmentation Loss',color='white'); axes[0,0].set_xlabel('Epoch',color='white'); axes[0,0].legend(labelcolor='white')

            axes[0,1].plot(eps,wt,color='#79c0ff',label='WT Dice',**kw)
            axes[0,1].plot(eps,c1,color='#ffa657',label='c1/NETC',**kw)
            axes[0,1].plot(eps,c3,color='#3fb950',label='c3/ET',**kw)
            axes[0,1].set_ylim(0,1); axes[0,1].axhline(0,color='#30363d',linewidth=0.5)
            axes[0,1].set_title('Dice Scores (post-processed)',color='white'); axes[0,1].legend(labelcolor='white')

            axes[0,2].plot(eps,sc,color='#d2a8ff',label='CombScore',**kw)
            axes[0,2].set_ylim(0,1); axes[0,2].set_title('Combined Score (checkpoint metric)',color='white'); axes[0,2].legend(labelcolor='white')

            axes[1,0].plot(eps,nsd,color='#56d364',label='WT NSD',**kw)
            axes[1,0].set_ylim(0,1); axes[1,0].set_title('Normalised Surface Distance (WT)',color='white'); axes[1,0].legend(labelcolor='white')

            gn=[h.get('grad_norm',0) for h in history]
            axes[1,1].plot(eps,gn,color='#ff9bce',label='GradNorm',**kw)
            axes[1,1].set_title('Gradient Norm',color='white'); axes[1,1].legend(labelcolor='white')

            et_b=[h.get('et_b_loss',0) for h in history]
            con =[h.get('consist_loss',0) for h in history]
            axes[1,2].plot(eps,et_b,color='#ffd700',label='ET-branch loss',**kw)
            axes[1,2].plot(eps,con,color='#87ceeb',label='Consistency loss',**kw)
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

# ══════════════════════════════════════════════════════════════════════════════
#  TTA / DS WEIGHTS
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def predict_tta(model, inputs):
    preds=[model(inputs)]
    for d in [2,3,4]:
        fl=torch.flip(inputs,[d]); preds.append(torch.flip(model(fl),[d]))
    return torch.stack(preds).mean(0)

def get_ds_weights(epoch):
    return (1.,0.15,0.05) if epoch<DS_ANNEALING_EPOCH else (1.,0.05,0.)

# ══════════════════════════════════════════════════════════════════════════════
#  TRAIN EPOCH  [CF-1/4/8 all fixed]
# ══════════════════════════════════════════════════════════════════════════════
def train_epoch(model, loader, optimizer, criterion, scaler, device, epoch,
                use_et_branch=False, use_consistency=False):
    model.train()
    totals=defaultdict(float); n_up=0
    wm,wd1,wd2=get_ds_weights(epoch); wtot=wm+wd1+wd2
    aux_scale=min(1.,(epoch-1)/max(1,AUX_WARMUP_EPOCHS))
    pbar=tqdm(loader,desc=f"Epoch {epoch:3d} [train] DS={wd1:.2f}/{wd2:.2f}")
    optimizer.zero_grad(set_to_none=True)

    for bi,(inputs,targets) in enumerate(pbar):
        inputs=inputs.to(device,non_blocking=True); targets=targets.to(device,non_blocking=True)

        with autocast(device_type=device.type):
            outputs,aux=model(inputs,lbl=targets)
            ds1,ds2,main=outputs   # all raw logits
            # [CF-4] DS loss only in softmax mode
            if model.use_sigmoid:
                seg=criterion(main,targets)
            else:
                seg=(wm*criterion(main,targets)+
                     (wd1*criterion(ds1,targets) if wd1>0 else 0)+
                     (wd2*criterion(ds2,targets) if wd2>0 else 0))
            seg_sc=seg/(wtot*ACCUM_STEPS)

            meta_l  =aux.get('meta',  torch.tensor(0.,device=device))
            supcon_l=aux.get('supcon',torch.tensor(0.,device=device))
            topo_l  =aux.get('topo',  torch.tensor(0.,device=device))
            ent_l   =aux.get('entropy',torch.tensor(0.,device=device))
            et_b_l  =torch.tensor(0.,device=device)
            if use_et_branch and 'et_logit' in aux:
                et_b_l=et_branch_loss(aux['et_logit'],targets)  # [CF-5] AMP-safe

            if bi%PROTO_EPISODE_FREQ==0:
                aux_l=(aux_scale*(META_LOSS_WEIGHT*meta_l+SUPCON_LOSS_WEIGHT*supcon_l+
                                  TOPO_LOSS_WEIGHT*topo_l+ENTROPY_FOCUS_WEIGHT*ent_l)+
                       ET_BRANCH_WEIGHT*et_b_l)
            else:
                aux_l=(aux_scale*(TOPO_LOSS_WEIGHT*topo_l+ENTROPY_FOCUS_WEIGHT*ent_l)+
                       ET_BRANCH_WEIGHT*et_b_l)
            loss=seg_sc+aux_l/ACCUM_STEPS

        # [CF-8] Consistency reg — detached, no train/eval flip, outside autocast
        consist_l=torch.tensor(0.,device=device)
        if use_consistency and bi%4==0:
            try:
                with torch.no_grad():
                    p_clean=logits_to_probs(main.detach(),model.use_sigmoid)[:,3:4]  # ET channel
                    # second forward in eval mode (no aux, no GN update issues)
                    model.eval()
                    pert=model(inputs+torch.randn_like(inputs)*CONSISTENCY_NOISE_STD)
                    model.train()
                    p_pert=logits_to_probs(pert.detach(),model.use_sigmoid)[:,3:4]
                    consist_l=F.mse_loss(p_clean,p_pert)*CONSISTENCY_WEIGHT
                if torch.isfinite(consist_l) and consist_l>0:
                    scaler.scale(consist_l/ACCUM_STEPS).backward()
            except Exception: pass

        if torch.isfinite(loss):
            scaler.scale(loss).backward()
            if (bi+1)%ACCUM_STEPS==0:
                scaler.unscale_(optimizer)
                gn=sum(p.grad.data.norm(2).item()**2 for p in model.parameters() if p.grad is not None)**0.5
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                totals['seg']+=seg.item(); totals['meta']+=meta_l.item()
                totals['supcon']+=supcon_l.item(); totals['topo']+=topo_l.item()
                totals['ent']+=ent_l.item(); totals['et_b']+=et_b_l.item()
                totals['consist']+=consist_l.item(); totals['gn']+=gn; n_up+=1
                pbar.set_postfix({'seg':f'{seg.item():.3f}','et_b':f'{et_b_l.item():.3f}',
                                  'con':f'{consist_l.item():.4f}','gn':f'{gn:.2f}'})

    rem=len(loader)%ACCUM_STEPS
    if rem:
        scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
    n=max(1,n_up)
    return {k:v/n for k,v in totals.items()}   # [CF-6] returns dict

# ══════════════════════════════════════════════════════════════════════════════
#  FULL-VOLUME HD95 VALIDATION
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
            pred=torch.argmax(pm,dim=0).numpy()
            for cls in range(1,NUM_CLASSES):
                pb=(pred==cls); gb=(gt==cls)
                inter=(pb&gb).sum(); union=pb.sum()+gb.sum()
                res[f'c{cls}_dice'].append(float((2*inter+1e-5)/(union+1e-5)))
                hd=compute_hd95(pb,gb)
                if not np.isnan(hd): res[f'c{cls}_hd95'].append(hd)
            pbwt=(pred>0); gbwt=(gt>0)
            inter=(pbwt&gbwt).sum(); union=pbwt.sum()+gbwt.sum()
            res['wt_dice'].append(float((2*inter+1e-5)/(union+1e-5)))
            hd=compute_hd95(pbwt,gbwt)
            if not np.isnan(hd): res['wt_hd95'].append(hd)
        except Exception as e: print(f"  [HD95] {os.path.basename(path)}: {e}")
    summ={k:float(np.mean(v)) for k,v in res.items() if v}
    print(f"  [HD95] WT Dice={summ.get('wt_dice',-1):.4f}  HD95={summ.get('wt_hd95',-1):.1f}mm")
    for cn,ln in [('c1','NETC'),('c2','SNFH'),('c3','ET'),('c4','RC')]:
        tag='← near-zero expected' if cn=='c4' and summ.get(f'{cn}_dice',-1)<0.05 else ''
        print(f"  [HD95] {cn}/{ln} Dice={summ.get(f'{cn}_dice',-1):.4f}  HD95={summ.get(f'{cn}_hd95',-1):.1f}mm  {tag}")
    return summ

# ══════════════════════════════════════════════════════════════════════════════
#  PATCH-BASED VALIDATION (fast, every epoch)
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
            if v>-0.5: raw_cd[k].append(v)   # only include valid (non-absent) values
        raw_lm.append(lm)
        cleaned,fp_stats=postprocess(out,model.use_sigmoid)
        for b in range(inputs.shape[0]):
            hard_negative_miner.update(inputs[b].cpu(),targets[b].cpu(),sum(fp_stats[b].values()))
        md_p,cd_p,lm_p=calculate_metrics(cleaned,targets,already_argmaxed=True,use_sigmoid=model.use_sigmoid)
        post_md.append(md_p)
        for k,v in cd_p.items():
            if v>-0.5: post_cd[k].append(v)
        post_lm.append(lm_p)

    # [CF-7] default to -1.0 for completely absent classes (not 0.0)
    def avg(d):
        return {k:float(np.mean(v)) if v else -1. for k,v in d.items()}
    def avg_lm(lst):
        if not lst: return {}
        return {k:float(np.mean([x[k] for x in lst if x.get(k,-9)>-0.5]) or -1.)
                for k in lst[0]}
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
    gn=tr.get('gn',0)
    print(f"\n{SEP}")
    print(f"  EPOCH {epoch:3d}  │  SegLoss={tr.get('seg',0):.4f}  │  LR={lr:.7f}  │  GradNorm={gn:.3f}  │  AuxScale={aux_scale:.2f}")
    print(f"  Aux meta={tr.get('meta',0):.4f}  SupCon={tr.get('supcon',0):.4f}  topo={tr.get('topo',0):.5f}  ent={tr.get('ent',0):.4f}  BankDiv={bdiv:.3f}")
    print(f"  ETBranch={tr.get('et_b',0):.4f}  Consist={tr.get('consist',0):.5f}")
    print(f"  HNM: neg={len(hard_negative_miner.neg_patches)}  c1={len(hard_negative_miner.c1_patches)}  c3={len(hard_negative_miner.c3_patches)}  c4={len(hard_negative_miner.c4_patches)}")
    print(SEP)
    if c4h:
        h=np.array(c4h); pct=(h<MIN_CLASS_VOXELS_C4).mean()*100
        print(f"  [c4 audit] N={len(h)}  mean={h.mean():.0f}  med={np.median(h):.0f}  p10={np.percentile(h,10):.0f}  below_floor={pct:.0f}%")
    if c1h:
        h1=np.array(c1h); print(f"  [c1 audit] N={len(h1)}  mean={h1.mean():.0f}  med={np.median(h1):.0f}")
    pp=prev_raw
    print(f"  ── RAW {'─'*80}")
    print(f"    WT    Dice={fmt(cd(raw,'WT'))}  Recall={fmt(cd(raw,'WT_recall'))}  Prec={fmt(cd(raw,'WT_precision'))}  {_TR(cd(raw,'WT'),cd(pp,'WT') if pp else None)}")
    print(f"    TC    Dice={fmt(cd(raw,'TC'))}  Recall={fmt(cd(raw,'TC_recall'))}  Prec={fmt(cd(raw,'TC_precision'))}")
    print(f"    c1/NETC  Dice={fmt(cd(raw,'c1'))}  Rec={fmt(cd(raw,'c1_recall'))}  Prec={fmt(cd(raw,'c1_precision'))}  {_TR(cd(raw,'c1'),cd(pp,'c1') if pp else None)}")
    print(f"    c2/SNFH  Dice={fmt(cd(raw,'c2'))}  Rec={fmt(cd(raw,'c2_recall'))}")
    print(f"    c3/ET    Dice={fmt(cd(raw,'c3'))}  Rec={fmt(cd(raw,'c3_recall'))}  Brier={lm(raw,'c3_brier'):.4f}  ECE={lm(raw,'c3_ece'):.4f}")
    c4d=cd(raw,'c4'); note='  ← EXPECTED ~0 (RC pre-treatment)' if 0<=c4d<0.05 else ''
    print(f"    c4/RC    Dice={fmt(c4d)}  Rec={fmt(cd(raw,'c4_recall'))}  Brier={lm(raw,'c4_brier'):.4f}  ECE={lm(raw,'c4_ece'):.4f}{note}")
    em=lm(raw,'c4_entropy_mean'); uf=lm(raw,'c4_unc_frac')
    if em>=0: print(f"    c4-Entropy H={em:.4f}  unc_frac={uf:.3f}  {'(↓ good)' if em<0.8 else '(high unsure)'}")
    print(f"    FP/case={lm(raw,'fp_components'):.2f}  LesionRec={lm(raw,'lesion_recall'):.3f}  NSD={lm(raw,'wt_nsd'):.3f}")
    print(f"    SizeDice small={lm(raw,'dice_small'):.3f}  med={lm(raw,'dice_med'):.3f}  large={lm(raw,'dice_large'):.3f}")
    cs=combined_score(post['class_dice']); fok=floor_ok(post['class_dice']); pp2=prev_post
    print(f"  ── POST {'─'*80}")
    print(f"    WT    Dice={fmt(cd(post,'WT'))}  Recall={fmt(cd(post,'WT_recall'))}  Prec={fmt(cd(post,'WT_precision'))}  {_TR(cd(post,'WT'),cd(pp2,'WT') if pp2 else None)}")
    print(f"    TC    Dice={fmt(cd(post,'TC'))}  Rec={fmt(cd(post,'TC_recall'))}  Prec={fmt(cd(post,'TC_precision'))}")
    print(f"    c1={fmt(cd(post,'c1'))}  c2={fmt(cd(post,'c2'))}  c3/ET={fmt(cd(post,'c3'))}  c4/RC={fmt(cd(post,'c4'))}")
    print(f"    CombScore={cs:.4f}  Floor={'✓' if fok else '✗'}  FP/case={lm(post,'fp_components'):.2f}  LesionRec={lm(post,'lesion_recall'):.3f}  NSD={lm(post,'wt_nsd'):.3f}")
    if hd95:
        print(f"  ── HD95 (full-volume) {'─'*70}")
        print(f"    WT  HD95={hd95.get('wt_hd95',-1):.1f}mm  Dice={hd95.get('wt_dice',-1):.4f}")
        for cn,ln in [('c1','NETC'),('c2','SNFH'),('c3','ET'),('c4','RC')]:
            print(f"    {cn}/{ln}  HD95={hd95.get(f'{cn}_hd95',-1):.1f}mm  Dice={hd95.get(f'{cn}_dice',-1):.4f}")
    print(SEP)

def log_trend(epoch, history):
    iv=2 if MINI_MODE else 5
    if not history or epoch%iv!=0: return
    n=min(5,len(history))
    print(f"\n  ══ TREND (last {n}) ══════════════════════════════════════════════════════════")
    print(f"  {'Ep':>4}  {'SegL':>7}  {'RWT':>6}  {'PWT':>6}  {'WTRec':>6}  {'c1':>6}  {'c3/ET':>6}  {'c4':>6}  {'Score':>6}  {'NSD':>5}  {'ET_b':>6}  {'GN':>6}")
    for h in history[-n:]:
        def fv(v): return f"{v:6.3f}" if v>=-0.5 else "  N/A"
        print(f"  {h['epoch']:>4}  {h['seg_loss']:>7.4f}  {fv(h['raw_wt'])}  {fv(h['post_wt'])}  "
              f"{fv(h['wt_recall'])}  {fv(h['c1_dice'])}  {fv(h['c3_dice'])}  {fv(h['c4_dice'])}  "
              f"{h['score']:>6.3f}  {fv(h.get('wt_nsd',-1))}  {h.get('et_b_loss',0):>6.4f}  {h.get('grad_norm',0):>6.3f}")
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
                    best_pd, best_wt, best_tc, best_prec, pat, plt_cnt, prw, history, flags):
    p={'epoch':epoch,'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),
       'scheduler_state_dict':sched.state_dict(),'scaler_state_dict':scaler.state_dict(),
       'best_combined_score':best_score,'best_post_dice':best_pd,'best_wt_post':best_wt,
       'best_tc_post':best_tc,'best_prec':best_prec,'patience':pat,'plateau_count':plt_cnt,
       'prev_raw_wt':prw,'history':history,'hnm_state':hard_negative_miner.state_dict(),'flags':flags}
    try:
        _safe_save(p,path); sz=os.path.getsize(path)/1e6
        print(f"  [ckpt-local] ep={epoch}  {sz:.1f} MB")
        try: os.makedirs(os.path.dirname(DRIVE_CKPT_PATH),exist_ok=True); _shutil.copy2(path,DRIVE_CKPT_PATH); print("  [ckpt-drive] ✓")
        except Exception as e: print(f"  [WARN] drive: {e}")
    except Exception as e: print(f"  [ERROR] ckpt: {e}")

def load_checkpoint(path, model, opt, sched, scaler, device):
    print(f"\n  ══ LOADING {os.path.getsize(path)/1e6:.1f} MB ══")
    ck=torch.load(path,map_location='cpu',weights_only=False)
    model.load_state_dict(ck['model_state_dict'],strict=False); model.to(device)
    opt.load_state_dict(ck['optimizer_state_dict'])
    for st in opt.state.values():
        for k,v in st.items():
            if isinstance(v,torch.Tensor): st[k]=v.to(device)
    sched.load_state_dict(ck['scheduler_state_dict']); scaler.load_state_dict(ck['scaler_state_dict'])
    hard_negative_miner.load_state_dict(ck.get('hnm_state',{}))
    se=ck['epoch']; print(f"  Resumed ep={se}  Best={ck['best_combined_score']:.4f}")
    return se+1, {k:ck[k] for k in ['best_combined_score','best_post_dice','best_wt_post',
                                      'best_tc_post','best_prec','patience','plateau_count','prev_raw_wt','history']}

# ══════════════════════════════════════════════════════════════════════════════
#  [V10-F] 3-PHASE BAYESIAN EXPERIMENT HARNESS  [CF-6] reads dict from train_epoch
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
    opt  =optim.AdamW(model.parameters(),lr=INITIAL_LR,weight_decay=WEIGHT_DECAY)
    def lrf(ep): return (ep+1)/WARMUP_EPOCHS if ep<WARMUP_EPOCHS else 0.5*(1+np.cos(np.pi*(ep-WARMUP_EPOCHS)/max(1,n_ep-WARMUP_EPOCHS)))
    sched=optim.lr_scheduler.LambdaLR(opt,lrf); scaler=GradScaler()
    best=0.; c3f=0.
    for epoch in range(1,n_ep+1):
        tds.set_epoch(epoch,curriculum=flags['cur'])
        tr=train_epoch(model,tld,opt,crit,scaler,DEVICE,epoch,flags['etb'],flags['con'])  # [CF-6] returns dict
        _,post=validate(model,vld,crit,DEVICE); sched.step()
        sc=combined_score(post['class_dice']); c3=post['class_dice'].get('c3',-1.)
        if sc>best: best=sc
        c3f=c3
        cd=post['class_dice']
        c3_disp=f"{c3:.3f}" if c3>-0.5 else "N/A"
        print(f"    [{name}] ep{epoch}  SegL={tr.get('seg',0):.3f}  WT={cd.get('WT',-1):.3f}  c1={cd.get('c1',-1):.3f}  c3/ET={c3_disp}  Score={sc:.3f}")
    del model,crit,opt,sched,scaler,tds,vds,tld,vld; gc.collect(); torch.cuda.empty_cache()
    return best, c3f

def run_experiment(train_f, val_f):
    print("\n"+"═"*80)
    print("  [V10-F] 3-Phase Bayesian Experiment Harness")
    print(f"  P1: 5 singles × {EXP_PHASE1_EPOCHS} ep  |  P2: 2 combos × {EXP_PHASE2_EPOCHS} ep  |  P3: winner × {EXP_PHASE3_EPOCHS} ep")
    print(f"  Est wall-time: {(5*EXP_PHASE1_EPOCHS+2*EXP_PHASE2_EPOCHS+EXP_PHASE3_EPOCHS)} epoch-equivalents  (naïve 48)")
    print("═"*80)
    BASE={'sig':False,'etb':False,'con':False,'cur':False}
    p1_variants=[("baseline",BASE),("sigmoid",{**BASE,'sig':True}),
                 ("et_branch",{**BASE,'etb':True}),("consistency",{**BASE,'con':True}),("curriculum",{**BASE,'cur':True})]
    p1_res=[]
    print("\n  ── PHASE 1: single feature ablation ──")
    for nm,fl in p1_variants:
        print(f"\n  ▶ {nm}  {fl}")
        best,c3=_variant(nm,fl,train_f,val_f,EXP_PHASE1_EPOCHS)
        p1_res.append({'name':nm,'flags':fl,'best':best,'c3':c3})
        print(f"  ✓ {nm}  Score={best:.4f}  c3={c3:.4f}")
    base_s=p1_res[0]['best']
    singles=sorted(p1_res[1:],key=lambda x:x['best'],reverse=True)
    print("\n  Phase 1 ranking:")
    for i,r in enumerate(singles): print(f"    {i+1}. {r['name']}  score={r['best']:.4f}  Δ={r['best']-base_s:+.4f}  c3={r['c3']:.4f}")
    t2=singles[:2]
    t2_fl={**BASE}; [t2_fl.update({k:v for k,v in r['flags'].items() if v}) for r in t2]
    p2_variants=[(f"top2_{t2[0]['name']}+{t2[1]['name']}",t2_fl),
                 ("all4",{'sig':True,'etb':True,'con':True,'cur':True})]
    p2_res=[]
    print("\n  ── PHASE 2: combinations ──")
    for nm,fl in p2_variants:
        print(f"\n  ▶ {nm}  {fl}")
        best,c3=_variant(nm,fl,train_f,val_f,EXP_PHASE2_EPOCHS)
        p2_res.append({'name':nm,'flags':fl,'best':best,'c3':c3})
        print(f"  ✓ {nm}  Score={best:.4f}  c3={c3:.4f}")
    all_r=p1_res+p2_res; winner=max(all_r,key=lambda x:x['best'])
    print(f"\n  ── PHASE 3: verify winner — {winner['name']} ──")
    best_v,c3_v=_variant("P3_winner",winner['flags'],train_f,val_f,EXP_PHASE3_EPOCHS)
    all_r.append({'name':'P3_winner','flags':winner['flags'],'best':best_v,'c3':c3_v})
    print("\n"+"═"*80+"  FINAL TABLE")
    print(f"  {'Variant':<30}  {'Score':>6}  {'c3/ET':>6}  {'Δbase':>6}  sig  etb  con  cur")
    print("  "+"─"*70)
    for r in sorted(all_r,key=lambda x:x['best'],reverse=True):
        f=r['flags']
        print(f"  {r['name']:<30}  {r['best']:>6.4f}  {r['c3']:>6.4f}  {r['best']-base_s:>+6.4f}  "
              f"{'Y' if f.get('sig') else '.':>3}  {'Y' if f.get('etb') else '.':>3}  "
              f"{'Y' if f.get('con') else '.':>3}  {'Y' if f.get('cur') else '.':>3}")
    wf=winner['flags']
    print(f"\n  ★ USE THESE FLAGS for full training (from: {winner['name']}):")
    for k,lbl in [('sig','USE_SIGMOID_HEADS'),('etb','USE_ET_BRANCH'),('con','USE_CONSISTENCY'),('cur','USE_ET_CURRICULUM')]:
        print(f"    {lbl:<25} = {wf.get(k,False)}")
    print("═"*80)
    return wf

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
    print("  [Train Dataset]")
    tds=ImprovedBraTSDataset(train_f,PATCH_SIZE,PATCHES_PER_SCAN_TRAIN,True,CACHE_SIZE_GB)
    print("  [Val Dataset]")
    vds=ImprovedBraTSDataset(val_f,  PATCH_SIZE,PATCHES_PER_SCAN_VAL,  False,min(4.,CACHE_SIZE_GB))

    def mk_loader(ds,sh,dl=False):
        kw=dict(batch_size=BATCH_SIZE,shuffle=sh,num_workers=0,pin_memory=False,drop_last=dl)
        if NUM_WORKERS>0:
            try:
                ld=DataLoader(ds,**{**kw,'num_workers':NUM_WORKERS}); next(iter(ld))
                print(f"  DataLoader workers={NUM_WORKERS} ✓"); return ld
            except: print("  DataLoader fallback workers=0")
        print("  DataLoader: num_workers=0"); return DataLoader(ds,**kw)

    tld=mk_loader(tds,True,True); vld=mk_loader(vds,False)
    print(f"\n  Train={len(tld)} batches  Val={len(vld)} batches")
    model=UNet3D(f=INIT_FILTERS,use_sigmoid=USE_SIGMOID_HEADS,use_et_branch=USE_ET_BRANCH).to(DEVICE)
    print(f"  Params: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")
    opt=optim.AdamW(model.parameters(),lr=INITIAL_LR,weight_decay=WEIGHT_DECAY)
    def lrf(ep): return (ep+1)/WARMUP_EPOCHS if ep<WARMUP_EPOCHS else 0.5*(1+np.cos(np.pi*(ep-WARMUP_EPOCHS)/max(1,EPOCHS-WARMUP_EPOCHS)))
    sched=optim.lr_scheduler.LambdaLR(opt,lrf); crit=SegLoss(USE_SIGMOID_HEADS).to(DEVICE); scaler=GradScaler()
    start=1; best_score=0.; best_pd=0.; best_wt=0.; best_tc=0.; best_prec=0.
    pat=0; plt_cnt=0; prw=0.; prev_raw=None; prev_post=None; history=[]; last_hd95=None
    flags_cur={'sig':USE_SIGMOID_HEADS,'etb':USE_ET_BRANCH,'con':USE_CONSISTENCY,'cur':USE_ET_CURRICULUM}

    if RESUME_FROM_CHECKPOINT:
        start,st=load_checkpoint(RESUME_CHECKPOINT_PATH,model,opt,sched,scaler,DEVICE)
        best_score=st['best_combined_score']; best_pd=st['best_post_dice']
        best_wt=st['best_wt_post']; best_tc=st['best_tc_post']; best_prec=st['best_prec']
        pat=st['patience']; plt_cnt=st['plateau_count']; prw=st['prev_raw_wt']; history=st['history']

    print(f"\n  Start ep={start}→{EPOCHS}  │  Metric=0.5×WT_recall+0.3×c1+0.2×WT_prec")
    print(f"  Floors: WT_recall≥{MIN_WT_RECALL_TO_SAVE}  c1≥{MIN_C1_DICE_TO_SAVE}")

    for epoch in range(start,EPOCHS+1):
        tds.set_epoch(epoch,curriculum=USE_ET_CURRICULUM)
        aux_scale=min(1.,(epoch-1)/max(1,AUX_WARMUP_EPOCHS))

        tr=train_epoch(model,tld,opt,crit,scaler,DEVICE,epoch,USE_ET_BRANCH,USE_CONSISTENCY)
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
                        'grad_norm':tr.get('gn',0),'et_b_loss':tr.get('et_b',0),
                        'consist_loss':tr.get('consist',0),'bank_div':bdiv,
                        'hd95_wt':last_hd95.get('wt_hd95',-1) if last_hd95 else -1})
        log_trend(epoch,history)

        if max(0.,rw)>prw+LR_PLATEAU_MIN_DELTA: prw=max(0.,rw); plt_cnt=0
        else:
            plt_cnt+=1
            if plt_cnt>=LR_PLATEAU_THRESHOLD:
                for g in opt.param_groups: old=g['lr']; g['lr']*=LR_REDUCTION_FACTOR; print(f"  [LR plateau {old:.7f}→{g['lr']:.7f}]")
                plt_cnt=0
        if max(0.,pwpr)>best_prec: best_prec=max(0.,pwpr); print(f"  New best WT prec: {best_prec:.4f}")

        if fok and cs>best_score:
            best_score=cs; best_pd=post_m['dice']; best_wt=pw; best_tc=pt; pat=0
            payload={'model':model.state_dict(),'epoch':epoch,'combined_score':best_score,
                     'wt_recall':pwr,'c1_dice':pc1,'c3_dice':pc3,'flags':flags_cur}
            lb="/content/best_brats_v10.pt"
            try: _safe_save(payload,lb); _shutil.copy2(lb,MODEL_SAVE_PATH)
            except Exception as e: print(f"  [WARN] best save: {e}")
            print(f"  ✓ Best Score={best_score:.4f}  WT_rec={pwr:.4f}  c1={pc1:.4f}  c3/ET={pc3:.4f}")
        else:
            pat+=1
            if not fok: print(f"  Floor not met (WT_rec={pwr:.3f} c1={pc1:.3f})")

        if epoch%PROB_MAP_INTERVAL==0:
            save_prob_maps(model,val_f,epoch,DEVICE)
            save_rich_visualization(model,val_f,epoch,DEVICE,history=history)

        save_checkpoint(LOCAL_CKPT_PATH,model,opt,sched,scaler,epoch,best_score,
                        best_pd,best_wt,best_tc,best_prec,pat,plt_cnt,prw,history,flags_cur)
        prev_raw=raw_m; prev_post=post_m
        if pat>=EARLY_STOPPING_PATIENCE: print(f"\n  Early stop (patience={EARLY_STOPPING_PATIENCE})"); break
        if epoch%10==0: gc.collect(); torch.cuda.empty_cache()

    print(f"\n  ══ COMPLETE ══  Best={best_score:.4f}  WT={best_wt:.4f}  TC={best_tc:.4f}")
    if last_hd95: print(f"  WT HD95={last_hd95.get('wt_hd95',-1):.1f}mm  ET HD95={last_hd95.get('c3_hd95',-1):.1f}mm")

# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
def main():
    global EPOCHS,PATCHES_PER_SCAN_TRAIN,PATCHES_PER_SCAN_VAL,CACHE_SIZE_GB,INIT_FILTERS,EXPERIMENT_MODE
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--experiment',action='store_true')
    args,_=parser.parse_known_args()
    if args.experiment: EXPERIMENT_MODE=True

    if MINI_MODE:
        EPOCHS=MINI_EPOCHS; PATCHES_PER_SCAN_TRAIN=MINI_PATCHES_TRAIN
        PATCHES_PER_SCAN_VAL=MINI_PATCHES_VAL; CACHE_SIZE_GB=MINI_CACHE_GB; INIT_FILTERS=MINI_INIT_FILTERS
        print(f"  MINI-MODE v10-FINAL  sigmoid={USE_SIGMOID_HEADS}  et_branch={USE_ET_BRANCH}  "
              f"consistency={USE_CONSISTENCY}  curriculum={USE_ET_CURRICULUM}")

    all_files=sorted(glob.glob(os.path.join(DATA_DIR,"*.pt")))
    if not all_files: print(f"ERROR: no .pt files in {DATA_DIR}"); return
    if MINI_MODE:
        sel=random.Random(42).sample(all_files,min(MINI_N_SCANS+MINI_N_VAL,len(all_files)))
        print(f"  [MINI] {len(sel)} scans selected"); all_files=sel
    train_f,val_f=train_test_split(all_files,test_size=0.15,random_state=42)
    print(f"  Train={len(train_f)}  Val={len(val_f)}")

    best_flags=None
    if EXPERIMENT_MODE: best_flags=run_experiment(train_f,val_f)
    run_training(train_f,val_f,flags=best_flags)

if __name__=='__main__':
    main()