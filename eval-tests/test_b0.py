"""B0 baseline (recipe b0, D-014): plain nnU-Net + nnU-Net recipe inside Bratsv18, on CPU."""
import math
import random

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import Bratsv18 as B
from test_bratsv18 import REPO_ROOT
from src.models.plain_unet import PlainUNet


@pytest.fixture
def b0(monkeypatch):
    """Recipe b0 for one test; every global apply_recipe sets is restored afterwards."""
    for k in ("RECIPE", *B.B0_RECIPE):
        monkeypatch.setattr(B, k, getattr(B, k))
    B.apply_recipe("b0")
    return B


# ── model ────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_plain_unet_matches_nnunet_brats_plan():
    m = PlainUNet(in_ch=4, f=32, patch=(128, 128, 128))
    assert [s[0][0].out_channels for s in m.enc] == [32, 64, 128, 256, 320, 320]
    assert [s[0][0].stride[0] for s in m.enc] == [1, 2, 2, 2, 2, 2]
    blocks = [b for b in m.modules() if isinstance(b, nn.Sequential) and len(b) == 3 and isinstance(b[0], nn.Conv3d)]
    assert len(blocks) == 2 * 6 + 2 * 5                       # 2 conv blocks per encoder and per decoder stage
    assert all(isinstance(b[1], nn.InstanceNorm3d) and b[1].affine and isinstance(b[2], nn.LeakyReLU)
               and b[2].negative_slope == 0.01 for b in blocks)
    assert not any(isinstance(x, (nn.GroupNorm, nn.ReLU)) for x in m.modules())
    assert len(m.up) == 5 and all(isinstance(u, nn.ConvTranspose3d) and u.stride == (2, 2, 2) for u in m.up)
    assert len(m.seg) == 4                                    # full, /2, /4, /8: nnU-Net gives the /16 output weight 0


def test_plain_unet_output_contract():
    m = PlainUNet(in_ch=4, f=4, patch=(32, 32, 32), grad_idx=(1,))
    assert m.enc[0][0][0].in_channels == 5                    # grad-magnitude channel appended in the stem
    x = torch.randn(2, 4, 32, 32, 32)
    (wt, cls), aux = m.train()(x)
    assert aux == {} and wt.shape == (2, 1, 32, 32, 32)
    assert [tuple(c.shape) for c in cls] == [(2, 5, 32, 32, 32), (2, 5, 16, 16, 16)]
    wt, cls = m.eval()(x)
    assert wt.shape == (2, 1, 32, 32, 32) and cls.shape == (2, 5, 32, 32, 32)
    assert m.d1 is m.dec[-1]                                  # the embedding audit hooks d1


def test_build_model_follows_recipe(b0, monkeypatch):
    monkeypatch.setattr(B, "PATCH_SIZE", (32, 32, 32))
    m = B.build_model(f=4)
    assert isinstance(m, PlainUNet) and m.use_sigmoid and m.proto.bank.diversity() == 0.0
    assert m.et_branch is None and m.cascade_head is None
    monkeypatch.setattr(B, "RECIPE", "v18")
    assert isinstance(B.build_model(f=8), B.UNet3D)


def test_act_max_headroom_at_init_and_detects_blowup():
    torch.manual_seed(0)
    m = PlainUNet(in_ch=4, f=8, patch=(64, 64, 64))
    x = torch.randn(1, 4, 64, 64, 64)
    a = B.act_max(m, x)
    assert 0 < a < 65504 / 64 and m.training                 # training mode restored
    with torch.no_grad():
        m.enc[0][0][0].weight.mul_(1e5)
    assert B.act_max(m, x) > 1e5


# ── loss ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _logits(lbl, scale=30.0):
    return F.one_hot(lbl, 5).permute(0, 4, 1, 2, 3).float() * scale


def test_soft_dice_is_nnunet_per_sample_foreground_mean():
    t = torch.tensor([[[[B.NET_LABEL, B.ET_LABEL]]]])          # (1, 1, 1, 2): one NET voxel, one ET voxel
    pred = torch.tensor([[[[B.NET_LABEL, B.NET_LABEL]]]])
    # ET 0, NET 2/3, CC and ED absent in both = 1; background excluded: loss = 1 - (0 + 2/3 + 1 + 1) / 4
    assert math.isclose(B.soft_dice_loss(_logits(pred), t).item(), 1 / 3, abs_tol=1e-4)


def test_deep_supervision_weights_and_nearest_targets(b0):
    torch.manual_seed(0)
    t = torch.randint(0, 5, (1, 8, 8, 8))
    l0, l1 = torch.randn(1, 5, 8, 8, 8), torch.randn(1, 5, 4, 4, 4)
    crit = B.SegLoss()
    assert isinstance(crit.reg, B.NnUNetLoss)

    def one(lg, tt):
        return F.cross_entropy(lg, tt) + B.soft_dice_loss(lg, tt)

    want = (one(l0, t) + 0.5 * one(l1, t[:, 1::2, 1::2, 1::2])) / 1.5   # nearest-exact keeps voxel 2i+1
    wt = torch.randn(1, 1, 8, 8, 8)
    assert torch.allclose(crit((wt, [l0, l1]), t), want, atol=1e-6)    # b0: WT loss weight 0


def test_poly_lr():
    assert B.poly_lr(0, 100) == 1.0
    assert math.isclose(B.poly_lr(50, 100), 0.5 ** 0.9)
    assert B.poly_lr(100, 100) == 0.0 and B.poly_lr(130, 100) == 0.0


# ── data ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_nnunet_sampler_draws_present_classes_uniformly(b0, monkeypatch):
    monkeypatch.setattr(B, "FG_OVERSAMPLE_FRACTION", 1.0)
    random.seed(0)
    torch.manual_seed(0)
    lbl = torch.zeros(48, 48, 48, dtype=torch.long)
    for k, (z, y, x) in zip((1, 2, 3, 4), ((4, 4, 4), (4, 40, 40), (40, 4, 40), (40, 40, 4))):
        lbl[z:z + 4, y:y + 4, x:x + 4] = k                    # one small blob per class, far apart
    ds = B.ImprovedBraTSDataset([], (8, 8, 8), num_workers=0)
    monkeypatch.setattr(B, "RECIPE", "v18")                   # what a spawn DataLoader worker sees: a fresh module import
    monkeypatch.setattr(B, "FG_OVERSAMPLE_FRACTION", 0.67)
    hits = [0] * 5
    for _ in range(400):
        _, lp = ds._sample(torch.zeros(1, 48, 48, 48), lbl)
        hits[int(lp.max())] += 1
    assert hits[0] == 0 and all(60 < h < 140 for h in hits[1:]), hits   # ED included; recipe captured at construction



def test_sampler_keeps_class_locations_per_case(b0, monkeypatch):
    """nnU-Net samples class voxel locations once per case (max(10000, 1%) per class), not per patch."""
    monkeypatch.setattr(B, "FG_OVERSAMPLE_FRACTION", 1.0)
    lbl = torch.zeros(48, 48, 48, dtype=torch.uint8)
    lbl[:24] = 2                                              # 55,296 NET voxels: capped at 10,000
    lbl[40:44, 40:44, 40:44] = 3                              # 64 CC voxels: all kept
    ds = B.ImprovedBraTSDataset([], (8, 8, 8), num_workers=0)
    img = torch.zeros(1, 48, 48, 48)
    ds._sample(img, lbl, key="a")
    assert sorted(ds.locs["a"]) == [2, 3] and len(ds.locs["a"][2]) == 10000 and len(ds.locs["a"][3]) == 64
    ds.locs["a"] = {3: ds.locs["a"][3]}                       # a later draw for case "a" reads the kept locations
    assert all((ds._sample(img, lbl, key="a")[1] == 3).any() for _ in range(20))


def test_b0_train_patch_carries_head_mask_for_gpu_intensity_aug(b0, v2_cache, monkeypatch):
    from test_bratsv18_v2 import v2on
    v2on(B, monkeypatch, v2_cache)
    p = str(v2_cache["base"] / f"{v2_cache['train_ids'][0]}.pt")
    x, y = B.CacheV2Dataset([p], (32, 32, 32), 2, True, 0.5)[0]
    assert x.shape[0] == B.IN_CHANNELS + 1 and x.dtype == torch.float32 and y.dtype == torch.long
    m = x[-1] > 0.5
    assert set(x[-1].unique().tolist()) <= {0.0, 1.0} and m.any()
    monkeypatch.setattr(B, "BATCH_INTENSITY_AUG", B.IntensityAugmentation(1.0))   # every transform fires
    out = B.batch_intensity_aug(x[None])
    assert out.shape == (1, B.IN_CHANNELS, 32, 32, 32)
    assert torch.equal(out[0][:, ~m], x[:-1][:, ~m]) and not torch.equal(out[0][:, m], x[:-1][:, m])
    ds = B.CacheV2Dataset([p], (32, 32, 32), 2, True, 0.5)
    monkeypatch.setattr(ds, "_load_raw", lambda path: None)  # failed read: fallback patch must still collate with real ones
    assert ds[0][0].shape[0] == B.IN_CHANNELS + 1


def test_b0_refuses_cache_v1():
    """b0 moves intensity aug to the GPU and needs the cache v2 head mask; a v1 batch would lose a channel."""
    with pytest.raises(ValueError, match="cache v2"):
        B._apply_cli_config(B.parse_args(["--recipe", "b0", "--cache", "v1", "--data-dir", "/x"]))

def test_affine_aug_identity_and_exact_rotation():
    torch.manual_seed(0)
    x, y = torch.randn(1, 2, 8, 8, 8), torch.randint(0, 5, (1, 8, 8, 8))
    xo, yo = B.affine_aug(x, y, p_rot=0.0, p_scale=0.0)
    assert xo is x and yo is y
    r90 = torch.tensor([[[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]])
    xw, yw = B._warp(x, y, r90)
    assert yw.dtype == torch.long
    assert any(torch.allclose(xw, torch.rot90(x, k, (a, b)), atol=1e-5) and torch.equal(yw, torch.rot90(y, k, (a - 1, b - 1)))
               for k in (1, -1) for a, b in ((2, 3), (3, 4), (2, 4)))


# ── post-processing and monitors ─────────────────────────────────────────────────────────────────────────────────
def test_postprocess_merges_small_subclass_specks(b0, monkeypatch):
    lbl = torch.zeros(1, 24, 24, 24, dtype=torch.long)
    lbl[0, 4:16, 4:16, 4:16] = B.NET_LABEL
    lbl[0, 5:7, 5:7, 5:7] = B.ET_LABEL                        # 8-voxel ET speck inside NET -> NET
    lbl[0, 9:14, 9:14, 9:14] = B.ET_LABEL                     # 125-voxel ET lesion -> kept (D-019 ET threshold 100)
    lbl[0, 16:18, 4:6, 4:6] = B.ED_LABEL                      # 8-voxel ED speck on the NET border -> NET
    probs = F.one_hot(lbl, 5).permute(0, 4, 1, 2, 3).float()
    want = lbl.clone()
    want[0, 5:7, 5:7, 5:7] = B.NET_LABEL
    want[0, 16:18, 4:6, 4:6] = B.NET_LABEL
    assert torch.equal(B.postprocess(probs, already_probs=True)[0], want)
    monkeypatch.setattr(B, "RECIPE", "v18")
    assert torch.equal(B.postprocess(probs, already_probs=True)[0], lbl)   # v18 output unchanged


def test_postprocess_labels_net_rule_and_class_volume_rule():
    """D-019 rule branches: NET specks take their neighbour label; a class under its volume threshold is relabelled
    whole (neighbour label, else the fallback: ET/CC -> NET, ED -> background); defaults change nothing here."""
    import numpy as np
    a = np.zeros((24, 24, 24), np.int64)
    a[4:16, 4:16, 4:16] = B.CC_LABEL
    a[6:8, 6:8, 6:8] = B.NET_LABEL                            # 8-voxel NET speck inside CC
    a[18:21, 18:21, 18:21] = B.CC_LABEL                       # 27-voxel CC island, no tumour neighbour
    assert np.array_equal(B.postprocess_labels(a, {2: 0}, {}), a)
    net = B.postprocess_labels(a, {2: 11}, {})
    assert (net[6:8, 6:8, 6:8] == B.CC_LABEL).all() and (net == B.NET_LABEL).sum() == 0
    vol = B.postprocess_labels(a, {}, {3: 5000})              # CC total 1728 - 8 + 27 < 5000: all CC goes
    assert (vol == B.CC_LABEL).sum() == 0
    assert (vol[6:8, 6:8, 6:8] == B.NET_LABEL).all()          # the NET speck stays NET
    assert (vol[4:16, 4:16, 4:16] == B.NET_LABEL).all()       # CC block touching NET takes NET
    assert (vol[18:21, 18:21, 18:21] == B.NET_LABEL).all()    # island: fallback CC -> NET
    ed = np.zeros_like(a); ed[2:5, 2:5, 2:5] = B.ED_LABEL
    assert (B.postprocess_labels(ed, {}, {4: 100}) == 0).all()  # isolated ED under its volume: background
    assert np.array_equal(B.postprocess_labels(a, {}, {3: 1000}), a)   # CC total above the threshold: unchanged
    assert np.array_equal(B.postprocess_labels(a, {2: 8}, {}), a)       # size == threshold: kept (rule is < t)
    assert (B.postprocess_labels(a, {2: 9}, {})[6:8, 6:8, 6:8] == B.CC_LABEL).all()
    total = int((a == B.CC_LABEL).sum())
    assert np.array_equal(B.postprocess_labels(a, {}, {3: total}), a)   # total == threshold: kept
    et = np.zeros_like(a); et[2:4, 2:4, 2:4] = B.ET_LABEL                # isolated ET: comp rule leaves it (WT filter's job)
    assert np.array_equal(B.postprocess_labels(et, {1: 50}, {}), et)
    assert (B.postprocess_labels(et, {}, {1: 50}) == B.NET_LABEL).sum() == 8   # volume rule: ET -> NET fallback


def test_pp_tune_apply_rule_wt_filter_then_labels():
    import numpy as np
    from src.pp_tune import apply_rule
    a = np.zeros((24, 24, 24), np.int64)
    a[4:12, 4:12, 4:12] = B.NET_LABEL
    a[5:7, 5:7, 5:7] = B.ED_LABEL                              # 8-voxel ED inside NET
    a[20:22, 20:22, 20:22] = B.ED_LABEL                        # 8-voxel ED island
    rule = {"wt": 9, "comp": {4: 9}, "vol": {}}
    out = apply_rule(a, rule)
    assert (out[20:22, 20:22, 20:22] == 0).all()               # island under the WT filter: deleted
    assert (out[5:7, 5:7, 5:7] == B.NET_LABEL).all()           # ED speck takes its neighbour label
    assert np.array_equal(apply_rule(a, {"wt": 0, "comp": {}, "vol": {}}), a)   # empty rule: unchanged


def test_confusion_rows_are_ground_truth():
    c = B.confusion_counts(torch.tensor([0, 1, 2, 2]), torch.tensor([1, 1, 2, 3]))
    assert c.shape == (5, 5) and c.sum() == 4
    assert (c[1, 0], c[1, 1], c[2, 2], c[3, 2]) == (1, 1, 1, 1)


def test_fail_fast_on_skip_rate():
    B.check_skip_rate(1, 4)                                   # one NaN in a tiny epoch is not a trend
    B.check_skip_rate(22, 440)
    with pytest.raises(RuntimeError, match="non-finite"):
        B.check_skip_rate(23, 440)                            # A0 ep20 had 145 of 440


# ── recipe plumbing ──────────────────────────────────────────────────────────────────────────────────────────────
def test_resume_refuses_other_recipe(b0):
    with pytest.raises(ValueError, match="recipe"):
        B._check_resume_spec({"input": B.input_spec()})      # no recipe key = a v18 checkpoint
    B._check_resume_spec({"input": B.input_spec(), "recipe": "b0"})


def test_apply_recipe_rejects_unknown():
    with pytest.raises(ValueError, match="recipe"):
        B.apply_recipe("b1")


def test_b0_recipe_values(b0):
    assert (B.RECIPE, B.INITIAL_LR, B.GRAD_CLIP, B.FG_OVERSAMPLE_FRACTION) == ("b0", 1e-2, 12.0, 0.5)
    assert B.WT_LOSS_WEIGHT == 0.0 and B.WT_CONDITIONAL_GATING is False   # pure nnU-Net: WT head untrained, no gate


@pytest.mark.parametrize("cfg,eff", [("b0.yaml", 2), ("b0_kaggle.yaml", 1), ("b0_smoke_kaggle.yaml", 1)])   # Kaggle: x 2 ranks = 2
def test_b0_configs(cfg, eff):
    a = B.parse_args(["--config", str(REPO_ROOT / "configs" / cfg)])
    assert a.recipe == "b0" and a.cache == "v2" and a.batch_size * a.accum_steps == eff and a.no_early_stopping


def test_startup_self_check_passes_under_b0(b0):
    B.run_alignment_self_check()      # main() runs it before training unless --skip-alignment-check (Kaggle smoke 2026-12-21)
