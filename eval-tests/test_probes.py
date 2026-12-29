"""Probe switches of the b0 recipe (PROBE-PROTOCOL.md): S hard-negative sampling, L absent-class Dice, P presence head."""
import json
import math
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import Bratsv18 as B
from src.models.plain_unet import PlainUNet
from test_b0 import b0  # noqa: F401


def _blob_logits(k, n=16):
    """NET tumour (1000 voxels); a 64-voxel blob inside it is predicted as class k."""
    t = torch.zeros(1, n, n, n, dtype=torch.long)
    t[0, 2:12, 2:12, 2:12] = 2
    pred = t.clone()
    pred[0, 4:8, 4:8, 4:8] = k
    return F.one_hot(pred, 5).movedim(-1, 1).float() * 6, t


def test_absent_dice_off_is_the_b0_loss():
    lg, t = _blob_logits(3)
    p = F.softmax(lg, 1)[:, 1:]
    g = F.one_hot(t, 5).movedim(-1, 1)[:, 1:].float()
    want = 1 - ((2 * (p * g).sum((2, 3, 4)) + 1e-5) / (p.sum((2, 3, 4)) + g.sum((2, 3, 4)) + 1e-5)).mean()
    assert torch.allclose(B.soft_dice_loss(lg, t), want, atol=1e-6)


def test_absent_dice_equals_p_over_p_plus_tumour_and_leaves_present_classes_alone():
    lg, t = _blob_logits(3)
    p = F.softmax(lg, 1)[:, 1:].sum((2, 3, 4))[0]            # ET, NET, CC, ED mass
    T = float((t > 0).sum())
    inter = F.softmax(lg, 1)[0, 2][t[0] == 2].sum()
    net = 1 - (2 * inter + 1e-5) / (p[1] + T + 1e-5)
    want = (net + sum(p[i] / (p[i] + T) for i in (0, 2, 3))) / 4
    assert torch.allclose(B.soft_dice_loss(lg, t, absent_dice=True), want, atol=1e-5)


def test_absent_dice_gives_a_hallucinated_class_a_real_gradient():
    g = {}
    for on in (False, True):
        lg, t = _blob_logits(3)
        lg.requires_grad_()
        net_only = B.soft_dice_loss(lg, t, absent_dice=on)
        net_only.backward()
        g[on] = lg.grad[0, 3, 4:8, 4:8, 4:8].sum().item()
    assert g[True] > 0 and g[True] > 1.5 * abs(g[False])      # pushes the absent class down


def test_absent_dice_is_finite_without_tumour():
    t = torch.zeros(1, 8, 8, 8, dtype=torch.long)
    lg = torch.zeros(1, 5, 8, 8, 8, requires_grad=True)
    B.soft_dice_loss(lg, t, absent_dice=True).backward()
    assert torch.isfinite(lg.grad).all()


def test_nnunet_loss_reads_the_absent_switch(b0, monkeypatch):  # noqa: F811
    lg, t = _blob_logits(3)
    wt = torch.zeros(1, 1, 16, 16, 16)
    off = b0.SegLoss()((wt, [lg]), t)
    monkeypatch.setattr(b0, "ABSENT_DICE", True)
    on = b0.SegLoss()((wt, [lg]), t)
    assert torch.allclose(on - off, B.soft_dice_loss(lg, t, absent_dice=True) - B.soft_dice_loss(lg, t), atol=1e-6)


def test_presence_target_ignores_specks():
    t = torch.zeros(2, 8, 8, 8, dtype=torch.long)
    t[0, 0, 0, :8] = 3                                        # 8 CC voxels: a speck
    t[0, 1:3] = 1
    t[1, 0, :2, :6] = 4                                       # 12 ED voxels
    assert B.presence_target(t).tolist() == [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]   # ET, CC, ED


def test_presence_head_is_opt_in_and_does_not_change_segmentation():
    x = torch.randn(1, 4, 32, 32, 32)
    torch.manual_seed(0)
    a = PlainUNet(4, 4, (32, 32, 32))
    b = PlainUNet(4, 4, (32, 32, 32), presence=True)
    miss, unexp = b.load_state_dict(a.state_dict(), strict=False)
    assert sorted(miss) == ["pres.bias", "pres.weight"] and not unexp
    assert a.train()(x)[1] == {} and b.train()(x)[1]["presence"].shape == (1, 3)
    assert torch.equal(a.eval()(x)[1], b.eval()(x)[1])
    assert torch.allclose(b.presence(x), b.train()(x)[1]["presence"], atol=1e-6)


def test_centre_patch_is_centred_on_the_mask_and_clamped():
    img = torch.arange(20 ** 3).float().view(1, 20, 20, 20)
    m = torch.zeros(20, 20, 20, dtype=torch.bool)
    m[10, 10, 10] = True
    assert torch.equal(B.centre_patch(img, m, (8, 8, 8)), img[:, 6:14, 6:14, 6:14])
    m[:] = False
    m[0, 0, 19] = True
    assert torch.equal(B.centre_patch(img, m, (8, 8, 8)), img[:, :8, :8, 12:])
    assert B.centre_patch(img[:, :5], m[:5], (8, 8, 8)).shape == (1, 8, 8, 8)     # smaller than the patch: padded


def test_hard_cases_are_drawn_more_often_within_the_same_epoch_length():
    s = B._ShardSampler(10, 4, 0, 1, seed=1, weights=[3.0 if i < 2 else 1.0 for i in range(10)])
    n = np.zeros(10)
    for ep in range(400):
        s.set_epoch(ep)
        idx = list(s)
        assert len(idx) == len(s) == 40
        n += np.bincount([i // 4 for i in idx], minlength=10)
    share = n[:2].sum() / n.sum()
    assert abs(share - 6 / 14) < 0.02


def test_sampler_without_weights_is_unchanged():
    s = B._ShardSampler(6, 2, 0, 1)
    g = torch.Generator().manual_seed(3)
    s.set_epoch(3)
    assert list(s) == torch.randperm(12, generator=g).tolist()


def test_hard_weights_come_from_the_train_list(tmp_path):
    f = tmp_path / "h.json"
    f.write_text(json.dumps({"hard_cases": {"BraTS-PED-00002-000": ["CC"]}}))
    files = ["/x/BraTS-PED-00001-000.pt", "/x/BraTS-PED-00002-000.pt"]
    assert B.hard_case_weights(files, str(f), 3.0) == [1.0, 3.0]
    f.write_text(json.dumps({"hard_cases": {"BraTS-PED-09999-000": ["CC"]}}))
    with pytest.raises(ValueError, match="not in the train split"):       # a val id here would be leakage
        B.hard_case_weights(files, str(f), 3.0)


def test_init_from_loads_weights_only_and_requires_a_match(tmp_path, b0, monkeypatch):  # noqa: F811
    monkeypatch.setattr(B, "PATCH_SIZE", (32, 32, 32))
    monkeypatch.setattr(B, "IN_CHANNELS", 4)
    monkeypatch.setattr(B, "CACHE_VERSION", "v2")
    src = B.build_model(f=4)
    ck = tmp_path / "ep095.pt"
    torch.save({"model": src.state_dict(), "epoch": 95, "flags": {"recipe": "b0", "input": B.input_spec()}}, ck)
    monkeypatch.setattr(B, "PRESENCE_HEAD", True)
    m = B.build_model(f=4)
    B.init_from(m, str(ck))
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in src.state_dict().items())
    bad = {k: v for k, v in src.state_dict().items() if k != "wt_head.bias"}
    torch.save({"model": bad, "flags": {"recipe": "b0", "input": B.input_spec()}}, ck)
    with pytest.raises(RuntimeError, match="wt_head.bias"):
        B.init_from(m, str(ck))


def test_seed_everything_differs_by_rank_and_repeats():
    def draw(seed, rank):
        B.seed_everything(seed, rank)
        return random.random(), torch.rand(1).item(), float(np.random.rand())
    assert draw(5, 0) == draw(5, 0) != draw(5, 1)
    assert draw(5, 0) != draw(6, 0)


# ── inference probes (G3, G4) ────────────────────────────────────────────────────────────────────────────────────
class _Lin(torch.nn.Module):
    """Voxel-wise model whose class 2 logit depends on the position along one axis: not flip-equivariant."""
    def forward(self, x):
        n = x.shape[2]
        ramp = torch.linspace(-3, 3, n).view(1, 1, n, 1, 1)
        cls = torch.zeros(x.shape[0], 5, *x.shape[2:])
        cls[:, 2] = (x[:, 0:1] * ramp)[:, 0]
        return x[:, :1] * 0, cls


def test_mirror_tta_averages_the_softmax_of_all_eight_flips():
    from src.infer import MirrorTTA
    x = torch.randn(1, 4, 6, 6, 6)
    m = _Lin()
    got = F.softmax(MirrorTTA(m)(x)[1], 1)
    want = 0
    for dims in ((), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)):
        want = want + F.softmax(m(torch.flip(x, dims))[1], 1).flip(dims) / 8
    assert torch.allclose(got, want, atol=1e-5)


def test_ablate_modality_sets_it_to_the_in_head_mean():
    from src.infer import ablate
    img = torch.randn(4, 10, 10, 10)
    head = torch.zeros(10, 10, 10, dtype=torch.bool)
    head[2:8, 2:8, 2:8] = True
    out = ablate(img, torch.zeros(10, 10, 10), head, "t2f")            # MODS order: t1c, t1n, t2f, t2w
    assert torch.allclose(out[2][head], img[2][head].mean().expand(216))
    assert torch.equal(out[2][~head], img[2][~head]) and torch.equal(out[[0, 1, 3]], img[[0, 1, 3]])


def test_ablate_context_keeps_the_grown_tumour_box():
    from src.infer import ablate
    img = torch.randn(4, 20, 20, 20)
    lbl = torch.zeros(20, 20, 20, dtype=torch.long)
    lbl[9:11, 9:11, 9:11] = 2
    head = torch.ones(20, 20, 20, dtype=torch.bool)
    out = ablate(img, lbl, head, "ctx3")
    keep = torch.zeros_like(head)
    keep[6:14, 6:14, 6:14] = True
    assert torch.equal(out[:, keep], img[:, keep])
    assert torch.allclose(out[1][~keep], img[1].mean().expand(int((~keep).sum())), atol=1e-5)
    with pytest.raises(ValueError):
        ablate(img, lbl, head, "nope")


def test_no_aug_returns_the_plain_crop(monkeypatch):
    monkeypatch.setattr(B, "NO_AUG", True)
    x, y = torch.randn(1, 5, 8, 8, 8), torch.randint(0, 5, (1, 8, 8, 8))
    a, b = B.train_batch_aug(x, y)
    assert torch.equal(a, x[:, :-1]) and torch.equal(b, y)             # head mask dropped, nothing else
    ds = B.CacheV2Dataset.__new__(B.CacheV2Dataset)
    ds.no_aug = True
    assert ds._aug(x[0], y[0])[0] is not None and torch.equal(ds._aug(x[0], y[0])[0], x[0])


# ── G1/G2 feature dump ───────────────────────────────────────────────────────────────────────────────────────────
def test_case_features_follow_the_input_contract(b0, monkeypatch):  # noqa: F811
    from src.probe_features import case_features
    monkeypatch.setattr(B, "PATCH_SIZE", (32, 32, 32))
    torch.manual_seed(0)
    m = PlainUNet(4, 4, (32, 32, 32)).eval()
    img = torch.randn(4, 40, 36, 34)
    gt = np.zeros((40, 36, 34), np.uint8)
    gt[10:20, 10:20, 10:20] = 2
    gt[12:16, 12:16, 12:16] = 3
    gt[30, 30, 30:33] = 4                                     # speck: not present
    pred = np.where(gt == 3, 2, gt)
    f = case_features(m, img, gt, pred, torch.device("cpu"), per_class=20)
    assert f["pooled"].shape == (32,) and f["present"].tolist() == [0, 1, 0]      # 4 stages at 32^3: 4, 8, 16, 32
    assert f["gt_vox"].tolist()[2:] == [936, 64, 3] and f["pred_vox"].tolist()[3] == 0
    lab = f["vox_label"]
    assert (lab == 2).sum() == 20 and (lab == 3).sum() == 20 and set(lab) <= {2, 3, 4}
    assert f["vox_raw"].shape == (len(lab), 12) and f["vox_dec2"].shape == (len(lab), 4)
    # raw intensities belong to voxels of their label: recompute through the same patch
    patch = B.centre_patch(img, torch.from_numpy(pred > 0), B.PATCH_SIZE)
    lp = B.centre_patch(torch.from_numpy(gt)[None].float(), torch.from_numpy(pred > 0), B.PATCH_SIZE)[0]
    vals = patch[0][lp == 3].numpy().astype(np.float16)
    assert np.isin(f["vox_raw"][lab == 3, 0], vals).all()


def test_weighted_sampler_changes_only_the_case_shares():
    even = B._ShardSampler(10, 4, 0, 1, weights=[1.0] * 10)
    assert np.bincount([i // 4 for i in even], minlength=10).tolist() == [4] * 10     # equal weights: B0's exact 4 per case
    s = B._ShardSampler(10, 4, 0, 1, weights=[3.0] * 2 + [1.0] * 8)
    s.set_epoch(5)
    n = np.bincount([i // 4 for i in s], minlength=10)
    want = 40 * np.array([3] * 2 + [1] * 8) / 14
    assert (np.abs(n - want) < 1).all() and n.sum() == 40     # within one patch of the target: no extra count noise
