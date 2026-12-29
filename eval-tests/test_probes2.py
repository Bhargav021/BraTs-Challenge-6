"""Round 2 (PROBE-PROTOCOL-2.md): B naming loss inside the tumour, C cyst transplant, rare score, analysis of the 3 arms."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import Bratsv18 as B
from src import probe2_stats as P2
from src.data import cc_bank
from src.metrics.evaluate import checkpoint_score
from test_b0 import b0  # noqa: F401


def _case(n_cc=64, n=20):
    t = torch.zeros(1, n, n, n, dtype=torch.long)
    t[0, 2:14, 2:14, 2:14] = 2
    t[0].view(-1)[torch.nonzero(t[0].view(-1) == 2)[:n_cc, 0]] = 3
    torch.manual_seed(0)
    return torch.randn(1, 5, n, n, n, requires_grad=True), t


def test_naming_loss_is_the_mean_over_present_tissues_of_their_mean_conditional_ce():
    lg, t = _case()
    lp = F.log_softmax(lg[0, 1:], 0)
    want = torch.stack([-lp[k - 1][t[0] == k].mean() for k in (2, 3)]).mean()
    assert torch.allclose(B.naming_loss(lg, t), want)


def test_naming_loss_has_no_gradient_on_background_voxels_or_on_the_background_logit():
    lg, t = _case()
    B.naming_loss(lg, t).backward()
    assert lg.grad[:, 0].abs().max() == 0 and lg.grad[0][:, t[0] == 0].abs().max() == 0
    assert lg.grad[0, 3][t[0] == 3].abs().min() > 0


def test_naming_loss_weighs_tissues_and_patients_equally_whatever_their_size():
    lg, t = _case(64)
    big = torch.zeros_like(lg)
    big[:, 2] = 3                                             # calls everything NET with the same confidence
    a, b = B.naming_loss(big, _case(64)[1]), B.naming_loss(big, _case(640)[1])
    assert torch.allclose(a, b)
    both = B.naming_loss(torch.cat([lg, big]), torch.cat([t, _case(640)[1]]))
    assert torch.allclose(both, (B.naming_loss(lg, t) + b) / 2)


def test_naming_loss_ignores_specks_and_tumour_free_patches():
    lg, t = _case(B.PRESENCE_MIN_VOX)
    want = -F.log_softmax(lg[0, 1:], 0)[1][t[0] == 2].mean()
    assert torch.allclose(B.naming_loss(lg, t), want)
    zero = B.naming_loss(lg, torch.zeros_like(t))
    zero.backward()
    assert zero.item() == 0 and lg.grad is not None


def test_naming_switch_adds_exactly_the_term(b0, monkeypatch):  # noqa: F811
    lg, t = _case()
    loss = B.NnUNetLoss()
    off = loss._cls_loss_one_scale(lg, t)
    monkeypatch.setattr(B, "NAMING", True)
    assert torch.allclose(loss._cls_loss_one_scale(lg, t) - off, B.naming_loss(lg, t))


def _donor():
    m = torch.zeros(6, 6, 6, dtype=torch.bool)
    m[1:5, 1:5, 1:5] = True
    return {"id": "D", "mask": m, "contrast": torch.stack([torch.full((6, 6, 6), v) for v in (-1., 2., 0.5, -0.5)])}


def _patch(n=24):
    lab = torch.zeros(n, n, n, dtype=torch.long)
    lab[4:20, 4:20, 4:20] = 2
    lab[4:8, 4:8, 4:8] = 1
    img = torch.zeros(5, n, n, n)
    img[:4, lab > 0] = torch.tensor([1., 2., 3., 4.])[:, None]
    img[4] = 1
    return img, lab


def test_transplant_turns_only_net_into_cc_and_keeps_the_donor_contrast():
    img, lab = _patch()
    torch.manual_seed(1)
    i2, l2 = cc_bank.transplant(img, lab, _donor())
    new = l2 == 3
    assert new.sum() >= 32 and (lab[new] == 2).all() and torch.equal(l2[~new], lab[~new])
    assert torch.equal(i2[:, ~new], img[:, ~new]) and torch.equal(i2[4], img[4])
    core = -F.max_pool3d(-new[None, None].float(), 3, 1, 1)[0, 0] > 0      # not at the blended rim
    assert core.any() and torch.allclose(i2[:4, core], torch.tensor([0., 4., 3.5, 3.5])[:, None].expand(-1, int(core.sum())))
    assert not torch.equal(lab, l2) and (_patch()[1] == lab).all()          # input untouched


def test_transplant_leaves_a_patch_without_room_alone():
    img, lab = _patch()
    lab[lab == 2] = 0
    i2, l2 = cc_bank.transplant(img, lab, _donor())
    assert torch.equal(i2, img) and torch.equal(l2, lab)


def test_bank_holds_train_cysts_only_and_stores_contrast_to_net(tmp_path):
    img, lab = _patch()
    lab[10:16, 10:16, 10:16] = 3
    img[1, lab == 3] = 7.
    item = cc_bank.entry("X", img[:4], lab)
    assert item["mask"].sum() == 6 ** 3 and torch.allclose(item["contrast"][1][item["mask"]], torch.tensor(5.))
    lab[lab == 3] = 2
    assert cc_bank.entry("X", img[:4], lab) is None


def _card(rng, shift=0.0, wt=0.0, n=39):
    cases = {}
    for i in range(n):
        c = {}
        for r in ("ET", "NET", "CC", "ED", "TC", "WT"):
            v = float(rng.uniform(.3, .5)) + (shift if r in ("ET", "CC", "ED") else wt)
            c[r] = {k: v for k in ("f1_ckpt", "global_dice", "global_nsd")} | {"lesions": [{"vox": 100, "detected": True}], "pred_any": True}
        cases[f"c{i:02d}"] = c
    return {"cases": cases, "regions": {r: {"global_dice_mean": float(np.mean([c[r]["global_dice"] for c in cases.values()]))}
                                        for r in ("ET", "NET", "CC", "ED", "TC", "WT")}}


def _cards(b=0.0, wt=0.0, noise=0.003):
    out = {}
    for j, (r, (arm, _)) in enumerate(P2.RUNS.items()):
        s = {"C0": 0, "B": b, "T": b}[arm] + np.random.default_rng(j).normal(0, noise)
        out[r] = _card(np.random.default_rng(7), s, wt if arm != "C0" else 0.0)
    return out


def test_rare_score_is_the_checkpoint_score_of_et_cc_ed():
    m = {r: {k: i / 10 for k in ("f1_ckpt", "global_dice", "global_nsd")} for i, r in enumerate(("ET", "NET", "CC", "ED", "TC", "WT"))}
    from src.metrics.evaluate import rare_score
    assert rare_score(m) == pytest.approx(checkpoint_score({r: m[r] for r in ("ET", "CC", "ED")})) == pytest.approx(0.5 / 3)


def test_verdict_follows_the_protocol():
    assert P2.analyse(_cards(0.10))["B-C0"]["verdict"] == "PASS"
    assert P2.analyse(_cards(0.0))["B-C0"]["verdict"] == "FAIL"
    assert P2.analyse(_cards(0.10, wt=-0.02))["B-C0"]["verdict"] == "FAIL"      # guardrail
    res = P2.analyse(_cards(0.10))
    assert res["T-B"]["ci95"][0] < 0 < res["T-B"]["ci95"][1] and res["df"] == P2.PRIOR_DF + len(P2.RUNS) - 3


def test_invalid_or_missing_run_blocks_the_verdict():
    ok = {r: {"n_ok": 39, "n_total": 39, "status": "completed", "epochs": 12, "updates": 5280, "nonfinite": 0, "naming": arm != "C0",
              "cc_bank": arm == "T", "seed": s, "script_sha256": "a", "init_sha256": P2.INIT_SHA, "lr": 0.005, "flags": [0, 0, 0], "load_errors": 0} for r, (arm, s) in P2.RUNS.items()}
    assert P2.invalid(ok) == []
    r = next(k for k, (arm, _) in P2.RUNS.items() if arm == "T")
    for k, v in (("load_errors", 1), ("lr", 0.01), ("flags", [0, 0, 1]), ("init_sha256", "x"), ("nonfinite", 300)):
        assert P2.invalid({**ok, r: {**ok[r], k: v}}), k
    assert P2.invalid({**ok, r: {**ok[r], "cc_bank": False}}) and P2.invalid({k: v for k, v in ok.items() if k != r})


def _dump(d, sep, seed=0, cases=6):
    """Per-case feature files; margin of CC over NET is +sep/2 on CC voxels and -sep/2 on NET voxels, plus unit noise."""
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True)
    for i in range(cases):
        lab = np.repeat([1, 2, 3, 4], 50)
        lg = rng.normal(0, .7, (200, 5))
        for k in (1, 3, 4):
            lg[lab == k, k] += sep / 2
            lg[lab == 2, k] -= sep / 2
        np.savez(d / f"c{i}.npz", vox_label=lab, vox_logit=lg)


def test_naming_readout_separates_a_moved_cut_from_better_ranking(tmp_path):
    _dump(tmp_path / "a", 1.0)
    _dump(tmp_path / "b", 4.0)
    a, b = P2.naming_readout(tmp_path / "a"), P2.naming_readout(tmp_path / "b")
    assert b["CC"]["auc"] > a["CC"]["auc"] and b["CC"]["recall"] > a["CC"]["recall"]
    for f in (tmp_path / "a").glob("*.npz"):                       # shift the CC logit: recall moves, AUC does not
        z = dict(np.load(f))
        z["vox_logit"][:, 3] += 2
        np.savez(f, **z)
    s = P2.naming_readout(tmp_path / "a")
    assert s["CC"]["auc"] == pytest.approx(a["CC"]["auc"]) and s["CC"]["recall"] > a["CC"]["recall"]
    assert s["CC"]["net_kept"] < a["CC"]["net_kept"]
