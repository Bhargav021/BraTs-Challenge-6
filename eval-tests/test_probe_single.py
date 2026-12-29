"""Verdicts of G3 (ablation), G4 (TTA), G5 (memorisation) as PROBE-PROTOCOL.md section 5 words them."""
import numpy as np

from src import probe_single as S
from src.metrics.paired import REGIONS


def _card(shift=None, n=30, seed=0, found=True):
    """Every region of every case is present; shift: {region: added global Dice}."""
    rng, shift = np.random.default_rng(seed), shift or {}
    base = rng.uniform(0.4, 0.6, n)
    noise = np.random.default_rng(seed + 1).normal(0, 0.01, (n, len(REGIONS))) if shift else np.zeros((n, len(REGIONS)))
    cases = {}
    for i in range(n):
        cases[f"c{i:02d}"] = {r: {k: base[i] + shift.get(r, 0) + noise[i, j] for k in ("f1_ckpt", "global_dice", "global_nsd")}
                              | {"lesions": [{"vox": 300, "detected": found}], "pred_any": True} for j, r in enumerate(REGIONS)}
    return {"cases": cases, "regions": {r: {"global_dice_mean": float(np.mean([c[r]["global_dice"] for c in cases.values()]))}
                                        for r in REGIONS}}


def test_ablation_change_is_measured_on_cases_that_have_the_class():
    a, b = _card(), _card({"ED": -0.2})
    for c in list(b["cases"])[:10]:
        for card in (a, b):
            card["cases"][c]["ED"]["lesions"] = [{"vox": 5, "detected": False}]       # speck only: not a case with ED
    d = S.dice_change(a, b, "ED")
    assert d["n"] == 20 and abs(d["diff"] + 0.2) < 0.01 and d["ci95"][1] < 0


def test_n2_needs_a_near_context_drop_larger_than_the_far_one():
    base = _card()
    assert S.n2_supported(base, _card({"ED": -0.2}), _card({"ED": -0.02}, seed=0))["supported"]
    assert not S.n2_supported(base, _card({"ED": -0.2}), _card({"ED": -0.2}))["supported"]      # same drop: not context
    assert not S.n2_supported(base, _card({"ED": 0.1}), _card({"ED": -0.1}))["supported"]       # no fall at +8


def test_tta_adoption_needs_a_gain_and_the_guardrails():
    base = _card()
    up = {r: 0.05 for r in REGIONS}
    assert S.adopt(base, _card(up))["adopt"]
    assert not S.adopt(base, _card())["adopt"]
    assert not S.adopt(base, _card({**up, "ET": 0.5, "WT": -0.05}))["adopt"]
    assert not S.adopt(base, _card(up, found=False))["adopt"]


def test_memorisation_needs_both_classes():
    ok = {"regions": {"CC": {"global_dice_mean": 0.95}, "ED": {"global_dice_mean": 0.91}}}
    assert S.memorised(ok) and not S.memorised({"regions": {**ok["regions"], "CC": {"global_dice_mean": 0.89}}})


def test_context_runs_are_scored_inside_the_same_box_only():
    gt, pred = np.zeros((40, 40, 40), np.uint8), np.full((40, 40, 40), 2, np.uint8)
    gt[15:20, 15:20, 15:20] = 4
    out = S.inside_box(pred, gt, 8)
    assert out[7:28, 7:28, 7:28].all() and out.sum() == 2 * 21 ** 3     # box 15..19 grown by 8 on each side
    assert (S.inside_box(pred, gt, 32) == pred).all() and pred.all()     # clipped at the volume edge, input untouched
