"""Factorial analysis of the F probes (PROBE-PROTOCOL.md section 5)."""
import copy
import json

import numpy as np
import pytest

from src import probe_stats as P

REG = P.REGIONS


def _case(rng, base, bump=0.0, halluc=False):
    c = {}
    for r in REG:
        v = float(np.clip(base + bump + rng.normal(0, 0.02), 0, 1))
        c[r] = {"f1_ckpt": v, "global_dice": v, "global_nsd": v, "n_fp": int(halluc), "pred_any": True,
                "lesions": [{"vox": 500, "detected": True}]}
    return c


def _runs(effect, seed=0, n=39, run_sd=0.0):
    """effect: {factor index: score shift}. Cases share their difficulty across runs."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.7, n)
    out = {}
    for run, bits in P.DESIGN.items():
        shift = sum(e for i, e in effect.items() if bits[i]) + rng.normal(0, run_sd)
        out[run] = {"cases": {f"c{i:02d}": _case(rng, base[i], shift) for i in range(n)}}
    return out


def test_design_is_the_full_factorial_blocked_by_the_three_way_interaction():
    assert sorted(P.DESIGN.values()) == sorted((s, l, p) for s in (0, 1) for l in (0, 1) for p in (0, 1))
    for block in P.BLOCKS.values():
        assert len({sum(P.DESIGN[r]) % 2 for r in block}) == 1
        for f in range(3):
            assert sum(P.DESIGN[r][f] for r in block) == 2      # each main effect is balanced inside a block


def test_main_effect_recovers_a_planted_shift_and_leaves_the_others_at_zero():
    e = P.effects(_runs({1: 0.06}), n_boot=300)
    assert abs(e["L"]["effect"] - 0.06) < 0.01 and e["L"]["p_holm"] < 0.05
    assert abs(e["S"]["effect"]) < 0.01 and abs(e["P"]["effect"]) < 0.01


def test_total_error_adds_case_and_training_variance():
    e = P.effects(_runs({}, run_sd=0.02), n_boot=300)
    for f in "SLP":
        assert e[f]["se"] == pytest.approx(np.hypot(e[f]["se_case"], e["se_train"]))
    assert e["se_train"] > 0


def test_false_positive_rate_with_training_noise_is_controlled():
    hits = sum(min(P.effects(_runs({}, seed=s, run_sd=0.0074), n_boot=60)[f]["p_holm"] for f in "SLP") < 0.05 for s in range(60))
    assert hits <= 6                                            # family-wise 5% of 60 is 3; 6 is the 95% binomial bound


def test_holm():
    assert P.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_presence_counts_use_the_ten_voxel_rule():
    cell = lambda vox, pred, det=False: {"lesions": [{"vox": v, "detected": det} for v in vox], "pred_any": pred}  # noqa: E731
    cases = {"halluc": {r: cell([], True) for r in REG}, "missed": {r: cell([300], False) for r in REG},
             "found": {r: cell([300, 4], True, True) for r in REG}, "speck_only": {r: cell([4], True) for r in REG}}
    m = P.mechanism({"cases": cases})
    assert m == {"hallucinated": 3, "missed": 3, "lesions_found": 3, "lesions_total": 6}


@pytest.mark.parametrize("eff,p,hal,mis,found,wt,want", [
    (0.05, 0.01, -3, -1, 0, 0.0, "CONFIRMED"), (0.012, 0.4, -2, 0, 0, 0.0, "PROMISING"),
    (0.012, 0.4, 2, 0, 0, 0.0, "DROP"), (0.05, 0.01, -3, 0, 0, -0.02, "DROP"), (0.05, 0.01, -3, 0, -5, 0.0, "DROP"),
    (0.05, 0.01, 0, 0, 0, 0.0, "DROP"), (0.004, 0.6, -2, 0, 0, 0.0, "DROP"), (-0.05, 0.01, -3, 0, 0, 0.0, "DROP")])
def test_verdict_table(eff, p, hal, mis, found, wt, want):
    assert P.verdict(eff, p, hal, mis, found, 60, wt, 0.0) == want


def test_validity_gate_rejects_unequal_or_incomplete_runs():
    ok = {r: {"n_ok": 39, "n_total": 39, "script_sha256": "a", "init_sha256": "i", "epochs": 12, "updates": 5280, "nonfinite": 0,
              "status": "completed", "flags": list(b), "seed": P.SEEDS[r]} for r, b in P.DESIGN.items()}
    assert P.invalid(ok) == []
    for k, v in (("n_ok", 38), ("script_sha256", "b"), ("updates", 5279 - 440), ("nonfinite", 400), ("status", "failed"),
                 ("flags", [1, 1, 1]), ("seed", 1)):
        bad = copy.deepcopy(ok)
        bad["F1"][k] = v
        assert P.invalid(bad), k
    del ok["F8"]
    assert P.invalid(ok)


def test_refuses_an_edited_protocol(tmp_path):
    doc, sha = tmp_path / "p.md", tmp_path / "p.sha256"
    doc.write_text("rules\n\n## 8. Amendments\n\nNone.\n")
    sha.write_text(P.protocol_hash(doc))
    P.check_protocol(doc, sha)
    doc.write_text("rules\n\n## 8. Amendments\n\n- a logged fix\n")
    P.check_protocol(doc, sha)                                  # the amendment log may grow
    doc.write_text("other rules\n\n## 8. Amendments\n\nNone.\n")
    with pytest.raises(SystemExit):
        P.check_protocol(doc, sha)


def test_missing_region_mean_is_an_error_not_a_zero():
    with pytest.raises(SystemExit, match="WT"):
        P.region_dice({"regions": {r: {"global_dice_mean": None if r == "WT" else 0.5} for r in REG}})
