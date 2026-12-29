"""explain(): a per-region mean Dice change split into the mechanisms that can move a lesion-wise score."""
import pytest

from src.metrics.paired import explain


def case(dices, n_fp):
    n_gt = len(dices)
    den = n_gt + n_fp
    return {"dice": sum(dices) / den if den else 1.0, "n_gt": n_gt, "n_fp": n_fp,
            "lesions": [{"dice": d} for d in dices]}


def test_explain_buckets_sum_to_the_change():
    a = {"cases": {"c1": {"CC": case([], 1)},        # absent class, FP removed in B
                   "c2": {"CC": case([0.6], 1)},     # present: FP removed and lesion improves in B
                   "c3": {"CC": case([0.5], 0)}}}    # present: lesion gets worse in B
    b = {"cases": {"c1": {"CC": case([], 0)},
                   "c2": {"CC": case([0.8], 0)},
                   "c3": {"CC": case([0.4], 0)}}}
    e = explain(a, b, "CC")
    total = sum(b["cases"][c]["CC"]["dice"] - a["cases"][c]["CC"]["dice"] for c in a["cases"]) / 3
    assert e["absent_fp"] == pytest.approx(1 / 3)                      # c1: 0 -> 1
    assert e["present_fp"] == pytest.approx((0.8 - 0.4) / 3)           # c2 at B's lesion Dice: 0.8/2 -> 0.8/1
    assert e["lesion_dice"] == pytest.approx((0.4 - 0.3 - 0.1) / 3)    # c2 0.6/2 -> 0.8/2, c3 0.5 -> 0.4
    assert e["gt_set"] == 0.0
    assert e["absent_fp"] + e["present_fp"] + e["lesion_dice"] + e["gt_set"] == pytest.approx(total)


def test_explain_puts_a_changed_gt_lesion_set_in_its_own_bucket():
    a = {"cases": {"c1": {"ET": case([0.5], 0)}}}
    b = {"cases": {"c1": {"ET": case([0.5, 1.0], 0)}}}   # e.g. a scorer change keeps a second GT lesion
    e = explain(a, b, "ET")
    assert e["gt_set"] == pytest.approx(0.25) and e["lesion_dice"] == 0.0
