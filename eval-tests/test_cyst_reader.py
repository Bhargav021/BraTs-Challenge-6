import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("make_sheet", Path(__file__).resolve().parents[1] / "experiments/cyst_reader/make_sheet.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)


def test_groups_are_lowest_and_highest_recall_of_eligible_ties_by_id():
    # (id, true CC voxels, recall); "z" has 50 voxels, so it is not eligible
    s = [("b", 60, 0.0), ("a", 60, 0.0), ("c", 60, 0.0), ("z", 50, 0.0), ("d", 99, 0.3), ("g", 60, 0.9), ("f", 60, 0.9), ("e", 60, 0.9)]
    missed, found = ms.pick_groups(s, n=2)
    assert [c[0] for c in missed] == ["a", "b"]
    assert [c[0] for c in found] == ["e", "f"]


def test_groups_that_share_a_case_or_a_recall_value_fail_loudly():
    with pytest.raises(ValueError, match="overlap"):  # 3 eligible cannot fill 2 + 2
        ms.pick_groups([("a", 60, 0.0), ("b", 60, 0.1), ("c", 60, 0.9)], n=2)
    with pytest.raises(ValueError, match="overlap"):  # tie at the border
        ms.pick_groups([("a", 60, 0.0), ("b", 60, 0.3), ("c", 60, 0.3), ("d", 60, 0.9)], n=2)


def test_missed_case_with_recall_of_half_or_more_fails_loudly():
    with pytest.raises(ValueError, match="0.5"):
        ms.pick_groups([("a", 60, 0.1), ("b", 60, 0.5), ("c", 60, 0.8), ("d", 60, 0.9)], n=2)


def test_spot_is_the_deepest_true_voxel_on_the_slice_with_most_cyst():
    cc = np.zeros((9, 9, 4), bool)
    cc[0:2, 0:2, 0] = True   # 4 voxels
    cc[1:6, 2:7, 2] = True   # 25 voxels, centre (3, 4)
    cc[7:9, 7:9, 2] = True   # a second small blob on the same slice
    assert ms.spot(cc) == (3, 4, 2)
    ring = np.ones((5, 5, 1), bool)
    ring[2, 2, 0] = False    # the deepest point is a true voxel, not the hole
    assert ring[ms.spot(ring)]


def test_view_puts_anterior_up_and_patient_right_on_image_left():
    a = np.zeros((4, 3))     # RAS slice: x grows to the patient's right, y to the front
    a[3, 2] = 1              # right and anterior
    img, (col, row) = ms.view(a, 3, 2)
    assert img.shape == (3, 4) and (col, row) == (0, 0) and img[0, 0] == 1


def test_order_is_shuffled_and_reproducible():
    cases = [f"case{i:02d}" for i in range(50)]
    a = ms.shuffle(cases)
    assert a == ms.shuffle(list(reversed(cases)))  # does not depend on the input order
    assert a != cases and sorted(a) == cases


def test_sheet_text_and_answer_rows_name_no_patient_and_no_group():
    text, rows = ms.sheet_text(2)
    assert rows == [["case", "answer"], ["01", ""], ["02", ""]]
    assert text[1] == ["Case 01", "T2W", "T1C", "T1N", "FLAIR", "☐ cyst     ☐ not cyst     ☐ unsure"]
    said = " ".join(t for page in text for t in page).lower()
    assert "marked spot" in said and "may not be cysts" in said
    for leak in ("braTS", "ped-", "missed", "found", "recall", "predict", "model", "score", "group"):
        assert leak.lower() not in said
