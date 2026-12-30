"""Validity check of downloaded half-data folds: it must catch a broken download and never need a score."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def check():
    spec = importlib.util.spec_from_file_location("half_check", REPO / "experiments/half_data/check.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def run(check, tmp_path):
    """A valid HF2 made from P0F2's run.json with this arm's fold file, seed and code hash; the files are empty stand-ins."""
    fold = REPO / "configs/half_data/fold2.json"
    d = tmp_path / "HF2"
    m = json.loads((REPO / "experiments/probes3/runs/P0F2/run.json").read_text())
    for sub in ("maps", "preds"):
        (d / sub).mkdir(parents=True)
        for c in json.loads(fold.read_text())["val_ids"]:
            (d / sub / f"{c}.npz").touch()
    (d / "run.json").write_text(json.dumps({**m, "run": "HF2", "splits_sha256": check.S.sha256(fold)}))
    return d


def test_valid_fold_has_no_problem(check, run):
    assert check.problems_of(run) == []


def test_missing_map_is_reported(check, run):
    next((run / "maps").iterdir()).unlink()
    assert check.problems_of(run) == ["HF2: maps hold 51 of 52 cases"]


def test_other_code_than_p0_is_reported(check, run):
    m = json.loads((run / "run.json").read_text())
    (run / "run.json").write_text(json.dumps({**m, "code_sha256": "0" * 64}))
    assert check.problems_of(run) == ["HF2: code_sha256 differs from P0"]


def test_absent_fold_is_reported(check, run):
    shutil.rmtree(run)
    assert check.problems_of(run) == ["HF2: missing"]
