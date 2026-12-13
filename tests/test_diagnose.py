"""src/diagnose.py against the real v18 ep1-8 logs and a synthetic scorecard."""
import copy
import json
import shutil
from pathlib import Path

import pytest

from src.diagnose import diagnose, load_run, render_md

FIX = Path(__file__).parent / "fixtures"
RUN = FIX / "v18_ep8"


@pytest.fixture(scope="module")
def run():
    return load_run(RUN)


@pytest.fixture(scope="module")
def synth():
    return json.loads((FIX / "scorecard_synth.json").read_text())


def _ids(findings):
    return {f["id"] for f in findings}


def test_parse_fixture_epochs(run):
    assert len(run["rows"]) == 8
    ep = run["epochs"]
    assert [ep[e]["ckpt_mb"] for e in range(1, 9)] == [3285.4, 7043.6, 10214.5, 12445.9, 13737.7, 15147.0, 16438.9, 17026.1]
    assert sum(e.get("grad_inf", 0) for e in ep.values()) == 2
    assert sum(e.get("grad_spike", 0) for e in ep.values()) == 7
    assert run["last_log"] == {"epoch": 9, "batch": 1}
    assert ep[8]["size_dice"] == {"small": 0.141, "med": 0.187, "large": 0.852}
    assert ep[5]["full_wt"] == 0.8067
    assert ep[6]["embed"][("ET(=1)", "CC(=3)")] == 0.866
    assert ep[1]["aux_scale"] == 0.0 and ep[2]["aux_scale"] == 1.0
    assert run["status"]["status"] == "running"


def test_log_rules_fire_on_fixture():
    got = _ids(diagnose(RUN))
    want = {"L01", "L02", "L03:ET", "L03:CC", "L03:ED", "L04", "L06", "L07", "L08", "L09", "L10",
            "L11", "L12", "L13", "L14", "L15", "L16"}
    assert want <= got, want - got
    assert "L03:NET" not in got


def test_scorecard_rules(synth, tmp_path):
    (tmp_path / "train.log").write_text("")  # log rules have nothing to say
    got = _ids(diagnose(tmp_path, scorecard=synth))
    assert {"S01:ET", "S02:ET", "S03:WT", "S04:ED", "S06:ED", "S07:ET", "S09"} <= got
    assert "S01:CC" not in got and "S07:NET" not in got and "S08:WT" not in got
    s07 = next(f for f in diagnose(tmp_path, scorecard=synth) if f["id"] == "S07:ET")
    assert "never committed" in s07["title"]


def test_soft_signal_sub_threshold(synth, tmp_path):
    (tmp_path / "train.log").write_text("")
    f = next(f for f in diagnose(tmp_path, scorecard=synth) if f["id"] == "S07:ED")  # ED mean 0.3
    assert "sub-threshold" in f["title"]


def test_gating_rule(synth, tmp_path):
    (tmp_path / "train.log").write_text("")
    nogate = copy.deepcopy(synth)
    nogate["regions"]["WT"]["dice_mean"] += 0.05
    assert "S08:WT" in _ids(diagnose(tmp_path, scorecard=synth, scorecard_nogate=nogate))


def test_minimal_run_dir(tmp_path):
    shutil.copy(RUN / "train.log", tmp_path / "train.log")
    findings = diagnose(tmp_path)
    assert isinstance(findings, list)
    assert "no metrics jsonl" in render_md(load_run(tmp_path), None, findings)


def test_report_sections(run, synth):
    findings = diagnose(RUN, scorecard=synth)
    md = render_md(run, synth, findings)
    for h in ("## Run integrity", "## Official scorecard", "## Findings by bucket"):
        assert h in md
    for f in findings:
        assert f["id"] in md and all(s in md for s in f["search"])
    assert md.index("### EVAL") < md.index("### LOSS") < md.index("### INFRA")


def test_cli_writes_outputs(tmp_path, synth):
    from src.diagnose import main
    sc = tmp_path / "sc.json"
    sc.write_text(json.dumps(synth))
    assert main(["--run-dir", str(RUN), "--out-dir", str(tmp_path / "o"), "--scorecard", str(sc)]) == 0
    assert json.loads((tmp_path / "o" / "findings.json").read_text())
    assert (tmp_path / "o" / "diagnosis.md").read_text().startswith("# Diagnosis")


def test_search_symbols_exist_in_training_script(synth):
    src = (Path(__file__).parents[1] / "codebase" / "Bratsv18.py").read_text()
    nogate = copy.deepcopy(synth)
    for r in nogate["regions"].values():
        r["dice_mean"] += 0.1  # make every S08 fire too
    findings = diagnose(RUN, scorecard=synth, scorecard_nogate=nogate)
    syms = {s for f in findings for s in f["search"] if not s.endswith(".py")}
    assert {s for s in syms if s.split(".")[-1] not in src} == set()
