"""src/diagnose.py against the real v18 ep1-8 logs and a synthetic scorecard."""
import copy
import json
import re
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
    assert got == want, (want - got, got - want)


def test_scorecard_rules(synth, tmp_path):
    (tmp_path / "train.log").write_text("")  # log rules have nothing to say
    got = _ids(diagnose(tmp_path, scorecard=synth))
    assert got == {"S00:ET", "S01:ET", "S02:ET", "S03:NET", "S03:ED", "S03:WT", "S04:ED", "S05:ET", "S06:ED",
                   "S07:ET", "S07:ED", "S09"}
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
    assert {s for s in syms if not re.search(rf"\b{s.split('.')[-1]}\b", src)} == set()


def _rows(tmp_path, rows):
    (tmp_path / "metrics_x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_truncated_jsonl_line_is_skipped_and_reported(tmp_path):
    shutil.copy(RUN / "metrics_v18.jsonl", tmp_path / "metrics_v18.jsonl")
    with open(tmp_path / "metrics_v18.jsonl", "a") as f:
        f.write('{"epoch": 9, "seg_lo')  # crash mid-write
    run = load_run(tmp_path)
    assert len(run["rows"]) == 8 and any("metrics_v18.jsonl" in w for w in run["warnings"])
    assert "metrics_v18.jsonl" in render_md(run, None, diagnose(tmp_path))


def test_rerun_epoch_keeps_earlier_counters(tmp_path):
    (tmp_path / "train.log").write_text(
        "[train] ep=3/15 batch=1/438 loss=1.0\n  [GRAD-GUARD] ep3: gn=INF (ema=1.0) — skip\n"
        "[train] ep=3/15 batch=200/438 loss=1.0\n")
    (tmp_path / "train_resume.log").write_text(
        "[train] ep=3/15 batch=1/438 loss=1.0\n  [GRAD-GUARD] ep3: gn=INF (ema=1.0) — skip\n"
        "  EPOCH   3  │  SegLoss=1.0  │  AuxScale=1.00\n    SizeDice small=0.100  med=0.200  large=0.900\n")
    run = load_run(tmp_path)
    assert run["epochs"][3]["grad_inf"] == 2
    assert run["epochs"][3]["size_dice"]["large"] == 0.9
    assert run["last_log"] == {"epoch": 3, "batch": 200}  # furthest point reached, not last file


def test_new_format_full_val_and_signed_values(tmp_path):
    (tmp_path / "train.log").write_text(
        "  EPOCH   5  │  SegLoss=1.0  │  AuxScale=1.00\n"
        "  Aux meta=-0.0010  SupCon=1.2e-05  topo=0.0  struct_et=0.0  frag_et=0.0  ent=0.0  BankDiv=0.0\n"
        "\n  [FULL-VAL ep=5] sliding-window 39 vols (tta=False)…\n"
        "  [FULL-VAL] WT/WT  LesDice=0.7000  LesNSD=0.6000  VoxDice=0.8100  HD95=5.7mm  fp_empty=0  fn_miss=0\n")
    ep = load_run(tmp_path)["epochs"][5]
    assert ep["full_wt"] == 0.81
    assert ep["aux"]["meta"] == -0.001 and ep["aux"]["SupCon"] == 1.2e-05


def test_naive_timestamp_and_missing_keys_do_not_crash(tmp_path):
    _rows(tmp_path, [{"epoch": 1, "val_loss": 1.0}, {"epoch": 2, "val_loss": 2.0}, {"seg_loss": 1.0}])
    (tmp_path / "status_x.json").write_text('{"status": "running", "updated_at": "2026-12-11T14:02:38"}')
    (tmp_path / "train.log").write_text("")
    diagnose(tmp_path)  # no KeyError / TypeError
    assert any("epoch" in w for w in load_run(tmp_path)["warnings"])


def test_s08_skips_region_missing_from_nogate(synth, tmp_path):
    (tmp_path / "train.log").write_text("")
    nogate = copy.deepcopy(synth)
    del nogate["regions"]["CC"]
    nogate["regions"]["WT"]["dice_mean"] += 0.05
    assert "S08:WT" in _ids(diagnose(tmp_path, scorecard=synth, scorecard_nogate=nogate))


def test_l06_fires_on_one_carried_forward_row(tmp_path):
    (tmp_path / "train.log").write_text("")
    base = {"hd95_wt": 5.0}
    _rows(tmp_path, [dict(base, epoch=5, hd95_seconds=70.0), dict(base, epoch=6, hd95_seconds=0)])
    assert "L06" in _ids(diagnose(tmp_path))


def test_l06_ignores_null_hd95_on_non_full_val_epochs(tmp_path):
    # Bratsv18 from 2026-12-20 writes hd95_wt=null when full-volume eval did not run: that is the fix, not staleness
    (tmp_path / "train.log").write_text("")
    _rows(tmp_path, [dict(epoch=e, hd95_seconds=0, hd95_wt=None) for e in (6, 7, 8)])
    assert "L06" not in _ids(diagnose(tmp_path))


def test_l12_ignores_warmup_epochs(tmp_path):
    (tmp_path / "train.log").write_text("")
    _rows(tmp_path, [{"epoch": 3, "wt_recall": 0.1}, {"epoch": 4, "wt_recall": 0.80}, {"epoch": 5, "wt_recall": 0.85}])
    assert "L12" not in _ids(diagnose(tmp_path))


def test_missing_run_dir_fails_loudly(tmp_path):
    with pytest.raises(SystemExit):
        load_run(tmp_path / "typo")


def test_absent_class_sentinel_is_not_dice(tmp_path):
    # Bratsv18 writes -1.0 when a class is absent from val; that is not "never predicted"
    (tmp_path / "train.log").write_text("")
    _rows(tmp_path, [{"epoch": e, "c1_dice": -1.0, "c3_dice": 0.4, "floor_ok": True, "wt_recall": -1.0 if e == 5 else 0.8}
                     for e in (4, 5, 6)])
    got = _ids(diagnose(tmp_path))
    assert not {"L03:ET", "L04", "L12"} & got, got


def test_l15_zero_val_loss_does_not_crash(tmp_path):
    (tmp_path / "train.log").write_text("")
    _rows(tmp_path, [{"epoch": 4, "val_loss": 0.0, "seg_loss": 1.0}, {"epoch": 5, "val_loss": 1.0, "seg_loss": 0.9}])
    assert "L15" not in _ids(diagnose(tmp_path))


def test_s08_flags_different_case_sets(synth, tmp_path):
    (tmp_path / "train.log").write_text("")
    nogate = copy.deepcopy(synth)
    nogate["cases"].pop(sorted(nogate["cases"])[0])
    nogate["regions"]["WT"]["dice_mean"] += 0.05
    f = next(x for x in diagnose(tmp_path, scorecard=synth, scorecard_nogate=nogate) if x["id"] == "S08:WT")
    assert any("case sets differ" in e for e in f["evidence"])
