"""Round 3 (PROBE-PROTOCOL-3.md): folds, configs and the analysis P0 against E."""
import json

import numpy as np
import pytest
import yaml
from scipy import stats

import Bratsv18 as B
from src import probe3_stats as P3
from src.data import cv_folds as F
from src.probe_stats import protocol_hash

FOLDS = [json.loads(P3.fold_file(k).read_text()) for k in range(5)]
LABELLED = json.loads(F.SPLITS.read_text())
AUDIT = json.loads(F.AUDIT.read_text())
cfg = lambda r: yaml.safe_load((P3.REPO / f"configs/probes3/{r}.yaml").read_text())  # noqa: E731


def test_folds_cover_every_patient_once():
    ids = sorted(LABELLED["train_ids"] + LABELLED["val_ids"])
    assert sorted(i for f in FOLDS for i in f["val_ids"]) == ids and len(ids) == 259
    for f in FOLDS:
        assert sorted(f["train_ids"] + f["val_ids"]) == ids
        assert not {F.patient(i) for i in f["train_ids"]} & {F.patient(i) for i in f["val_ids"]}
        assert (f["n_train"], f["n_val"]) == (len(f["train_ids"]), len(f["val_ids"])) and f["n_val"] in (51, 52)
        assert f["excluded_ids"] == LABELLED["excluded_ids"] and set(f) == set(LABELLED)


def test_folds_are_stratified_by_cc_and_ed():
    for s in {F.stratum(AUDIT[i]) for i in AUDIT}:
        n = [sum(F.stratum(AUDIT[i]) == s for i in f["val_ids"]) for f in FOLDS]
        assert max(n) - min(n) <= 1, (s, n)


def test_committed_folds_equal_regenerated_ones_and_are_not_overwritten():
    assert F.make(LABELLED, AUDIT) == F.make(LABELLED, AUDIT) == FOLDS
    with pytest.raises(FileExistsError):
        F.main()


def test_a_patient_with_two_scans_stops():
    ids = LABELLED["train_ids"] + [LABELLED["train_ids"][0][:-3] + "001"]
    with pytest.raises(ValueError, match="more than one scan"):
        F.make({**LABELLED, "train_ids": ids}, AUDIT)


def test_configs_differ_between_arms_only_in_the_intended_keys():
    parent = yaml.safe_load((P3.REPO / "configs/b0_kaggle.yaml").read_text())
    for k in range(5):
        p, e = cfg(f"P0F{k}"), cfg(f"EF{k}")
        assert {q for q in p.keys() | e.keys() if p.get(q) != e.get(q)} == {"arch", "encoder_init", "lr", "output_dir"}
        assert (p["lr"], e["lr"], e["arch"], e["encoder_init"]) == (0.01, 0.001, "resencl", "SET_BY_KERNEL")
        assert (p["epochs"], p["snapshot_every"], p["seed"]) == (72, 72, 301 + k) and "init_from" not in p
        assert (p["output_dir"], e["output_dir"]) == (f"/kaggle/working/P0F{k}", f"/kaggle/working/EF{k}")
        assert p["splits_file"] == f"configs/cv5/fold{k}.json" and p["patch_val_ids"] in FOLDS[k]["val_ids"]
        assert all(p[q] == parent[q] for q in ("recipe", "cache", "data_dir", "batch_size", "accum_steps", "num_workers", "no_early_stopping"))


@pytest.mark.parametrize("arm", P3.ARMS)
def test_the_trainer_accepts_every_config(arm):
    for k in range(5):
        a = B.parse_args(["--config", str(P3.REPO / f"configs/probes3/{arm}F{k}.yaml")])
        assert a.seed == 301 + k and a.patches_per_scan_train == 4


EFFECT = (0.08, 0.09, 0.10, 0.11, 0.12)


def _cards(shift=(0.0,) * 5, wt=0.0, ed_dice=0.0, false_alarms=0):
    """Both arms on the real folds; E = P0 + shift of the fold on ET/CC/ED, + wt on WT/TC. The first `false_alarms` CC-free cases get CC in E."""
    rng, out, left = np.random.default_rng(0), {}, false_alarms
    for k, f in enumerate(FOLDS):
        p, e = {}, {}
        for i in f["val_ids"]:
            p[i], e[i] = {}, {}
            for r in P3.REGIONS:
                v, d = float(rng.uniform(.3, .5)), shift[k] * (r in P3.RARE) + wt * (r in ("WT", "TC"))
                free = r == "CC" and not AUDIT[i]["voxels"][2]
                new = free and left > 0
                left -= new
                for c, x, named in ((p, v, not free), (e, v + d + float(rng.normal(0, .01)), not free or new)):
                    c[i][r] = {m: x if not free else 0.0 if named else None for m in P3.CKPT_METRICS} | {
                        "lesions": [] if free else [{"vox": 100, "detected": True}], "pred_any": named}
                e[i][r]["global_dice"] = e[i][r]["global_dice"] and e[i][r]["global_dice"] + ed_dice * (r == "ED")
        out |= {f"P0F{k}": {"meta": {"rules": "strict"}, "cases": p}, f"EF{k}": {"meta": {"rules": "strict"}, "cases": e}}
    return out


def _meta():
    return {r: {"run": r, "arch": P3.ARMS[a]["arch"], "lr": P3.ARMS[a]["lr"], "encoder_sha256": P3.ARMS[a]["encoder_sha256"], "seed": 301 + k,
                "status": "completed", "epochs": 72, "updates": 29952, "nonfinite": 0, "load_errors": 0, "naming": False, "cc_bank": False, "script_sha256": "a", "code_sha256": "c",
                "splits_sha256": P3.sha256(P3.fold_file(k)), "n_ok": FOLDS[k]["n_val"], "n_total": FOLDS[k]["n_val"]}
            for r, (a, k) in P3.RUNS.items()}


def test_every_fold_has_positive_cases_of_each_rare_tissue():
    for f in FOLDS:
        assert min(sum(AUDIT[i]["voxels"][j] > 10 for i in f["val_ids"]) for j in (0, 2, 3)) >= 10


def test_consistent_effect_passes_with_the_paired_t_test_of_scipy():
    cards = _cards(EFFECT)
    o = P3.analyse(cards, 50)
    e, p = ([P3.rare(cards[f"{a}F{k}"]["cases"].values()) for k in range(5)] for a in ("E", "P0"))
    ref = stats.ttest_rel(e, p)
    assert o["verdict"] == "PASS" and o["df"] == 4 and o["p"] == pytest.approx(ref.pvalue)
    assert o["effect"] == pytest.approx(np.mean(np.subtract(e, p))) == pytest.approx(0.10, abs=0.005)
    assert o["ci95"] == pytest.approx(list(ref.confidence_interval(0.95))) and o["per_fold"] == pytest.approx(EFFECT, abs=0.01)
    s = o["secondary"]
    assert s["pooled_ci95_case_noise_only"][0] < s["pooled_rare_effect"] < s["pooled_ci95_case_noise_only"][1]
    assert s["positive_cases"]["ED"]["n"] == 259


def test_zero_negative_and_one_fold_effects_fail():
    assert P3.analyse(_cards(), 50)["verdict"] == "FAIL"
    o = P3.analyse(_cards([-x for x in EFFECT]), 50)
    assert o["p"] < 0.05 and o["verdict"] == "FAIL"
    o = P3.analyse(_cards((0.5, 0, 0, 0, 0)), 50)       # the pooled interval alone would call this better
    assert o["secondary"]["pooled_ci95_case_noise_only"][0] > 0 and o["verdict"] == "FAIL" and all(o["guardrails"].values())


@pytest.mark.parametrize("value", (None, float("nan")))
def test_undefined_fold_score_stops(value):
    cards = _cards(EFFECT)
    for c in cards["EF2"]["cases"].values():
        c["ED"]["f1_ckpt"] = value
    with pytest.raises(SystemExit, match="undefined"):
        P3.analyse(cards, 2)


@pytest.mark.parametrize("change", ({"wt": -0.02}, {"ed_dice": -0.20}, {"false_alarms": 16}))
def test_each_guardrail_blocks(change):
    o = P3.analyse(_cards([x + 0.05 for x in EFFECT], **change), 50)
    assert o["p"] < 0.05 and o["effect"] > 0 and o["verdict"] == "FAIL" and sum(not v for v in o["guardrails"].values()) == 1


def test_fifteen_more_false_alarms_are_allowed():
    o = P3.analyse(_cards([x + 0.05 for x in EFFECT], false_alarms=15), 50)
    assert o["cc_false_alarm_cases"] == {"P0": 0, "E": 15} and o["verdict"] == "PASS"


def test_validity_rules_block():
    ok = _meta()
    assert P3.invalid(ok) == []
    for r in ("P0F0", "EF1"):
        for k, v in {"status": "failed", "epochs": 71, "updates": 28454, "nonfinite": 1498, "load_errors": 1, "run": "EF4", "n_ok": 50, "n_total": 53,
                     "seed": 1, "script_sha256": "b", "arch": "x", "lr": 0.005, "encoder_sha256": "x", "splits_sha256": "x"}.items():
            assert P3.invalid({**ok, r: {**ok[r], k: v}}), (r, k)
        assert P3.invalid({k: v for k, v in ok.items() if k != r})
    assert P3.invalid({**ok, "P0F0": {**ok["P0F0"], "updates": 28455, "nonfinite": 1497}}) == []


def test_duplicate_or_missing_case_and_other_scorer_stop():
    a, b = FOLDS[0]["val_ids"][0], FOLDS[1]["val_ids"][0]
    for edit in (lambda c: c["EF0"]["cases"].pop(a), lambda c: c["EF0"]["cases"].update({b: c["EF1"]["cases"][b]}),
                 lambda c: c["EF0"]["meta"].update(rules="brats2025")):
        cards = _cards(EFFECT)
        edit(cards)
        with pytest.raises(SystemExit):
            P3.analyse(cards, 2)


def _write(d, runs, cards):
    meta = _meta()
    for r in runs:
        (d / r).mkdir()
        (d / r / "run.json").write_text(json.dumps(meta[r]))
        (d / r / "scorecard.json").write_text(json.dumps(cards[r]))


def test_p0_only_describes_the_folds_present_and_gives_no_verdict(tmp_path, capsys):
    _write(tmp_path, ("P0F1", "P0F3"), _cards())
    P3.main(["--runs", str(tmp_path), "--out", str(tmp_path / "o.json"), "--p0-only"])
    txt, out = capsys.readouterr().out, json.loads((tmp_path / "o.json").read_text())
    assert "P0F1" in txt and "missing" in txt and "PASS" not in txt and "FAIL" not in txt and "verdict" not in out
    assert out["runs"] == ["P0F1", "P0F3"] and out["n"] == FOLDS[1]["n_val"] + FOLDS[3]["n_val"] and out["rare_score"] > 0


def test_main_needs_all_runs_and_the_frozen_protocol(tmp_path, monkeypatch, capsys):
    doc, frozen = tmp_path / "p.md", tmp_path / "p.sha256"
    doc.write_text("rules\n## 8. Amendments\n")
    frozen.write_text(protocol_hash(doc))
    monkeypatch.setattr(P3, "PROTOCOL", doc)
    monkeypatch.setattr(P3, "FROZEN", frozen)
    args = ["--runs", str(tmp_path), "--out", str(tmp_path / "o.json")]
    _write(tmp_path, [r for r in P3.RUNS if r != "EF4"], _cards(EFFECT))
    with pytest.raises(SystemExit, match="no verdict.*EF4"):
        P3.main(args)
    _write(tmp_path, ["EF4"], _cards(EFFECT))
    P3.main(args)
    assert "PASS" in capsys.readouterr().out
    doc.write_text("other rules\n## 8. Amendments\n")
    with pytest.raises(SystemExit, match="changed"):
        P3.main(args)


def test_every_patient_effect_counts_a_correct_empty_as_one():
    ok, empty = dict.fromkeys(P3.CKPT_METRICS, 1.0), dict.fromkeys(P3.CKPT_METRICS)
    false_alarm = dict.fromkeys(P3.CKPT_METRICS, 0.0)
    a = [{"ET": ok, "CC": empty, "ED": ok}] * 2
    b = [a[0], {"ET": ok, "CC": false_alarm, "ED": ok}]
    assert P3.full_rare(a) == 1 and np.isclose(P3.full_rare(b), 1 - 1 / 6)
