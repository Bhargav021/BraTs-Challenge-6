"""Half-data study (experiments/half_data/CARD.md): splits, configs, kernel checks, frozen package and verdict."""
import copy
import importlib.util
import json
import os
import subprocess
import tarfile

import pytest
import yaml

import Bratsv18 as B
from src import probe3_stats as P3
from src.data import cv_folds as F

REPO = P3.REPO
AUDIT = json.loads(F.AUDIT.read_text())
jload = lambda p: json.loads((REPO / p).read_text())  # noqa: E731


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def HD():
    arms, runs = dict(P3.ARMS), dict(P3.RUNS)
    yield _mod("half_stats", "experiments/half_data/stats.py")
    for d, old in ((P3.ARMS, arms), (P3.RUNS, runs)):   # stats.py adds arm H; other test files expect P0 and E only
        d.clear()
        d.update(old)


def test_halves_are_stratified_subsets_with_the_same_validation_patients():
    M = _mod("mk", "experiments/half_data/make_splits.py")
    for k in range(5):
        h, f = jload(f"configs/half_data/fold{k}.json"), jload(f"configs/cv5/fold{k}.json")
        t = set(h["train_ids"])
        assert len(h["train_ids"]) == len(t) == h["n_train"] == 104 and t < set(f["train_ids"]) and h["val_ids"] == f["val_ids"] and not t & set(h["val_ids"])
        assert h["train_ids"] == M.half(f["train_ids"], AUDIT, k)
        for s in {F.stratum(a) for a in AUDIT.values()}:
            full = sum(F.stratum(AUDIT[i]) == s for i in f["train_ids"])
            assert abs(sum(F.stratum(AUDIT[i]) == s for i in t) - full * 104 / f["n_train"]) < 1


def test_only_split_output_and_patches_differ_and_the_updates_are_equal():
    for k in range(5):
        p, h = (yaml.safe_load((REPO / c).read_text()) for c in (f"configs/probes3/P0F{k}.yaml", f"configs/half_data/HF{k}.yaml"))
        assert {q for q in p.keys() | h.keys() if p.get(q) != h.get(q)} == {"splits_file", "output_dir", "patches_per_scan_train"}
        a, b = (B.parse_args(["--config", str(REPO / c)]) for c in (f"configs/probes3/P0F{k}.yaml", f"configs/half_data/HF{k}.yaml"))
        n = [[len(B._ShardSampler(len(jload(x.splits_file)["train_ids"]), x.patches_per_scan_train, r, 2)) for r in (0, 1)] for x in (a, b)]
        assert n == [[416, 416], [416, 416]]
        assert b.patch_val_ids in jload(b.splits_file)["val_ids"]


def test_built_package_passes_the_kernel_checks_and_a_changed_one_does_not(tmp_path, monkeypatch):
    out = {}
    for i in "ab":   # built twice: the same files must give the same hash
        subprocess.run(["bash", "scripts/kaggle/push_probes3.sh", "hbuild"], cwd=REPO, check=True, capture_output=True,
                       env={**os.environ, "UPLOAD_DIR": str(tmp_path / i)})
        out[i] = (tmp_path / i / "halfdata-pkg/pkg.tgz").read_bytes()
    assert out["a"] == out["b"]
    pkg, data = tmp_path / "pkg", tmp_path / "data"
    with tarfile.open(tmp_path / "a/halfdata-pkg/pkg.tgz") as t:
        t.extractall(pkg, filter="data")
    data.mkdir()
    for i in AUDIT:
        (data / f"{i}.pt").write_bytes(b"x")
    K = _mod("kernel", "scripts/kaggle/probes3.py")
    monkeypatch.setattr(K, "PKG", str(pkg))
    monkeypatch.setattr(K, "SMOKE", False)
    monkeypatch.setattr(K, "env", {**os.environ, "PYTHONPATH": f"{pkg}:{pkg}/Evals"})
    assert K.runs_of("HF01") == ("HF0", "HF1") and K.runs_of("HF2") == ("HF2",)
    assert "--config configs/half_data/HF1.yaml " in K.train_cmd("HF1", "/d", None, 2, 0)
    assert K.code_sha() == K.P0_CODE_SHA == jload("experiments/probes3/runs/P0F0/run.json")["code_sha256"]
    K.check_config("HF0", str(data))
    f = pkg / "configs/half_data/fold0.json"
    good = f.read_text()
    f.write_text(good.replace(jload("configs/half_data/fold0.json")["train_ids"][0], "BraTS-PED-99999-000"))
    with pytest.raises(SystemExit, match="104 of P0"):
        K.check_config("HF0", str(data))
    f.write_text(good)
    with open(pkg / "src/train.py", "a") as h:
        h.write("#\n")
    with pytest.raises(SystemExit, match="code hash"):
        K.check_config("HF0", str(data))


def _real(HD):
    runs = REPO / "experiments/probes3/runs"
    cards, meta = ({r: json.loads((runs / r / f).read_text()) for r in HD.P0} for f in ("scorecard.json", "run.json"))
    for k in range(5):
        cards[f"HF{k}"] = copy.deepcopy(cards[f"P0F{k}"])
        meta[f"HF{k}"] = {**meta[f"P0F{k}"], "run": f"HF{k}", "splits_sha256": P3.sha256(REPO / f"configs/half_data/fold{k}.json")}
    return cards, meta


def test_verdict_on_the_real_p0_scores_with_a_known_loss(HD):
    cards, _ = _real(HD)
    r = HD.analyse(cards, 20)
    assert r["D"] == 0 and r["per_fold"] == [0] * 5
    assert abs(r["P0"]["rare_score"] - 0.2772) < 1e-4   # the published P0 number
    for k in range(5):
        for c in cards[f"HF{k}"]["cases"].values():
            for t in P3.RARE:
                for m in P3.CKPT_METRICS:
                    c[t][m] = c[t][m] and c[t][m] * (0.7 + 0.01 * k)
    r = HD.analyse(cards, 20)
    assert r["D"] > 0.05 and r["verdict"] == "MORE PATIENTS HELP" and r["secondary"]["dice_in_patients_with_tissue"]["CC"]["n"] == 86


def test_every_interval_has_one_verdict(HD):
    v = HD.verdict
    assert v(.01, .08) == "MORE PATIENTS HELP" and v(.001, .03).startswith("MORE PATIENTS HELP (small")
    assert v(-.02, .03) == "FLAT" and v(-.01, .05) == v(-.05, .01) == "INCONCLUSIVE" and v(-.05, -.01).startswith("H BETTER")


def test_invalid_or_missing_runs_stop_the_verdict(HD):
    _, meta = _real(HD)
    assert HD.problems(meta) == []
    for change, word in (({"updates": 100}, "updates"), ({"seed": 1}, "seed"), ({"code_sha256": "x"}, "code_sha256"), ({"load_errors": 1}, "load errors"),
                         ({"splits_sha256": meta["P0F2"]["splits_sha256"]}, "fold file")):
        assert any(word in b for b in HD.problems({**meta, "HF2": {**meta["HF2"], **change}})), word
    assert "HF4: missing" in HD.problems({r: m for r, m in meta.items() if r != "HF4"})


def test_nothing_frozen_has_changed():
    for line in (REPO / "experiments/half_data/FROZEN.sha256").read_text().splitlines():
        sha, f = line.split(maxsplit=1)
        assert P3.sha256(REPO / f) == sha, f
