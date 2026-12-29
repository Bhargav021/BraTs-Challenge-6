"""Protocol 3: infer.py --save-maps and --shard, and the Kaggle kernel scripts/kaggle/probes3.py."""
import hashlib
import importlib.util
import json
import re
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from src import infer  # noqa: E402
from test_infer import SHAPE, _label, _make, _synthetic_layout, small_model  # noqa: E402,F401

ROOT = infer.REPO
KERNEL, PUSH = (ROOT / "scripts/kaggle" / n for n in ("probes3.py", "push_probes3.sh"))


@pytest.fixture
def fake_probs(monkeypatch):
    """Confident background everywhere except a NET blob and an uncertain rim; the ET ground truth is missed."""
    p = torch.full((5, *SHAPE), 0.001)
    p[0] = 0.996
    p[:, 4:17, 4:17, 4:17] = torch.tensor([0.9, 0.02, 0.05, 0.02, 0.01])[:, None, None, None]
    p[:, 5:15, 5:15, 5:15] = torch.tensor([0.1, 0.1, 0.7, 0.05, 0.05])[:, None, None, None]
    monkeypatch.setattr(infer.B, "sliding_window_inference", lambda *a, **k: p.clone())
    return p


@pytest.fixture
def K(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("probes3", KERNEL)
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    monkeypatch.setattr(k, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(k, "PKG", str(tmp_path / "pkg"))
    return k


def test_maps_rebuild_the_labels_and_leave_the_predictions_unchanged(tmp_path, small_model, fake_probs):  # noqa: F811
    args, out = _make(tmp_path), tmp_path / "out"
    assert infer.main(args) == 0
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    assert not (tmp_path / "maps").exists()
    assert infer.main(args + ["--save-maps"]) == 0
    assert sorted(f.name for f in out.iterdir()) == sorted(before)
    a, m = np.load(out / "A.npz"), np.load(tmp_path / "maps" / "A.npz")
    old = tmp_path / "old.npz"
    old.write_bytes(before["A.npz"])
    b = np.load(old)
    assert a.files == b.files and all(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f") for k in a.files)
    n = m["ix"].size
    assert 0 < n < np.prod(SHAPE) and tuple(m["shape"]) == SHAPE
    assert m["ix"].dtype == np.int32 and m["p"].dtype == np.float16 and m["p"].shape == (5, n)
    for short, full in (("raw", "pred_raw"), ("post", "pred_post"), ("gt", "gt")):
        v = np.zeros(SHAPE, np.uint8)
        v.flat[m["ix"]] = m[short]
        assert np.array_equal(v, a[full]), short
    assert m["raw"].any() and np.array_equal(m["p"].argmax(0), m["raw"]) and np.array_equal(m["spacing"], a["spacing"])
    keep = (fake_probs[0].numpy() < 0.99) | (_label().numpy() > 0) | (a["pred_post"] > 0)
    assert np.array_equal(m["ix"], np.flatnonzero(keep))


def test_shards_are_disjoint_complete_and_merge(tmp_path, small_model, fake_probs, K):  # noqa: F811
    ids = [f"{c}.pt" for c in "ABCDE"]
    args, out = _make(tmp_path, val_ids=ids, corrupt=("D.pt",)), tmp_path / "out"
    seen = []
    for i in range(2):
        old = {f.name for f in out.glob("*.npz")} if out.exists() else set()
        assert infer.main(args + ["--shard", f"{i}/2"]) == 0
        seen.append({f.name for f in out.glob("*.npz")} - old)
    assert seen == [{"A.npz", "C.npz", "E.npz"}, {"B.npz"}]
    assert not (out / "meta.json").exists()
    with pytest.raises(SystemExit, match="2 inference shards"):
        K.merge_meta(str(out), 1)
    m = K.merge_meta(str(out), 2)
    assert m == json.loads((out / "meta.json").read_text())
    assert (m["n_ok"], m["n_total"], [f["id"] for f in m["failed"]]) == (4, 5, ["D"])
    with pytest.raises(SystemExit):
        infer.main(args + ["--shard", "2/2"])


@pytest.mark.parametrize("ngpu,nproc,flag", [(2, 2, ""), (1, 1, " --batch-size 2")])   # batch 2 per step either way (protocol section 2)
def test_train_command_keeps_batch_2_on_one_or_two_gpus(K, monkeypatch, ngpu, nproc, flag):
    assert K.train_cmd("EF0", "/data", "/w/c.pth", ngpu, 0).endswith("--splits-file /tmp/smoke_split.json")   # the unpushed file is smoke3
    monkeypatch.setattr(K, "SMOKE", False)
    c = K.train_cmd("EF1", "/data", "/w/checkpoint_final.pth", ngpu, 100)
    assert c.startswith(f"timeout -k 60 {K.BUDGET_MIN - 100}m ") and f"--nproc_per_node={nproc} " in c
    assert c.endswith(f"--config configs/probes3/EF1.yaml --data-dir /data --output-dir {K.WORK}/EF1{flag} --encoder-init /w/checkpoint_final.pth")
    assert "--encoder-init" not in K.train_cmd("P0F1", "/data", None, ngpu, 0) and K.train_cmd("P0F1", "/d", None, 2, 10 ** 4).startswith("timeout -k 60 1m ")


@pytest.mark.parametrize("run,sha", [("P0F1", None), ("EF1", "e" * 64)])
def test_run_json_has_exactly_the_protocol_fields(K, tmp_path, run, sha):
    d, pkg = tmp_path / "work" / run, tmp_path / "pkg"
    (d / "preds").mkdir(parents=True)
    pkg.mkdir()
    (pkg / "fold1.json").write_text("{}")
    for f in ("codebase/Bratsv18.py", "Evals/src/infer.py", "src/models/x.py"):
        (tmp_path / "pkg" / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "pkg" / f).write_text(f)
    (d / "run_config.json").write_text(json.dumps({"script_sha256": "abc", "args": {
        "arch": "plain", "seed": 302, "lr": 0.01, "naming_loss": False, "cc_bank": None, "splits_file": "fold1.json"}}))
    (d / "status_v18.json").write_text('{"status": "completed"}')
    (d / "preds/meta.json").write_text('{"n_ok": 52, "n_total": 52}')
    row = {"n_updates": 440, "n_nonfinite_skipped": 1, "n_grad_skipped": 2, "seg_loss": 0.5}
    (d / "metrics_v18.jsonl").write_text((json.dumps(row) + "\n") * 2)
    (tmp_path / "work" / f"{run}.console.log").write_text("ok\n[load err] x\n")
    r = K.run_json(run, sha)
    assert r == json.loads((d / "run.json").read_text())
    assert set(r) == set("run arch seed lr naming cc_bank status epochs updates nonfinite load_errors script_sha256 code_sha256 encoder_sha256 "
                         "splits_sha256 n_ok n_total train_loss minutes".split())
    assert (r["epochs"], r["updates"], r["nonfinite"], r["load_errors"]) == (2, 880, 6, 1)
    assert r["encoder_sha256"] == sha and r["splits_sha256"] == hashlib.sha256(b"{}").hexdigest()


def test_check_split_refuses_missing_files_and_leaks(K, tmp_path):
    ids = [f"c{i}" for i in range(259)]
    f, data = tmp_path / "f.json", tmp_path / "d"
    data.mkdir()
    for i in ids:
        (data / f"{i}.pt").write_bytes(b"x")
    f.write_text(json.dumps({"train_ids": ids[:207], "val_ids": ids[207:]}))
    K.check_split(str(f), str(data))
    (data / "c5.pt").unlink()
    with pytest.raises(SystemExit, match="c5"):
        K.check_split(str(f), str(data))
    f.write_text(json.dumps({"train_ids": ids[:208], "val_ids": ids[207:]}))
    with pytest.raises(SystemExit):
        K.check_split(str(f), str(data))


def test_failed_command_stops_the_kernel_and_keeps_files(K, tmp_path, capfd):
    (tmp_path / "pkg").mkdir()
    ck = tmp_path / "resume_checkpoint_v18.pt"
    ck.write_bytes(b"x")
    with pytest.raises(SystemExit, match="rc=3"):
        K.sh("echo BOOM; exit 3", log=str(tmp_path / "x.log"))
    assert "BOOM" in capfd.readouterr().out and ck.exists()


def test_push_script_and_kind_substitution(K):
    subprocess.run(["bash", "-n", str(PUSH)], check=True)
    for bad in ("P0F5", "P0F123", "EF12"):   # two P0 folds fit one 12 h session (about 7.5 h); an E fold alone takes about 5.2 h
        assert subprocess.run(["bash", str(PUSH), bad], capture_output=True).returncode == 2, bad
    sub = re.search(r'sed "(s/\^KIND.*?/)"', PUSH.read_text()).group(1).replace('\\"', '"')
    for kind in ["smoke3", "P0F12", "P0F34"] + [f"{a}F{i}" for a in ("P0", "E") for i in range(5)]:
        src = subprocess.run(["sed", sub.replace("$1", kind), str(KERNEL)], capture_output=True, text=True, check=True).stdout
        compile(src, kind, "exec")
        assert re.findall(r"^KIND = .*", src, re.M) == [f'KIND = "{kind}"']
        assert K.runs_of(kind) == {"smoke3": ("P0F0", "EF0"), "P0F12": ("P0F1", "P0F2"), "P0F34": ("P0F3", "P0F4")}.get(kind, (kind,))
    with pytest.raises(SystemExit, match="twice"):
        K.runs_of("P0F11")
