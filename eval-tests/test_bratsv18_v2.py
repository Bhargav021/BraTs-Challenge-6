import json
import math
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src.data import preprocess as pp
from test_bratsv18 import REPO_ROOT, _populate_synthetic_dataset, _subprocess_env, brats_mod  # noqa: F401


def _v2_argv(v2_cache, tmp_path, *extra):
    return ["--cache", "v2", "--data-dir", str(v2_cache["base"]), "--splits-file", str(v2_cache["splits"]),
            "--output-dir", str(tmp_path / "o"), *extra]


def test_v1_input_spec_default(brats_mod):
    assert brats_mod.input_spec() == {"cache": "v1", "in_ch": 5, "grad_idx": [], "clahe_mods": []}


def test_config_yaml_sets_defaults_and_cli_overrides(brats_mod, tmp_path):
    p = tmp_path / "c.yaml"; p.write_text("cache: v2\nepochs: 7\ngrad_channels: t2f,t1c\n")
    a = brats_mod.parse_args(["--config", str(p), "--epochs", "3"])
    assert (a.cache, a.epochs, a.grad_channels) == ("v2", 3, "t2f,t1c")


def test_config_unknown_key_raises(brats_mod, tmp_path, capsys):
    p = tmp_path / "c.yaml"; p.write_text("epochz: 3\n")
    with pytest.raises(SystemExit):
        brats_mod.parse_args(["--config", str(p)])
    assert "epochz" in capsys.readouterr().err


@pytest.mark.parametrize("grad,clahe,in_ch,gidx", [("", "", 4, ()), ("t2f,t1c", "", 4, (2, 0)), ("t2f,t1c", "t1c", 5, (2, 0))])
def test_apply_cli_config_v2_arms(brats_mod, v2_cache, tmp_path, grad, clahe, in_ch, gidx):
    argv = _v2_argv(v2_cache, tmp_path, "--grad-channels", grad, "--clahe-mods", clahe)
    if clahe: argv += ["--clahe-dir", str(v2_cache["clahe"])]
    brats_mod._apply_cli_config(brats_mod.parse_args(argv))
    assert brats_mod.input_spec() == {"cache": "v2", "in_ch": in_ch, "grad_idx": list(gidx),
                                      "clahe_mods": [m for m in clahe.split(",") if m]}


def test_snapshot_every_flag(brats_mod):
    assert brats_mod.parse_args([]).snapshot_every == 5
    brats_mod._apply_cli_config(brats_mod.parse_args(["--snapshot-every", "0"]))
    assert brats_mod.SNAPSHOT_EVERY == 0


def test_v2_requires_output_dir(brats_mod, v2_cache):
    argv = ["--cache", "v2", "--data-dir", str(v2_cache["base"]), "--splits-file", str(v2_cache["splits"])]
    with pytest.raises(ValueError, match="output-dir"):
        brats_mod._apply_cli_config(brats_mod.parse_args(argv))


def test_v2_requires_existing_splits_file(brats_mod, tmp_path):
    for extra in ([], ["--splits-file", str(tmp_path / "nope.json")]):
        with pytest.raises(ValueError, match="splits"):
            brats_mod._apply_cli_config(brats_mod.parse_args(["--cache", "v2", "--output-dir", str(tmp_path / "o"), *extra]))


def test_v2_flags_rejected_in_v1(brats_mod):
    with pytest.raises(ValueError, match="--cache v2"):
        brats_mod._apply_cli_config(brats_mod.parse_args(["--grad-channels", "t2f"]))


def test_unknown_modality_rejected(brats_mod, v2_cache, tmp_path):
    with pytest.raises(ValueError, match="flair"):
        brats_mod._apply_cli_config(brats_mod.parse_args(_v2_argv(v2_cache, tmp_path, "--grad-channels", "flair")))


def test_clahe_mods_require_clahe_dir(brats_mod, v2_cache, tmp_path):
    with pytest.raises(ValueError, match="clahe-dir"):
        brats_mod._apply_cli_config(brats_mod.parse_args(_v2_argv(v2_cache, tmp_path, "--clahe-mods", "t1c")))


def test_locked_split_accepts_ids_without_pt(brats_mod, tmp_path):
    files = [str(tmp_path / f"X-{i}.pt") for i in (1, 2, 3)]
    s = tmp_path / "s.json"; s.write_text(json.dumps({"train_ids": ["X-1", "X-2"], "val_ids": ["X-3"]}))
    tr, va = brats_mod.load_or_create_splits(files, str(s), exclude_ids="")
    assert tr == files[:2] and va == files[2:]


def test_locked_split_excludes_match_ids_without_pt(brats_mod, tmp_path):
    files = [str(tmp_path / f"X-{i}.pt") for i in (1, 2)]
    s = tmp_path / "s.json"; s.write_text(json.dumps({"train_ids": ["X-1"], "val_ids": ["X-2"]}))
    with pytest.raises(ValueError, match="Excluded"):
        brats_mod.load_or_create_splits(files, str(s), exclude_ids="X-2.pt")


@pytest.mark.parametrize("bad", ["v3", "V1", "2"])
def test_config_cache_value_validated(brats_mod, v2_cache, tmp_path, bad):
    p = tmp_path / "c.yaml"   # YAML values skip argparse `choices`, so parse_args accepts them
    p.write_text(f"cache: {bad}\noutput_dir: {tmp_path / 'o'}\nsplits_file: {v2_cache['splits']}\n")
    a = brats_mod.parse_args(["--config", str(p)])
    with pytest.raises(ValueError, match=f"--cache.*{bad}"):
        brats_mod._apply_cli_config(a)


def test_v2_rejects_empty_splits_file(brats_mod, tmp_path):
    s = tmp_path / "s.json"; s.touch()
    with pytest.raises(ValueError, match="splits"):
        brats_mod._apply_cli_config(brats_mod.parse_args(["--cache", "v2", "--output-dir", str(tmp_path / "o"), "--splits-file", str(s)]))
    assert s.stat().st_size == 0


def test_unet3d_grad_idx_widens_stem_and_runs(brats_mod):
    m = brats_mod.UNet3D(in_ch=4, f=8, grad_idx=(2, 0)).eval()
    assert m.e1[0].weight.shape[1] == 6
    wt, cls = m(torch.randn(1, 4, 16, 16, 16))
    assert wt.shape == (1, 1, 16, 16, 16) and cls.shape == (1, 5, 16, 16, 16)
    assert brats_mod.UNet3D(in_ch=4, f=8).e1[0].weight.shape[1] == 4


def test_unet3d_stem_input_is_data_plus_grad_mag(brats_mod):
    m = brats_mod.UNet3D(in_ch=4, f=8, grad_idx=(2, 0)).eval(); seen = []
    m.e1.register_forward_pre_hook(lambda mod, a: seen.append(a[0]))
    x = torch.randn(1, 4, 16, 16, 16); m(x)
    assert torch.equal(seen[0][:, :4], x)
    assert torch.allclose(seen[0][:, 4:], pp.grad_mag(x[:, [2, 0]]), atol=1e-6)


@pytest.mark.parametrize("v", [30.0, -30.0])
def test_logits_to_probs_fp32(brats_mod, v):
    p = brats_mod.logits_to_probs((torch.full((1, 1, 4, 4, 4), v).half(), (torch.randn(1, 5, 4, 4, 4) * 30).half()))
    assert p.dtype == torch.float32 and torch.isfinite(p).all()
    assert torch.allclose(p.sum(1), torch.ones(1, 4, 4, 4), atol=1e-6)


def test_resume_spec_guard(brats_mod, monkeypatch):
    g = brats_mod._check_resume_spec
    g(None); g({}); g({"input": brats_mod.input_spec()})                      # v1 current: all pass
    monkeypatch.setattr(brats_mod, "CACHE_VERSION", "v2"); monkeypatch.setattr(brats_mod, "IN_CHANNELS", 4)
    monkeypatch.setattr(brats_mod, "GRAD_IDX", (2, 0))
    with pytest.raises(ValueError, match="input spec"): g({"sig": True})       # legacy v18 ckpt into A1
    g({"input": brats_mod.input_spec()})


def test_resume_spec_checked_before_state_dict(brats_mod, tmp_path, monkeypatch):
    p = tmp_path / "r.pt"; torch.save({"model_state_dict": {}, "flags": {}}, p)
    monkeypatch.setattr(brats_mod, "CACHE_VERSION", "v2"); monkeypatch.setattr(brats_mod, "IN_CHANNELS", 4)
    with pytest.raises(ValueError, match="input spec"):
        brats_mod.load_checkpoint(str(p), brats_mod.UNet3D(in_ch=4, f=8), None, None, None, torch.device("cpu"))


def v2on(m, monkeypatch, cache, clahe=()):
    monkeypatch.setattr(m, "CACHE_VERSION", "v2")
    monkeypatch.setattr(m, "IN_CHANNELS", 4 + len(clahe))
    monkeypatch.setattr(m, "CLAHE_MODS", tuple(clahe))
    monkeypatch.setattr(m, "CLAHE_DIR", str(cache["clahe"]) if clahe else None)
    monkeypatch.setattr(m, "GRAD_IDX", ())


def test_v2_reader_rejects_v1_file(brats_mod, tmp_path):
    p = tmp_path / "a.pt"
    torch.save({"image": torch.zeros(5, 4, 4, 4), "label": torch.zeros(4, 4, 4)}, p)
    with pytest.raises(ValueError, match="cache v2"):
        brats_mod._v2_case(str(p))


def test_load_volume_v2_matches_normalize(brats_mod, v2_cache, monkeypatch):
    v2on(brats_mod, monkeypatch, v2_cache)
    p = str(v2_cache["base"] / f"{v2_cache['train_ids'][0]}.pt")
    img, lbl, sp, meta = brats_mod.load_volume(p)
    c = pp.load_case(p)
    assert img.dtype == torch.float32 and img.shape[0] == 4
    assert torch.equal(img, pp.normalize(c["image"], c["stats"], c["mask"]))
    assert sp == (1.0, 1.0, 1.0) and meta["layout"] == "RAS" and torch.equal(lbl, c["label"].long())


def test_cache_v2_volume_pad_is_air(brats_mod, v2_cache, monkeypatch):  # Review Focus 2
    v2on(brats_mod, monkeypatch, v2_cache)
    p = str(v2_cache["base"] / f"{v2_cache['train_ids'][0]}.pt")
    ds = brats_mod.CacheV2Dataset([p], (32, 32, 32), 1, False, 0.5)
    vol, lbl, _ = ds.volume(p)
    raw, _ = ds._load(p)
    m = raw[-1] > 0.5
    s = ds.stats[p]
    assert all(d >= 32 for d in vol.shape[1:]) and pp.load_case(p)["image"].shape[3] < 32  # Z was padded
    air = torch.as_tensor((s["lo"] - s["mean"]) / s["std"], dtype=torch.float32)
    assert torch.allclose(vol[:, ~m], air[:, None].expand(-1, int((~m).sum())), atol=1e-5)


def test_cache_v2_dataset_patch_normalized_float32(brats_mod, v2_cache, monkeypatch):
    v2on(brats_mod, monkeypatch, v2_cache)
    p = str(v2_cache["base"] / f"{v2_cache['train_ids'][0]}.pt")
    ip, lp = brats_mod.CacheV2Dataset([p], (32, 32, 32), 1, True, 0.5)[0]
    assert ip.shape == (4, 32, 32, 32) and ip.dtype == torch.float32 and torch.isfinite(ip).all() and ip.abs().max() < 100
    assert lp.shape == (32, 32, 32)


def test_cache_v2_dataset_rejects_unlabeled_case(brats_mod, v2_cache, monkeypatch):  # Review Focus 1
    v2on(brats_mod, monkeypatch, v2_cache)
    p = str(v2_cache["base"] / f"{v2_cache['unlabeled_id']}.pt")
    ds = brats_mod.CacheV2Dataset([p], (32, 32, 32), 1, True, 0.5)
    with pytest.raises(ValueError, match="no label"):
        ds._read(p)
    with pytest.raises(ValueError, match="no label"):
        ds[0]
    with pytest.raises(ValueError, match="no label"):
        ds.volume(p)


def test_cache_v2_dataset_clahe_t1c_has_5_channels(brats_mod, v2_cache, monkeypatch):
    v2on(brats_mod, monkeypatch, v2_cache, clahe=("t1c",))
    p = str(v2_cache["base"] / f"{v2_cache['train_ids'][0]}.pt")
    ip, _ = brats_mod.CacheV2Dataset([p], (32, 32, 32), 1, False, 0.5)[0]
    assert ip.shape[0] == 5


def test_cache_v2_dataset_clahe_with_spawn_worker(brats_mod, v2_cache, monkeypatch):
    v2on(brats_mod, monkeypatch, v2_cache, clahe=("t1c",))
    p = str(v2_cache["base"] / f"{v2_cache['train_ids'][0]}.pt")
    ds = brats_mod.CacheV2Dataset([p], (32, 32, 32), 1, False, 0.5, num_workers=1)
    ld = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=1, persistent_workers=True)
    it = None
    try:
        it = iter(ld)
        x, y = next(it)
    finally:
        if it is not None and hasattr(it, "_shutdown_workers"):
            it._shutdown_workers()
        del it, ld
    assert x.shape == (1, 5, 32, 32, 32)
    assert y.shape == (1, 32, 32, 32)


def test_cache_v2_dataset_rejects_missing_clahe_mod_in_sidecar(brats_mod, v2_cache, monkeypatch):
    v2on(brats_mod, monkeypatch, v2_cache, clahe=("t1n",))
    p = str(v2_cache["base"] / f"{v2_cache['train_ids'][0]}.pt")
    with pytest.raises(ValueError, match=r"--clahe-mods") as exc:
        brats_mod.CacheV2Dataset([p], (32, 32, 32), 1, False, 0.5)._read(p)
    assert "t1n" in str(exc.value)


def test_intensity_aug_with_mask_only_touches_masked_base_channels(brats_mod, monkeypatch):
    torch.manual_seed(0)
    img = torch.randn(5, 8, 8, 8)
    m = torch.zeros(8, 8, 8, dtype=torch.bool)
    m[:4] = True
    out = brats_mod.IntensityAugmentation(p=1.0)(img.clone(), fg_mask=m)
    assert torch.equal(out[:, ~m], img[:, ~m]) and torch.equal(out[4], img[4])
    assert not torch.equal(out[:4][:, m], img[:4][:, m])


def test_verify_scan_encoding_v2(brats_mod, v2_cache, monkeypatch):
    v2on(brats_mod, monkeypatch, v2_cache)
    b = v2_cache["base"]
    brats_mod.verify_scan_encoding(str(b / f"{v2_cache['train_ids'][0]}.pt"))
    with pytest.raises(ValueError, match="no label"):
        brats_mod.verify_scan_encoding(str(b / f"{v2_cache['unlabeled_id']}.pt"))
    v2on(brats_mod, monkeypatch, v2_cache, clahe=("t1c",))
    monkeypatch.setattr(brats_mod, "CLAHE_DIR", str(b.parent / "missing"))
    with pytest.raises(FileNotFoundError):
        brats_mod.verify_scan_encoding(str(b / f"{v2_cache['train_ids'][0]}.pt"))


def test_run_training_v2_one_epoch_all_readers(brats_mod, v2_cache, monkeypatch, tmp_path, capsys):
    v2on(brats_mod, monkeypatch, v2_cache)
    monkeypatch.setattr(brats_mod, "GRAD_IDX", (2, 0))
    out_dir = tmp_path / "v2_run_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, v in dict(
        PATCH_SIZE=(32, 32, 32),
        INIT_FILTERS=8,
        BATCH_SIZE=1,
        ACCUM_STEPS=1,
        PATCHES_PER_SCAN_TRAIN=1,
        PATCHES_PER_SCAN_VAL=1,
        NUM_WORKERS=0,
        DEVICE=torch.device("cpu"),
        HD95_EVAL_INTERVAL=1,
        HD95_SKIP_EP1=False,
        PROB_MAP_INTERVAL=1,
        EPOCHS=1,
        MODEL_SAVE_PATH=str(out_dir / "best_brats_v18.pt"),
        LOCAL_CKPT_PATH=str(out_dir / "resume_checkpoint_v18.pt"),
        DRIVE_CKPT_PATH=str(out_dir / "drive_resume_checkpoint_v18.pt"),
        METRICS_PATH=str(out_dir / "metrics_v18.jsonl"),
        STATUS_PATH=str(out_dir / "status_v18.json"),
        PID_PATH=str(out_dir / "brats_v18.pid"),
        PROB_MAP_SAVE_DIR=str(out_dir / "prob_maps_v18"),
        VIZ_SAVE_DIR=str(out_dir / "viz_v18"),
    ).items():
        monkeypatch.setattr(brats_mod, k, v)
    f = lambda ids: [str(v2_cache["base"] / f"{i}.pt") for i in ids]
    brats_mod.run_training(f(v2_cache["train_ids"]), f(v2_cache["val_ids"]))
    cap = capsys.readouterr()
    out = cap.out + cap.err                                   # the error markers go to stderr (visible from every rank)
    for tok in ("[load err]", "[getitem err]", "[ProbMap]", "[VIZ] Case", "[VIZ] Curve", "[FULL-VAL] BraTS-PED"):
        assert tok not in out
    assert "[FULL-VAL] n=2" in out
    rows = [json.loads(l) for l in open(brats_mod.METRICS_PATH)]
    assert len(rows) == 1 and math.isfinite(rows[0]["combined_score"])


def _v1_run(brats_mod, tmp_path, monkeypatch, epochs=1):
    files = [str(p) for p in _populate_synthetic_dataset(tmp_path / "scans", n_valid=4, include_skull_stripped=False)]
    monkeypatch.setattr(brats_mod, "EPOCHS", epochs)
    brats_mod.run_training(files[:3], files[3:])


def test_best_saved_by_score_when_floor_fails(brats_mod, tmp_path, monkeypatch):
    monkeypatch.setattr(brats_mod, "floor_ok", lambda *a, **k: False)
    monkeypatch.setattr(brats_mod, "combined_score", lambda *a, **k: 0.25)
    _v1_run(brats_mod, tmp_path, monkeypatch, epochs=2)
    ck = torch.load(brats_mod.MODEL_SAVE_PATH, weights_only=False)
    assert ck["combined_score"] == 0.25 and ck["floor_ok"] is False
    assert json.loads(Path(brats_mod.STATUS_PATH).read_text())["best_score"] == 0.25


@pytest.mark.parametrize("every,want", [(1, ["ep001.pt", "ep002.pt"]), (0, [])])
def test_snapshots_every_n(brats_mod, tmp_path, monkeypatch, every, want):
    monkeypatch.setattr(brats_mod, "SNAPSHOT_EVERY", every)
    _v1_run(brats_mod, tmp_path, monkeypatch, epochs=2)
    d = Path(brats_mod.MODEL_SAVE_PATH).parent / "snapshots"
    assert sorted(p.name for p in d.glob("*.pt")) == want
    for p in d.glob("*.pt"):
        s = torch.load(p, weights_only=False)
        assert set(s) == {"model", "epoch", "combined_score", "score_def", "floor_ok", "flags"}
        assert s["flags"]["input"] == brats_mod.input_spec()


@pytest.mark.parametrize("exc,status", [(KeyboardInterrupt, "killed"), (SystemExit, "killed"), (RuntimeError, "failed")])
def test_status_written_on_any_exit(brats_mod, tmp_path, monkeypatch, exc, status):
    monkeypatch.setattr(brats_mod, "train_epoch", lambda *a, **k: (_ for _ in ()).throw(exc("boom")))
    with pytest.raises(exc):
        _v1_run(brats_mod, tmp_path, monkeypatch, epochs=1)
    st = json.loads(Path(brats_mod.STATUS_PATH).read_text())
    assert st["status"] == status and "ended_at" in st and exc.__name__ in st["error"]


def test_first_epoch_always_writes_best(brats_mod, tmp_path, monkeypatch):
    monkeypatch.setattr(brats_mod, "combined_score", lambda *a, **k: 0.0)
    _v1_run(brats_mod, tmp_path, monkeypatch, epochs=1)
    assert Path(brats_mod.MODEL_SAVE_PATH).exists()
    assert torch.load(brats_mod.MODEL_SAVE_PATH, weights_only=False)["combined_score"] == 0.0


def test_sigterm_handler_exits_143(brats_mod):
    old = signal.getsignal(signal.SIGTERM)
    try:
        brats_mod._install_sigterm_handler()
        with pytest.raises(SystemExit) as e:
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert e.value.code == 143
    finally:
        signal.signal(signal.SIGTERM, old)


def test_tee_output_writes_log(brats_mod, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    brats_mod._tee_output(str(tmp_path / "train.log"))
    print("hello-tee")
    sys.stdout.flush()
    assert "hello-tee" in (tmp_path / "train.log").read_text()


def test_write_run_config(brats_mod, tmp_path):
    a = brats_mod.parse_args(["--output-dir", str(tmp_path)])
    j = json.loads(Path(brats_mod._write_run_config(a, str(tmp_path))).read_text())
    assert {"argv", "args", "git_sha", "script_sha256", "input_spec", "started_at"} <= set(j)
    assert j["input_spec"] == brats_mod.input_spec()


@pytest.mark.parametrize("cfg,spec", [
    ("a0_cache_v2.yaml", {"cache": "v2", "in_ch": 4, "grad_idx": [], "clahe_mods": []}),
    ("a1_cache_v2_grad.yaml", {"cache": "v2", "in_ch": 4, "grad_idx": [2, 0], "clahe_mods": []}),
    ("a3_cache_v2_grad_clahe_t1c.yaml", {"cache": "v2", "in_ch": 5, "grad_idx": [2, 0], "clahe_mods": ["t1c"]}),
])
def test_arm_configs_resolve(brats_mod, monkeypatch, cfg, spec):
    monkeypatch.chdir(REPO_ROOT)
    brats_mod._apply_cli_config(brats_mod.parse_args(["--config", f"configs/{cfg}"]))
    assert brats_mod.input_spec() == spec


ARMS = {"A0": [], "A1": ["--grad-channels", "t2f,t1c"], "A3": ["--grad-channels", "t2f,t1c", "--clahe-mods", "t1c"]}


@pytest.mark.parametrize("arm", ARMS)
def test_e2e_v2_arm_subprocess(tmp_path, v2_cache, arm):
    out, stage = tmp_path / "out", tmp_path / "stage" / "base"
    argv = [
        "--cache", "v2", "--data-dir", str(v2_cache["base"]), "--splits-file", str(v2_cache["splits"]),
        "--output-dir", str(out), "--epochs", "2", "--batch-size", "1", "--accum-steps", "1", "--num-workers", "0",
        "--patches-per-scan-train", "1", "--patches-per-scan-val", "1", "--hd95-interval", "1",
        "--prob-map-interval", "1", "--snapshot-every", "1", "--calibrate-l4", "--stage-local",
        "--stage-dir", str(stage), "--no-resume", *ARMS[arm],
    ]
    if arm == "A3":
        argv += ["--clahe-dir", str(v2_cache["clahe"])]
    runner = (
        "import sys, torch, Bratsv18 as b; "
        "b.DEVICE = torch.device('cpu'); "
        "b.PATCH_SIZE = (32, 32, 32); "
        "b.INIT_FILTERS = 8; "
        "b.main(sys.argv[1:])"
    )
    res = subprocess.run(
        [sys.executable, "-c", runner, *argv],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
        timeout=180,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    for tok in ("[load err]", "[getitem err]", "[ProbMap]", "[VIZ] Case", "[VIZ] Curve", "[FULL-VAL] BraTS-PED", "Traceback"):
        assert tok not in res.stdout + res.stderr
    assert "[EPOCH-SUMMARY] ep=2/2" in (out / "train.log").read_text()
    spec = json.loads((out / "run_config.json").read_text())["input_spec"]
    assert torch.load(out / "best_brats_v18.pt", weights_only=False)["flags"]["input"] == spec
    assert sorted(p.name for p in (out / "snapshots").glob("*.pt")) == ["ep001.pt", "ep002.pt"]
    assert json.loads((out / "status_v18.json").read_text())["status"] == "completed"
    if arm == "A3":
        assert sorted(p.name for p in (tmp_path / "stage" / "clahe").glob("*.pt")) == \
               sorted(f"{i}.pt" for i in v2_cache["train_ids"] + v2_cache["val_ids"])


def test_src_train_help_lists_trainer_flags():
    r = subprocess.run([sys.executable, "-m", "src.train", "--help"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "--config" in r.stdout and "--cache" in r.stdout and "--grad-channels" in r.stdout


def test_src_train_forwards_argv_to_trainer_validation():
    r = subprocess.run([sys.executable, "-m", "src.train", "--grad-channels", "t2f"], cwd=REPO_ROOT,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "--cache v2" in r.stderr


def test_src_train_dataset_classes_are_picklable_under_spawn():
    code = "import src.train, Bratsv18, pickle; assert Bratsv18.CacheV2Dataset.__module__ == 'Bratsv18'; pickle.dumps(Bratsv18.CacheV2Dataset)"
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]


def test_build_resume_command_forwards_v2_flags_and_config(brats_mod, v2_cache, tmp_path):
    cfg = tmp_path / "arm.yaml"
    cfg.write_text("cache: v2\n")
    out = tmp_path / "out"
    args = brats_mod.parse_args([
        "--config", str(cfg),
        "--data-dir", str(v2_cache["base"]),
        "--output-dir", str(out),
        "--splits-file", str(v2_cache["splits"]),
        "--cache", "v2",
        "--clahe-dir", str(v2_cache["clahe"]),
        "--clahe-mods", "t1c",
        "--grad-channels", "t2f,t1c",
        "--snapshot-every", "3",
    ])
    brats_mod._apply_cli_config(args)
    cmd = brats_mod.build_resume_command(args)
    assert cmd.startswith("python -m src.train ")
    for tok in (
        f"--config {shlex.quote(str(cfg))}",
        "--cache v2",
        f"--clahe-dir {shlex.quote(str(v2_cache['clahe']))}",
        "--clahe-mods t1c",
        "--grad-channels t2f,t1c",
        "--snapshot-every 3",
    ):
        assert tok in cmd


@pytest.mark.skipif(not os.environ.get("BRATS_REAL_CACHE"), reason="set BRATS_REAL_CACHE=<cache_v2 root>")
def test_real_cache_v2_smoke(brats_mod, monkeypatch):
    root = Path(os.environ["BRATS_REAL_CACHE"])
    splits = json.loads((REPO_ROOT / "configs/splits.json").read_text())
    train_f = [str(root / "base" / f"{i}.pt") for i in splits["train_ids"][:2]]
    val_f = [str(root / "base" / f"{i}.pt") for i in splits["val_ids"][:1]]
    for k, v in dict(
        CACHE_VERSION="v2", IN_CHANNELS=4, CLAHE_MODS=(), CLAHE_DIR=None, GRAD_IDX=(2, 0),
        PATCH_SIZE=(128, 128, 128), INIT_FILTERS=8, DEVICE=torch.device("cpu"),
    ).items():
        monkeypatch.setattr(brats_mod, k, v)
    tds = brats_mod.CacheV2Dataset(train_f, (128, 128, 128), 1, True, 2.0, num_workers=0)
    vds = brats_mod.CacheV2Dataset(val_f, (128, 128, 128), 1, False, 1.0, num_workers=0)
    x, y = next(iter(torch.utils.data.DataLoader(tds, batch_size=1, num_workers=0)))
    model = brats_mod.UNet3D(in_ch=4, f=8, use_sigmoid=True, grad_idx=(2, 0))
    crit = brats_mod.SegLoss(True)
    outs, _ = model(x, lbl=y)
    loss = crit(outs, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    vol, gt, _ = vds.volume(val_f[0])
    crop_shape = tuple(torch.load(val_f[0], map_location="cpu", weights_only=False)["image"].shape[1:])
    assert tuple(vol.shape[1:]) == crop_shape and tuple(gt.shape) == crop_shape
    pm = brats_mod.sliding_window_inference(model, vol, patch_size=(128, 128, 128), overlap=0.5, device=torch.device("cpu"))
    assert tuple(pm.shape[1:]) == crop_shape
    hd = brats_mod.validate_hd95(model, val_f, torch.device("cpu"), n=1, epoch=1, dataset_cache=vds)
    assert math.isfinite(hd["combined_score"])
