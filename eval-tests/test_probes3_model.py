"""Arm E (PROBE-PROTOCOL-3): ResEnc-L U-Net, strict pretrained-encoder loader, --arch/--encoder-init, two-phase warm-up."""
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import Bratsv18 as B
from src.models import resenc_unet as R
from src.models.plain_unet import PlainUNet
from test_b0 import b0  # noqa: F401
from test_bratsv18_ddp import _argv, _runner, _torchrun
from test_bratsv18_v2 import v2on

MAE = Path("/home/bhargav/BraTS2025/pretrained/resencl_openmind_mae/checkpoint_final.pth")
SWITCHES = ("ARCH", "ENCODER_INIT", "NAMING", "CC_BANK", "SEED", "ABSENT_DICE", "PRESENCE_HEAD", "NO_AUG")
TINY = dict(FEATS=(4, 8, 8, 8), BLOCKS=(1, 1, 2, 1))          # 32^3 patch -> 4^3 bottleneck


@pytest.fixture
def tiny(b0, monkeypatch):  # noqa: F811
    """Recipe b0 + arch resencl with a 4-stage toy network; every switch is restored afterwards."""
    for k in SWITCHES:
        monkeypatch.setattr(B, k, getattr(B, k))
    for k, v in TINY.items():
        monkeypatch.setattr(R, k, v)
    monkeypatch.setattr(B, "IN_CHANNELS", 4)
    monkeypatch.setattr(B, "PATCH_SIZE", (32, 32, 32))
    B.apply_arch("resencl")
    return B


def _mae_file(path, model, **change):
    """A pretrained file in the published layout (1-channel stem, all_modules aliases, a decoder) for `model`'s encoder."""
    sd = {}
    for k, v in model.state_dict().items():
        if k.startswith(("stem.", "enc.")):
            k = re.sub(r"^enc\.(\d+)\.", r"encoder.stages.\1.blocks.", k).replace("stem.", "encoder.stem.convs.0.", 1)
            sd[k] = torch.randn_like(v[:, :1] if k == "encoder.stem.convs.0.conv.weight" else v)
    sd["encoder.stem.convs.0.all_modules.0.weight"] = sd["encoder.stem.convs.0.conv.weight"]
    sd["decoder.seg_layers.0.weight"] = torch.zeros(1)
    sd.update(change)
    torch.save({"network_weights": {k: v for k, v in sd.items() if v is not None}}, path)
    return str(path)


def _enc(state):
    return {k: v.clone() for k, v in state.items() if k.startswith(("stem.", "enc."))}


def _same(a, b):
    return [torch.equal(v, b[k]) for k, v in a.items()]


# ── network and loader ───────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def full():
    return R.ResEncUNet(4, 5)


def test_output_contract_equals_plain_unet(full):
    m = full
    assert 101e6 < sum(p.numel() for p in m.parameters()) < 103e6
    assert m.pres is None and m.d1 is m.dec[-1]
    assert all((c.bias is None or not c.bias.any()) for c in m.modules() if isinstance(c, (nn.Conv3d, nn.ConvTranspose3d)))
    x = torch.randn(1, 4, 64, 64, 64)
    p = PlainUNet(4, 4, (128, 128, 128))
    with torch.no_grad():
        (wt, cls), aux = m.train()(x)
        (pwt, pcls), paux = p.train()(x)
        assert aux == paux == {} and wt.shape == pwt.shape and [c.shape for c in cls] == [c.shape for c in pcls]
        wt, cls = m.eval()(x)
        pwt, pcls = p.eval()(x)
    assert wt.shape == pwt.shape and cls.shape == pcls.shape


@pytest.mark.skipif(not MAE.exists(), reason="pretrained weight file absent")
def test_the_real_encoder_loads_completely(full):
    sd = torch.load(MAE, map_location="cpu", weights_only=True, mmap=True)["network_weights"]
    want = {k for k in sd if k.startswith("encoder.") and "all_modules" not in k}
    before = _enc(full.state_dict())
    assert R.load_encoder(full, MAE) == len(want) == len(before)
    after = full.state_dict()
    assert torch.allclose(after["stem.conv.weight"].sum(1), sd["encoder.stem.convs.0.conv.weight"][:, 0], atol=1e-6)
    assert torch.equal(after["enc.5.5.conv2.norm.bias"], sd["encoder.stages.5.blocks.5.conv2.norm.bias"])
    assert not any(_same(before, after))


def test_loader_refuses_missing_extra_and_misshaped_tensors(tiny, tmp_path):
    m, f, k = B.build_model(), tmp_path / "e.pth", "encoder.stages.2.blocks.1.conv1.conv.weight"
    assert R.load_encoder(m, _mae_file(f, m)) == len(_enc(m.state_dict()))
    for change in ({k: None}, {"encoder.stages.9.x": torch.zeros(1)}, {k: torch.zeros(1)},
                   {"encoder.stem.convs.0.conv.weight": torch.zeros(4, 2, 3, 3, 3)}):
        before = _enc(m.state_dict())
        with pytest.raises(RuntimeError, match="encoder"):
            R.load_encoder(m, _mae_file(f, m, **change))
        assert all(_same(before, m.state_dict()))             # nothing half-loaded


# ── switches ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _cli(v2_cache, tmp_path, *extra):
    return B.parse_args(["--cache", "v2", "--data-dir", str(v2_cache["base"]), "--splits-file", str(v2_cache["splits"]),
                         "--output-dir", str(tmp_path / "o"), *extra])


@pytest.mark.parametrize("extra", [("--arch", "resencl"), ("--recipe", "b0", "--encoder-init", "e"),
                                   ("--recipe", "b0", "--arch", "resencl", "--encoder-init", "e", "--init-from", "s"),
                                   ("--recipe", "b0", "--arch", "resencl", "--presence-head"),
                                   ("--recipe", "b0", "--arch", "resencl", "--grad-channels", "t2f")])
def test_cli_refuses_combinations_arm_e_does_not_have(extra, tmp_path, v2_cache):
    with pytest.raises(ValueError, match="--arch|--encoder-init"):
        B._apply_cli_config(_cli(v2_cache, tmp_path, *extra))


def test_arch_mismatch_is_refused_and_missing_means_plain(tiny):
    fl = {"input": B.input_spec(), "recipe": "b0"}
    B._check_resume_spec({**fl, "arch": "resencl"})
    with pytest.raises(ValueError, match="arch"):
        B._check_resume_spec(fl)
    B.apply_arch("plain")
    B._check_resume_spec(fl)
    with pytest.raises(ValueError, match="arch"):
        B._check_resume_spec({**fl, "arch": "resencl"})
    with pytest.raises(ValueError, match="arch"):
        B.apply_arch("unet")


def test_defaults_are_the_b0_path(b0, monkeypatch):  # noqa: F811
    a = B.parse_args([])
    assert (a.arch, a.encoder_init, B.ARCH, B.ENCODER_INIT) == ("plain", None, "plain", False)
    monkeypatch.setattr(B, "PATCH_SIZE", (32, 32, 32))
    assert isinstance(B.build_model(4), PlainUNet)
    assert [B.b0_lr(e, 72) for e in range(73)] == [B.poly_lr(e, 72) for e in range(73)]


# ── schedule ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_lr_sequence_of_72_epochs(tiny, monkeypatch):
    monkeypatch.setattr(B, "ENCODER_INIT", True)
    got = [B.b0_lr(ep - 1, 72) for ep in range(1, 73)]        # LambdaLR counts epochs from 0
    ramp = [i / 7 for i in range(1, 8)]
    assert got == pytest.approx(ramp + ramp + [(1 - i / 58) ** 0.9 for i in range(58)])
    assert got[14] == 1.0 and got[-1] > 0 and B.b0_lr(72, 72) == 0


@pytest.mark.parametrize("amp", [False, True])
def test_phase_1_moves_only_the_decoder_and_phase_2_everything(tiny, monkeypatch, amp):
    monkeypatch.setattr(B, "ENCODER_INIT", True)
    monkeypatch.setattr(B, "ACCUM_STEPS", 1)
    torch.manual_seed(0)
    m = B.build_model()
    opt = torch.optim.SGD(m.parameters(), lr=1e-3, momentum=0.99, nesterov=True, weight_decay=3e-5)
    scaler = torch.amp.GradScaler("cpu", enabled=amp, init_scale=8.0)
    data = [(torch.randn(1, 5, 32, 32, 32), torch.randint(0, 5, (1, 32, 32, 32))) for _ in range(2)]
    start = {k: v.clone() for k, v in m.state_dict().items()}
    names = dict(m.named_parameters())
    h = names["stem.conv.weight"].register_hook(lambda g: g * float("inf"))       # a frozen encoder cannot spoil a step

    def epoch(ep):
        return B.train_epoch(m, data, opt, B.SegLoss(), scaler, torch.device("cpu"), ep, total_epochs=72)

    assert epoch(7)["n_up"] == 2
    assert all(_same(_enc(start), m.state_dict()))
    assert not any(names[k] in opt.state for k in names if k.startswith(("stem.", "enc.")))
    dec = {k: v for k, v in start.items() if k.startswith(("up.", "dec.", "seg."))}
    assert dec and not any(_same(dec, m.state_dict()))
    h.remove()
    assert epoch(8)["n_up"] == 2
    assert not any(_same({k: v for k, v in _enc(start).items() if k.endswith("weight")}, m.state_dict()))


# ── whole runs ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_run_resumes_mid_warmup_with_the_same_schedule(tiny, v2_cache, monkeypatch, tmp_path, capsys):
    v2on(B, monkeypatch, v2_cache)
    monkeypatch.setattr(B, "ENCODER_INIT", True)
    for k, v in dict(BATCH_SIZE=1, ACCUM_STEPS=1, PATCHES_PER_SCAN_TRAIN=1, PATCHES_PER_SCAN_VAL=1, NUM_WORKERS=0,
                     DEVICE=torch.device("cpu"), INITIAL_LR=1e-3, EPOCHS=20, FULL_VAL_INTERVAL=0, PROB_MAP_INTERVAL=0,
                     EMBED_ANALYSIS_EVERY=0, SNAPSHOT_EVERY=1, MODEL_SAVE_PATH=str(tmp_path / "best_brats_v18.pt"),
                     LOCAL_CKPT_PATH=str(tmp_path / "resume_checkpoint_v18.pt"), DRIVE_CKPT_PATH=str(tmp_path / "resume_checkpoint_v18.pt"),
                     METRICS_PATH=str(tmp_path / "m.jsonl"), STATUS_PATH=str(tmp_path / "s.json"), PID_PATH=str(tmp_path / "p.pid")).items():
        monkeypatch.setattr(B, k, v)
    files = [[str(v2_cache["base"] / f"{i}.pt") for i in v2_cache[s]] for s in ("train_ids", "val_ids")]
    real, lrs, stop = B.train_epoch, {}, [2]

    def spy(model, loader, opt, *a, **k):
        if a[3] > stop[0]:
            raise KeyboardInterrupt
        lrs[a[3]] = opt.param_groups[0]["lr"]
        return real(model, loader, opt, *a, **k)

    monkeypatch.setattr(B, "train_epoch", spy)
    enc = _mae_file(tmp_path / "e.pth", B.build_model())

    def run(encoder_init):
        try:
            B.run_training(*files, args=SimpleNamespace(encoder_init=encoder_init))
        except (KeyboardInterrupt, SystemExit):
            pass
        return capsys.readouterr().out

    out = run(enc)
    n = len(_enc(B.build_model().state_dict()))
    assert f"{n} encoder tensors from {enc}" in out and "[E] ep=1: decoder only" in out and "[E] ep=2" not in out
    monkeypatch.setattr(B, "ENCODER_INIT", False)             # the resume command need not repeat --encoder-init
    stop[0] = 5
    out = run(None)
    assert "encoder tensors from" not in out and "Resumed ep=2" in out and "[E] ep=3: whole network" in out and "[E] ep=5: poly" in out
    assert lrs == pytest.approx({1: 5e-4, 2: 1e-3, 3: 5e-4, 4: 1e-3, 5: 1e-3})
    snaps = [torch.load(tmp_path / f"snapshots/ep{e:03d}.pt", weights_only=False) for e in (1, 2, 3)]
    assert snaps[2]["flags"]["arch"] == "resencl" and snaps[2]["flags"]["encoder_init"] is True
    assert all(_same(_enc(snaps[0]["model"]), snaps[1]["model"]))
    assert not all(_same(_enc(snaps[0]["model"]), snaps[2]["model"]))
    ref = B.build_model()
    R.load_encoder(ref, enc)
    assert all(_same(_enc(ref.state_dict()), snaps[1]["model"]))


def test_resume_of_a_random_start_refuses_encoder_init(tiny, monkeypatch, tmp_path):
    m = B.build_model()
    f = tmp_path / "r.pt"
    torch.save({"model_state_dict": m.state_dict(), "flags": {"input": B.input_spec(), "recipe": "b0", "arch": "resencl"}}, f)
    monkeypatch.setattr(B, "ENCODER_INIT", True)
    with pytest.raises(ValueError, match="--encoder-init"):
        B.load_checkpoint(str(f), m, None, None, None, torch.device("cpu"))


def test_two_ranks_train_arm_e_through_all_phases(tiny, tmp_path, v2_cache):
    enc = _mae_file(tmp_path / "e.pth", B.build_model())
    run = _runner(tmp_path)
    src = run.read_text()
    patch = "import src.models.resenc_unet as _R; _R.FEATS, _R.BLOCKS = %r, %r\n" % (TINY["FEATS"], TINY["BLOCKS"])
    assert src.count("import Bratsv18") == 1
    run.write_text(re.sub(r"^(import Bratsv18.*)$", lambda x: x[0] + "\n" + patch, src, flags=re.M))
    out = tmp_path / "out"
    res, _ = _torchrun(tmp_path, run, *_argv(v2_cache, out, 6, 1, 1, "--recipe", "b0", "--snapshot-every", "1", "--arch", "resencl",
                                             "--encoder-init", enc, "--lr", "0.001"), timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    log = (out / "train.log").read_text()
    assert all(f"[E] ep={i}: {s}" in log for i, s in ((1, "decoder only"), (2, "whole network"), (3, "poly")))
    ref = B.build_model()
    R.load_encoder(ref, enc)
    s1, s2 = (torch.load(out / f"snapshots/ep00{e}.pt", weights_only=False)["model"] for e in (1, 2))
    assert all(_same(_enc(ref.state_dict()), s1)) and not all(_same(_enc(s1), s2))


# ── data errors of every rank reach the console log ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("ctx", [None, "spawn"])   # main process; a worker as the trainer starts it
def test_data_errors_reach_stderr_when_stdout_is_devnull(b0, v2_cache, monkeypatch, tmp_path, capfd, ctx):  # noqa: F811
    """Ranks > 0 have no stdout; the run gate counts these markers in the console log, which has their stderr."""
    v2on(B, monkeypatch, v2_cache)
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a case")
    ds = B.CacheV2Dataset([str(bad)], (32, 32, 32), 1, True, 0.5)
    broken = B.CacheV2Dataset([str(v2_cache["base"] / f"{v2_cache['train_ids'][0]}.pt")], (32, 32, 32), 1, True, 0.5)
    broken.psize = None                                       # any error after the read
    with open(os.devnull, "w") as null:
        monkeypatch.setattr(sys, "stdout", null)
        for d in (ds, broken):
            try:
                next(iter(torch.utils.data.DataLoader(d, num_workers=int(ctx is not None), multiprocessing_context=ctx)))
            except Exception:                                 # `broken` cannot build its zero patch either
                pass
    err = capfd.readouterr().err
    assert f"[load err] {bad}: " in err and "[getitem err]: " in err
