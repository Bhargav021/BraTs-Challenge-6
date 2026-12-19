import json

import pytest
import torch

from src.data import preprocess as pp
from test_bratsv18 import brats_mod  # noqa: F401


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
