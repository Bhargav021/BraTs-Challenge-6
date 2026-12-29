"""G1 / N1 gate / G2 of PROBE-PROTOCOL.md on synthetic features and tiny volumes."""
import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src import probe_linear as pl


def pooled_set(n, signal, rng):
    """pooled features (dims 0..59, 20 per class, carry presence when `signal`), gt_vox, pred_vox unrelated to GT."""
    y = np.stack([rng.permutation(np.arange(n) % 2) for _ in range(3)], 1)
    x = rng.normal(size=(n, 320))
    x[:, :60] += signal * np.repeat(y, 20, 1)
    gt, pred = np.zeros((n, 5), int), rng.integers(0, 500, (n, 5))
    gt[:, list(pl.GATED)] = y * 100
    return {"pooled": x.astype(np.float32), "gt_vox": gt, "pred_vox": pred}


def test_auc_equals_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 2, 60), rng.integers(0, 6, 60)
    assert pl.auc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert np.isnan(pl.auc(np.ones(5), np.arange(5)))


def test_planted_presence_passes_and_noise_does_not():
    rng = np.random.default_rng(2)
    res, score = pl.g1_auc(pooled_set(120, 3, rng), pooled_set(39, 3, rng))
    assert res["mean_auc"] > 0.97 and res["pass"] and res["ci95"][0] > 0 and score.shape == (39, 3)
    res, _ = pl.g1_auc(pooled_set(120, 0, rng), pooled_set(39, 0, rng))
    assert not res["pass"]


def test_speck_only_cases_are_left_out_of_fit_and_auc():
    rng = np.random.default_rng(3)
    tr, va = pooled_set(60, 1, rng), pooled_set(30, 1, rng)
    clean, _ = pl.g1_auc(tr, va)
    spk = {k: v[:6].copy() for k, v in pooled_set(6, 0, rng).items()}
    spk["gt_vox"][:] = 10                          # 1..10 voxels: neither present nor absent
    spk["pooled"][:, :3] = 1e3                     # would wreck both the fit and the ranking if used
    both = [{k: np.concatenate([d[k], spk[k]]) for k in d} for d in (tr, va)]
    res, _ = pl.g1_auc(*both)
    for c in ("ET", "CC", "ED"):
        assert res["classes"][c]["auc"] == clean["classes"][c]["auc"]
        assert (res["classes"][c]["n_train"], res["classes"][c]["n_val"]) == (60, 30)


def test_threshold_maximises_the_ratio_of_sums_mean():
    """Simulated class: P = presence probability, d = mean score when present and emitted. Expected mean score of
    'emit iff P > t' = sum of emitted P*d / (emitted cases + expected present cases not emitted)."""
    p, d = np.random.default_rng(4).beta(.6, .6, 4000), .7

    def mean(t):
        e = p > t
        return p[e].sum() * d / (e.sum() + p[~e].sum())

    m = mean(0.)                                  # ungated mean: what the N1 rule uses
    assert mean(pl.threshold(m, d)) > m           # so the rule, one step from it, already improves the mean
    for _ in range(50):
        m = mean(pl.threshold(m, d))              # at the mean it produces itself, the threshold is the optimum
    t = pl.threshold(m, d)
    assert all(mean(t) >= mean(u) for u in np.linspace(0, .99, 500))
    assert mean(t) > mean(t - .1) and mean(t) > mean(t + .1)


def gate_inputs(n=39):
    rng = np.random.default_rng(5)
    present = rng.random((n, 3)) < .5
    score = 3. * present + rng.normal(size=(n, 3))
    emitted = np.ones((n, 3), bool)
    return score, present, emitted, np.where(present, rng.uniform(.5, .9, (n, 3)), 0.)


def test_gate_folds_and_rule():
    score, present, emitted, s = gate_inputs()
    keep, folds = pl.fit_gate(score, present, emitted, s)
    held = [f["held_out"] for f in folds]
    want = np.array_split(np.random.default_rng(0).permutation(39), 5)
    assert all(np.array_equal(h, w) for h, w in zip(held, want))
    assert keep[present].mean() > keep[~present].mean() + .5
    for f in folds:
        fit = np.setdiff1d(np.arange(39), f["held_out"])
        for j, c in enumerate(("ET", "CC", "ED")):
            r = f["classes"][c]
            assert r["m"] == pytest.approx(s[fit, j].mean())
            assert r["d"] == pytest.approx(s[fit, j][present[fit, j]].mean())
            assert r["threshold"] == pytest.approx(r["m"] / (r["m"] + r["d"]))
            assert np.array_equal(keep[f["held_out"], j], np.array(r["p"]) > r["threshold"])


def test_held_out_labels_do_not_change_their_own_gate():
    score, present, emitted, s = gate_inputs()
    keep, folds = pl.fit_gate(score, present, emitted, s)
    h = folds[2]["held_out"]
    present2, s2 = present.copy(), s.copy()
    present2[h], s2[h] = ~present[h], 1 - s[h]
    keep2, folds2 = pl.fit_gate(score, present2, emitted, s2)
    assert np.array_equal(keep[h], keep2[h]) and folds[2] == folds2[2]
    assert folds[0] != folds2[0]                  # the other folds do use those labels


def test_class_that_cannot_be_fitted_stays_ungated():
    score, present, emitted, s = gate_inputs()
    present[:, 0] = True                          # one label only
    s[:, 1] = 0                                   # m + d = 0
    s[::2, 2] = np.nan                            # not-scored cases are skipped, not counted as 0
    keep, folds = pl.fit_gate(score, present, emitted, s)
    assert keep[:, :2].all() and not keep[:, 2].all()
    assert all("ungated" in f["classes"][c] for f in folds for c in ("ET", "CC"))
    fit = np.setdiff1d(np.arange(39), folds[0]["held_out"])
    assert folds[0]["classes"]["ED"]["m"] == pytest.approx(np.nanmean(s[fit, 2]))


def test_relabel_mapping():
    m = np.arange(5, dtype=np.uint8)
    assert pl.relabel(m, [1]).tolist() == [0, 2, 2, 3, 4]
    assert pl.relabel(m, [1, 3, 4]).tolist() == [0, 2, 2, 2, 0]
    assert pl.relabel(m, []).tolist() == m.tolist()


def volume(gt_labels, pred_labels):
    """12^3 maps: one 3^3 cube per label at a fixed place, on a NET slab present in both maps."""
    out = []
    for labs in (gt_labels, pred_labels):
        v = np.zeros((12, 12, 12), np.uint8)
        v[1:11, 1:11, 1:4] = 2
        for c in labs:
            v[1:4, 3 * c - 2:3 * c + 1 if c < 4 else 12, 5:8] = c
        out.append(v)
    return out


def write_preds(d, present, emitted, **extra):
    """One npz per case; returns the voxel counts per label."""
    d.mkdir(parents=True)
    gv, pv = [], []
    for i, (g, p) in enumerate(zip(present, emitted)):
        gt, pred = volume(*[[k for k, on in zip(pl.GATED, x) if on] for x in (g, p)])
        np.savez(d / f"c{i:02d}.npz", gt=gt, pred_post=pred, spacing=np.ones(3), **{k: v[i] for k, v in extra.items()})
        gv.append(np.bincount(gt.ravel(), minlength=5))
        pv.append(np.bincount(pred.ravel(), minlength=5))
    return np.array(gv), np.array(pv)


def test_score_map_matches_evaluate_on_the_uncropped_volume(tmp_path):
    from src.metrics.evaluate import CKPT_METRICS, score_case
    write_preds(tmp_path / "v", [[1, 0, 1]], [[1, 1, 1]])
    f = tmp_path / "v" / "c00.npz"
    z = np.load(f)
    for drop in ([], [3], [1, 4]):
        want = score_case(z["gt"], pl.relabel(z["pred_post"], drop))
        assert pl._score((f, drop)) == {r: {k: want[r][k] for k in CKPT_METRICS} for r in want}


def test_gate_result_improves_score_and_counts_presence(tmp_path):
    rng = np.random.default_rng(6)
    present = np.stack([rng.permutation(np.arange(20) % 2) for _ in range(3)], 1).astype(bool)
    write_preds(tmp_path / "v", present, np.ones((20, 3), bool))
    f = tmp_path / "v" / "c00.npz"               # c00: ED becomes a 5-voxel speck, so it is in neither count
    z = dict(np.load(f))
    z["gt"][z["gt"] == 4] = 0
    z["gt"][11, 11, 7:12] = 4
    np.savez(f, **z)
    n_absent = (~present).sum(0) - [0, 0, not present[0, 2]]
    score = 4. * present + rng.normal(size=(20, 3)) * .1
    res = pl.run_gate(tmp_path / "v", {f"c{i:02d}": s for i, s in enumerate(score)})
    assert res["diff"] > 0 and res["ci95"][0] > 0 and res["pass"] and res["n"] == 20
    assert res["diff"] == pytest.approx(res["score_gated"] - res["score_ungated"])
    for j, c in enumerate(("ET", "CC", "ED")):
        assert res["presence"][c]["before"] == {"fp": n_absent[j], "fn": 0}
        assert res["presence"][c]["after"]["fp"] == 0
    with pytest.raises(SystemExit):
        pl.run_gate(tmp_path / "v", {"c00": score[0]})


def write_features(d, ids, present, gt_vox, pred_vox, rng, sep=None):
    """Feature files; `sep` = {feature set: shift of CC and ED voxels in its first channel}."""
    d.mkdir(parents=True)
    for i, cid in enumerate(ids):
        lab = np.repeat(np.arange(1, 5), 12).astype(np.uint8)
        feats = {f: rng.normal(size=(len(lab), 6 if f != "raw" else 12)) for f in pl.FEATS}
        for f, shift in (sep or {}).items():
            feats[f][:, 0] += shift * (lab > 2)
        x = rng.normal(size=320)
        x[:60] += 4 * np.repeat(present[i], 20)
        np.savez(d / f"{cid}.npz", pooled=x.astype(np.float32), present=np.asarray(present[i], float), gt_vox=gt_vox[i],
                 pred_vox=pred_vox[i], vox_label=lab, **{f"vox_{k}": v.astype(np.float16) for k, v in feats.items()})


@pytest.fixture
def dirs(tmp_path):
    rng = np.random.default_rng(7)
    pres = [np.stack([rng.permutation(np.arange(n) % 2) for _ in range(3)], 1).astype(bool) for n in (40, 15)]
    logits = 6. * pres[1] - 3 + rng.normal(size=(15, 3)) * .1
    gv, pv = write_preds(tmp_path / "V", pres[1], np.ones((15, 3), bool), presence=1 / (1 + np.exp(-logits)))
    sep = {"dec1": 1.6, "dec3": 6.}
    write_features(tmp_path / "F/train", [f"t{i:02d}" for i in range(40)], pres[0], pres[0]
                   @ np.eye(5, dtype=int)[list(pl.GATED)] * 100, np.full((40, 5), 9), rng, sep)
    write_features(tmp_path / "F/val", [f"c{i:02d}" for i in range(15)], pres[1], gv, pv, rng, sep)
    return tmp_path


def run_cli(tmp, *args):
    assert pl.main([*args, "--out", str(tmp / "o.json")]) == 0
    return json.loads((tmp / "o.json").read_text())


def test_g2_case_weights():
    lab, case = np.array([3] * 6 + [2] * 10), np.array([0] * 5 + [1] + [0] * 4 + [2] * 6)
    w = pl.case_weights(lab, case)
    assert w[:5].sum() == pytest.approx(w[5]) and w[6:10].sum() == pytest.approx(w[10:].sum())
    assert w[lab == 3].sum() == pytest.approx(6) and w[lab == 2].sum() == pytest.approx(10)


def test_g2_verdicts_at_the_protocol_limits():
    assert [pl.verdict(a) for a in (.85, .8499, .75, .7499)] == ["separable", "undecided", "undecided", "not separable"]


def test_cli_g2(dirs, capsys):
    r = run_cli(dirs, "g2", "--features", str(dirs / "F"))
    assert "PROBE-PROTOCOL" in r["protocol"] and set(r["pairs"]) == {"CC_vs_NET", "ED_vs_NET"}
    for v in r["pairs"].values():
        assert set(v["features"]) == set(pl.FEATS) and v["best_stage"] == "dec3" and v["verdict"] == "separable"
        assert .75 < v["features"]["dec1"]["auc"] < .97 and v["features"]["raw"]["auc"] < .7
        lo, hi = v["features"]["dec1"]["ci95"]
        assert lo < v["features"]["dec1"]["auc"] < hi
        assert (v["n_train_vox"], v["n_val_vox"], v["n_train_cases"], v["n_val_cases"]) == (960, 360, 40, 15)
    assert "dec3" in capsys.readouterr().out


def test_g2_train_cap_is_deterministic(dirs, monkeypatch):
    monkeypatch.setattr(pl, "TRAIN_CAP", 100)
    a = pl.g2(dirs / "F")
    assert all(v["n_train_vox"] == 100 for v in a.values()) and a == pl.g2(dirs / "F")


def test_cli_g1(dirs, capsys):
    r = run_cli(dirs, "g1", "--features", str(dirs / "F"), "--preds", str(dirs / "V"))
    assert "PROBE-PROTOCOL" in r["protocol"] and r["g1"]["pass"] and r["gate"]["pass"]
    assert (r["n_train"], r["n_val"], r["gate"]["n"]) == (40, 15, 15)
    assert "ED" in capsys.readouterr().out


def test_cli_gate(dirs, capsys):
    r = run_cli(dirs, "gate", "--preds", str(dirs / "V"))
    assert "PROBE-PROTOCOL" in r["protocol"] and r["gate"]["pass"]
    assert all(v["after"]["fp"] == 0 for v in r["gate"]["presence"].values())
    assert "ED" in capsys.readouterr().out
