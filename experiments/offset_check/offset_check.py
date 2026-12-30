"""ED and ET offsets on other networks (CARD.md). Run from the repo root: python experiments/offset_check/offset_check.py veto|half"""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cut_fix"))
import cut_fix as C  # sets one thread
import numpy as np

CANDIDATES = [("ED", 4, 1.5), ("ET", 1, -1.5)]  # judged separately, never combined
FA_COL = {1: 0, 4: 2}  # tissue -> column of the (ET, CC, ED) false-alarm flags


def offset(logp, raw, tissue, shift):
    new = raw.copy()
    if shift > 0:
        q = logp[1:].copy()
        q[tissue - 1] += shift
        new[(raw > 0) & (q.argmax(0) == tissue - 1)] = tissue
    elif shift < 0:  # only voxels of this tissue can change name; 1:4 leaves ED out, so ET never becomes ED
        r = raw == tissue
        q = logp[1:4, r]
        q[tissue - 1] += shift
        new[r] = q.argmax(0) + 1
    return new


def verdict(lower, fa, fa_base):
    return "PASS" if lower > 0 and fa - fa_base <= 2 else "FAIL"


def half_maps(runs):
    for k in range(5):
        d = Path(runs) / f"HF{k}"
        if not (d / "run.json").is_file() or json.loads((d / "run.json").read_text()).get("status") != "completed":
            raise SystemExit(f"[offset_check] refused: HF{k} is not complete; all five half-data runs must be")
        if not (d / "scored.sha256").is_file():
            raise SystemExit(f"[offset_check] refused: HF{k} is not officially scored yet (experiments/half_data/score.sh)")
    files = sorted(Path(runs).glob("HF[0-4]/maps/*.npz"))
    if not len(files) == len({f.stem for f in files}) == 259:
        raise SystemExit(f"[offset_check] refused: {len(files)} maps, {len({f.stem for f in files})} distinct patients; need 259 of each")
    return files


def load(_, path):
    z = np.load(path)
    q = z["p"].astype(np.float32)
    return z, np.log(np.clip(q / np.maximum(q.sum(0), 1e-12), 1e-7, None))


# cut_fix.score does the cropping, D-019, strict scoring and false alarms; hand it our loader and our renaming (no brightness rule)
C.maps = load
C.rename = lambda logp, raw, x, tissue, shift, rule: offset(logp, raw, tissue, shift)


def score_all(files):
    """(patients, settings, regions, metrics) and (patients, settings, ET/CC/ED false alarm); setting 0 is the baseline."""
    pairs = [(4, 0)] + [(t, s) for _, t, s in CANDIDATES]
    R = [C.score(("P0", None, f, None, pairs)) for f in files]
    return np.array([r[0] for r in R], float), np.array([r[1] for r in R])


def report(V, F):
    al = np.arange(len(V))
    for j, name in enumerate(["baseline"] + [f"{n} {s:+}" for n, _, s in CANDIDATES]):
        C.show(name, V[:, j], F[:, j])
    return al, [C.sc(V[:, j], al) - C.sc(V[:, 0], al) for j in range(V.shape[1])]


def veto():
    files = sorted((HERE.parent / "probes2/probs/R1").glob("*.npz"))
    assert len(files) == 39
    V, F = score_all(files)
    print("second network R1, 39 patients (a second network, not new patients)")
    _, d = report(V, F)
    for j, (name, t, _) in enumerate(CANDIDATES, 1):
        print(f"{name} change ckpt {d[j][0]:+.5f} rare {d[j][1]:+.5f} false-alarm cases {F[:, 0, FA_COL[t]].sum()} -> {F[:, j, FA_COL[t]].sum()}")
        print(f"VETO {name} {'KEEP' if d[j][1] >= 0 else 'DROP'}")


def half():
    files = half_maps(HERE.parent / "half_data/runs")  # refuses before anything is read
    kept = dict(re.findall(r"^VETO (ED|ET) (KEEP|DROP)$", (HERE / "veto.log").read_text(), re.M))
    assert set(kept) == {"ED", "ET"}, "veto.log has no decision for both candidates"
    V, F = score_all(files)
    print("half-data networks HF0..HF4, 259 patients (new networks, not new patients)")
    al, d = report(V, F)
    boot = np.random.default_rng(0).integers(0, len(al), (10000, len(al)))
    for j, (name, t, _) in enumerate(CANDIDATES, 1):
        if kept[name] == "DROP":
            print(f"{name}: dropped by the veto, not judged")
            continue
        lo, hi = np.percentile([C.sc(V[:, j], i)[1] - C.sc(V[:, 0], i)[1] for i in boot], [1.25, 98.75])
        fa, base = F[:, j, FA_COL[t]].sum(), F[:, 0, FA_COL[t]].sum()
        print(f"{name} rare change {d[j][1]:+.4f}  97.5% [{lo:+.5f}, {hi:+.5f}] false-alarm cases {base} -> {fa}  {verdict(lo, fa, base)}")


if __name__ == "__main__":
    C.B.apply_recipe("b0")
    {"veto": veto, "half": half}[sys.argv[1]]()
