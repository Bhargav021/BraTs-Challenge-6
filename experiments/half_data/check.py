"""Are the downloaded half-data folds valid and complete? Reads run.json and file names only, never a score (CARD.md rule 2).

usage: PYTHONPATH=$PWD:$PWD/Evals python experiments/half_data/check.py [HF0 HF1 ...]     (default: all five)
"""
import importlib.util
import json
import sys
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("half_stats", HERE / "stats.py")
HD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(HD)
S = HD.S


def problems_of(d):
    if not (d / "run.json").exists():
        return [f"{d.name}: missing"]
    m = json.loads((d / "run.json").read_text())
    fold = HD.REPO / f"configs/half_data/fold{d.name[-1]}.json"
    p0 = json.loads((HD.REPO / "experiments/probes3/runs/P0F0/run.json").read_text())
    with mock.patch.object(S, "fold_file", lambda k: fold):
        bad = S.invalid({d.name: m}, [d.name])
    bad += [f"{d.name}: {q} differs from P0" for q in ("script_sha256", "code_sha256") if m[q] != p0[q]]
    ids = set(json.loads(fold.read_text())["val_ids"])
    for sub in ("preds", "maps"):
        got = {f.stem for f in (d / sub).glob("*.npz")}
        if got != ids:
            bad.append(f"{d.name}: {sub} hold {len(got & ids)} of {len(ids)} cases")
    return bad


if __name__ == "__main__":
    fail = False
    for r in sys.argv[1:] or HD.H:
        bad = problems_of(HERE / "runs" / r)
        fail |= bool(bad)
        print(r, "VALID" if not bad else "NOT READY: " + "; ".join(bad))
    sys.exit(fail)
