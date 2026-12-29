"""pp_tune objective (current rule on cropped pred_raw) vs evaluate.py checkpoint score on full pred_post."""
import sys
from multiprocessing import Pool
from pathlib import Path

if __name__ == "__main__":
    from src import pp_tune as T
    from src.metrics.evaluate import score_run
    d = sys.argv[1]
    fs = sorted(p for p in Path(d).glob("*.npz") if not p.name.startswith("."))
    T.B.apply_recipe("b0")
    with Pool(8, initializer=T._init, initargs=(fs,)) as pool:
        t = T.score_rules(pool, [f.stem for f in fs], [T.CURRENT])[0]
    e = score_run(d, "pred_post")["summary"]
    print(f"tuner {t:.12f} | evaluate.py {e['checkpoint_score']:.12f} | diff {abs(t - e['checkpoint_score']):.1e}")
    print("D-018 summary:", {k: round(v, 4) for k, v in e.items()})
