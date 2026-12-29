"""Local re-score of the 11 Kaggle snapshot predictions (strict, D-018) vs the Kaggle scorecards; argmax check."""
import json
from pathlib import Path

if __name__ == "__main__":
    from src.metrics.evaluate import score_run
    S = Path("experiments/b0/selection_d018/sel")
    loc = {}
    for e in range(50, 101, 5):
        d = S / f"ep{e:03d}"
        l = score_run(d / "preds", "pred_post")["summary"]["checkpoint_score"]
        k = json.load(open(d / "scorecard.json"))["summary"]["checkpoint_score"]
        loc[e] = l
        print(f"ep{e:03d} local {l:.12f} kaggle {k:.12f} diff {abs(l - k):.1e}", flush=True)
    print("local argmax ep%03d, kaggle winner ep%03d" % (max(loc, key=loc.get), json.load(open(S / "selection.json"))["winner"]))
