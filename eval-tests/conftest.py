import importlib.util
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def v2_cache(tmp_path):
    """Tiny cache v2: 6 labelled cases (train 1-4, val 5-6) + 1 unlabeled, base/ and clahe/ dirs, locked splits file."""
    spec = importlib.util.spec_from_file_location("_pp_cases", ROOT / "tests/test_preprocess.py")
    tp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp)
    raw, base, clahe = (tmp_path / n for n in ("raw", "base", "clahe"))
    for d in (raw, base, clahe):
        d.mkdir()
    ids = [f"BraTS-PED-{i:05d}-000" for i in (1, 2, 3, 4, 5, 6, 9999)]
    for cid in ids:
        d, _ = tp.make_case(raw, cid=cid, with_seg=cid != ids[-1])
        case = tp.pp.build_case(d, tp.CFG)
        torch.save(case, base / f"{cid}.pt")
        torch.save(tp.pp.clahe_channels(case, tp.CFG), clahe / f"{cid}.pt")
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train_ids": ids[:4], "val_ids": ids[4:6]}))
    return dict(base=base, clahe=clahe, splits=splits, train_ids=ids[:4], val_ids=ids[4:6], unlabeled_id=ids[-1])
