"""torchrun helper for test_bratsv18_ddp.py (not collected by pytest).

Runs the real Bratsv18.train_epoch under DDP on CPU (gloo), 2 ranks, with one fault injected on one rank, and
writes each rank's counters, a parameter hash and any error to <out>/rank<r>.json.

usage: torchrun --standalone --nproc_per_node=2 ddp_probe.py <scenario> <out_dir>
"""
import hashlib
import json
import os
import sys
import time

import torch

import Bratsv18 as b

scenario, out_dir = sys.argv[1], sys.argv[2]
# scenario -> (fault, rank, 0-based micro-batch indices)
FAULTS = {
    "healthy": (None, None, ()),
    "nan0": ("nan", 0, (1,)),
    "nan1": ("nan", 1, (1,)),
    "oomf1": ("oom_fwd", 1, (1,)),
    "oomf0x5": ("oom_fwd", 0, (0, 1, 2, 3, 4)),
    "oomb1": ("oom_bwd", 1, (1,)),
    "spike0": ("spike", 0, (5,)),
}


class _BwdOOM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        raise torch.cuda.OutOfMemoryError("injected backward OOM")


class Faulty(torch.nn.Module):
    """UNet3D whose forward raises OOM, or whose backward raises OOM, on the chosen rank and micro-batch."""

    def __init__(self, inner, fault, hit):
        super().__init__()
        self.inner, self.fault, self.hit, self.calls = inner, fault, hit, -1

    def forward(self, x, lbl=None):
        self.calls += 1
        if self.fault == "oom_fwd" and self.calls in self.hit:
            raise torch.cuda.OutOfMemoryError("injected forward OOM")
        out, aux = self.inner(x, lbl=lbl)
        if self.fault == "oom_bwd" and self.calls in self.hit:
            out = (_BwdOOM.apply(out[0]), out[1])
        return out, aux


def main():
    b._init_distributed()
    fault, frank, idx = FAULTS[scenario]
    mine = fault if frank == b.RANK else None
    b.ACCUM_STEPS = 2
    b.LOG_BATCH_INTERVAL = 0
    torch.manual_seed(100 + b.RANK)   # different data per rank, like a sharded loader
    data = [(torch.randn(1, 4, 32, 32, 32), torch.randint(0, 5, (1, 32, 32, 32))) for _ in range(8)]
    model = b._ddp(Faulty(b.UNet3D(in_ch=4, f=4, use_sigmoid=True), mine, idx))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    crit, calls = b.SegLoss(True), [-1]

    def criterion(outputs, targets):
        calls[0] += 1
        loss = crit(outputs, targets)
        if mine == "nan" and calls[0] in idx:
            return loss * float("nan")
        if mine == "spike" and calls[0] in idx:
            return loss * 1e6
        return loss

    res = {"rank": b.RANK}
    try:
        tr = b.train_epoch(model, data, opt, criterion, b._make_grad_scaler(b.DEVICE), b.DEVICE, epoch=50,
                           total_epochs=120, max_consecutive_ooms=5)
        res.update({k: tr[k] for k in ("n_up", "n_oom", "n_nonfinite", "n_grad_skip")})
        if scenario == "healthy":   # epoch-end hand-off: rank 0 validates (slow), then sends LR + stop to the rest
            if b.RANK == 0:
                time.sleep(2)
                for g in opt.param_groups:
                    g["lr"] = 1.234e-4
            mul = {"mul": 0.7 if b.RANK == 0 else 1.0}
            res["stop"] = b._sync_epoch_end(opt, mul, stop=(b.RANK == 0))
            res["lr"], res["mul"] = opt.param_groups[0]["lr"], mul["mul"]
    except BaseException as e:   # record, then fail the rank so torchrun sees it
        res["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        flat = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
        res["param_sha"] = hashlib.sha256(flat.numpy().tobytes()).hexdigest()
        with open(os.path.join(out_dir, f"rank{b.RANK}.json"), "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
