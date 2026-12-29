"""b2 task 1 + 5: numeric checks on a synthetic problem. Classes 0 BG, 1 ET, 2 NET, 3 CC, 4 ED; prior like the data but BG shortened."""
import json, sys
from pathlib import Path
import torch, torch.nn.functional as F, math
torch.set_num_threads(1)
PI = torch.tensor([.80, .024, .146, .0108, .0192]); LP = torch.log(PI[1:] / PI[1:].sum())
MU = torch.tensor([[0., 0], [2.6, 1.5], [2.4, 0], [2.4, -1.3], [1.3, -1.6]]); SD = torch.tensor([1., .7, .9, .7, .8])
def data(n, seed):
    g = torch.Generator().manual_seed(seed); y = torch.multinomial(PI, n, True, generator=g)
    return MU[y] + SD[y, None] * torch.randn(n, 2, generator=g), y
def bayes(x):
    return F.softmax(PI.log() - 2 * SD.log() - ((x[:, None] - MU) ** 2).sum(-1) / (2 * SD ** 2), 1)
def dice(z, y):
    p = F.softmax(z, 1)[:, 1:]; g = F.one_hot(y, 5)[:, 1:].float(); return 1 - (2 * (p * g).sum(0) / (p.sum(0) + g.sum(0))).mean()
def bal(u, y):
    l = F.log_softmax(u, 1); return torch.stack([-l[y == k, k - 1].mean() for k in range(1, 5)]).mean()
def out5(o, dec):   # decoupled: o0 = tumour logit t, o1..4 = conditional logits u; z0 = 0, zk = t + log softmax(u)
    return o if not dec else torch.cat([0 * o[:, :1], o[:, :1] + F.log_softmax(o[:, 1:], 1)], 1)
X, Y = data(5000, 0); Xt, Yt = data(60000, 1)
def run(cap, use_dice, name, dec=False):
    torch.manual_seed(0); H = 64
    net = torch.nn.Linear(2, 5) if cap == "linear" else torch.nn.Sequential(torch.nn.Linear(2, H), torch.nn.ReLU(), torch.nn.Linear(H, H), torch.nn.ReLU(), torch.nn.Linear(H, 5))
    N = 250 if cap == "mlp" else 1200; opt = torch.optim.Adam(net.parameters(), .02 if cap == "mlp" else .1); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, N)
    for _ in range(N):
        z = out5(net(X), dec); L = F.cross_entropy(z, Y) + (dice(z, Y) if use_dice else 0)
        if name: L = L + bal(z[:, 1:] - (LP if name == "adj" else 0), Y)
        opt.zero_grad(); L.backward(); opt.step(); sch.step()
    with torch.no_grad(): z = out5(net(Xt), dec)
    return z
def met(z):
    t = Yt > 0; p = F.softmax(z, 1); h = z.argmax(1); q = F.log_softmax(z[t][:, 1:], 1); yt = Yt[t] - 1
    b = torch.stack([(2 * ((h == k) & (Yt == k)).sum() / ((h == k).sum() + (Yt == k).sum())) for k in range(1, 5)])
    wt = 2 * ((h > 0) & t).sum() / ((h > 0).sum() + t.sum())
    return {"softvol/true ET,NET,CC,ED": [round(float(p[:, k].mean() / (Yt == k).float().mean()), 2) for k in range(1, 5)], "hardvol": [round(float((h == k).float().mean() / (Yt == k).float().mean()), 2) for k in range(1, 5)],
            "cond_NLL": round(float(-q[torch.arange(len(yt)), yt].mean()), 4), "tumour_vol": round(float(p[:, 1:].sum() / t.sum()), 3), "tumour_NLL": round(float(F.binary_cross_entropy(p[:, 1:].sum(1).clamp(1e-7, 1 - 1e-7), t.float())), 4),
            "Dice": [round(float(v), 3) for v in b], "WT_dice": round(float(wt), 4)}
R = {"bayes": met(bayes(Xt).log())}
for cap in ("mlp", "linear"):
    for dc in (False, True):
        for name in (None, "raw", "adj"):
            for dec in ((False, True) if name else (False,)):
                z = run(cap, dc, name, dec); key = f"{cap} CE{'+Dice' if dc else ''}{'+' + name if name else ''}{' decoupled' if dec else ''}"; R[key] = met(z)
                if name == "raw":
                    for tau in (1.,):
                        # tumour mass kept: subtract offset, then restore logsumexp of the tissue logits
                        zz = z[:, 1:] + tau * LP; zz = zz - zz.logsumexp(1, keepdim=True) + z[:, 1:].logsumexp(1, keepdim=True)
                        R[key + " post-hoc"] = met(torch.cat([z[:, :1], zz], 1))
                    if cap == "mlp" and not dc and not dec:   # pure identity check: effective weights of CE + naming
                        pass
# exact optimum check: pure balanced CE on Bayes => p/pi
b = bayes(Xt)[:, 1:]; b = b / b.sum(1, keepdim=True); s = (b.log() - LP).clone(); u = b.log().clone()
R["identity"] = {"balanced CE at log p - log pi (theory optimum)": float(bal(s[Yt > 0], Yt[Yt > 0])), "at log p": float(bal(u[Yt > 0], Yt[Yt > 0])), "adjusted loss at z=log p": float(bal(u[Yt > 0] - LP, Yt[Yt > 0]))}
# output-layer coupling: one step on naming loss only
torch.manual_seed(0); z = torch.randn(6, 5, dtype=torch.double) * 2; y = torch.randint(1, 5, (6,)); z.requires_grad_(True)
G, = torch.autograd.grad(F.cross_entropy(z[:, 1:], y - 1, reduction="sum"), z); lo = lambda z: z[:, 1:].logsumexp(1) - z[:, 0]
q = F.softmax(z[:, 1:], 1); e = 1e-6; R["dlogit_ptumour"] = {"numeric/eta": ((lo(z - e * G) - lo(z)) / e).tolist(), "q_y - sum q^2": (q[torch.arange(6), y - 1] - (q ** 2).sum(1)).tolist()}
# task 5: gradients wrt voxel logits, Dice / log-volume / CE
z1 = torch.randn(8, dtype=torch.double).requires_grad_(True); gt = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0.], dtype=torch.double); p = z1.sigmoid(); I, P, V = (p * gt).sum(), p.sum(), gt.sum(); D = 2 * I / (P + V)
a1, = torch.autograd.grad(1 - D, p, retain_graph=True); a2, = torch.autograd.grad((P / V).log() ** 2, p, retain_graph=True); a3, = torch.autograd.grad(F.binary_cross_entropy_with_logits(z1, gt, reduction="sum"), z1)
R["grad"] = {"dice err": float((a1 - (D - 2 * gt) / (P + V)).abs().max()), "vol err": float((a2 - 2 * (P / V).log() / P).abs().max()), "CE bias grad - (P-V)": (a3.sum() - (P - V)).abs().item()}
# soft Dice is volume biased where the image is ambiguous: 1000 voxels, 200 sure, 800 with p = .35; best constant assignment a for the ambiguous
a = torch.linspace(0, 1, 101); TP = 200 + .35 * 800 * a; PV = 200 + 800 * a; VV = 200 + .35 * 800; dd = 2 * TP / (PV + VV); j = int(dd.argmax()); R["dice volume bias"] = {"best a": float(a[j]), "pred/true vol": float(PV[j] / VV)}
for k, v in R.items(): print(k, v)
Path(__file__).with_suffix(".json").write_text(json.dumps(R, indent=1))
