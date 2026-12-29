"""THROWAWAY spike: ResEnc-L U-Net (nnU-Net), key names of the OpenMind MAE encoder."""
import torch, torch.nn as nn, torch.nn.functional as F
FEATS, BLOCKS = (32, 64, 128, 256, 320, 320), (1, 3, 4, 6, 6, 6)

class CN(nn.Module):
    def __init__(s, i, o, k=3, st=1, act=True):
        super().__init__(); s.conv = nn.Conv3d(i, o, k, st, k // 2, bias=True if k == 3 else False); s.norm = nn.InstanceNorm3d(o, eps=1e-5, affine=True); s.act = act
    def forward(s, x):
        x = s.norm(s.conv(x)); return F.leaky_relu(x, 0.01) if s.act else x

class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__(); s.conv1, s.conv2 = CN(i, o, 3, st), CN(o, o, act=False)
        s.skip = nn.Sequential(nn.AvgPool3d(st, st) if st > 1 else nn.Identity(), CN(i, o, 1, act=False)) if (i != o or st > 1) and i != o else (nn.Sequential(nn.AvgPool3d(st, st)) if st > 1 else nn.Identity())
    def forward(s, x): return F.leaky_relu(s.conv2(s.conv1(x)) + s.skip(x), 0.01)

class ResEncL(nn.Module):
    def __init__(s, in_ch=4, nc=5):
        super().__init__(); s.stem = CN(in_ch, 32); c, st = 32, []
        for i, (f, n) in enumerate(zip(FEATS, BLOCKS)):
            st.append(nn.ModuleDict({"blocks": nn.Sequential(*[Block(c if j == 0 else f, f, 2 if i and j == 0 else 1) for j in range(n)])})); c = f
        s.stages = nn.ModuleList(st); r = range(4, -1, -1)
        s.up = nn.ModuleList(nn.ConvTranspose3d(FEATS[i + 1], FEATS[i], 2, 2) for i in r)
        s.dec = nn.ModuleList(CN(2 * FEATS[i], FEATS[i]) for i in r)
        s.seg = nn.ModuleList(nn.Conv3d(FEATS[i], nc, 1) for i in r)
    def encode(s, x):
        x, sk = s.stem(x), []
        for t in s.stages: x = t["blocks"](x); sk.append(x)
        return sk
    def forward(s, x):
        sk = s.encode(x); x, out = sk.pop(), []
        for u, d, g in zip(s.up, s.dec, s.seg): x = d(torch.cat([u(x), sk.pop()], 1)); out.append(g(x))
        return out[::-1]

def load_mae(m, sd):
    """Encoder only. The 1-channel stem filter is copied to every input channel and divided by their number."""
    own, new = m.state_dict(), {}
    for k in own:
        if not k.startswith(("stem.", "stages.")): continue
        src = "encoder." + (k.replace("stem.", "stem.convs.0.") if k.startswith("stem.") else k)
        v = sd[src]
        new[k] = v.repeat(1, own[k].shape[1], 1, 1, 1) / own[k].shape[1] if k == "stem.conv.weight" else v
        assert new[k].shape == own[k].shape, (k, new[k].shape, own[k].shape)
    used = {("encoder." + (k.replace("stem.", "stem.convs.0.") if k.startswith("stem.") else k)) for k in new}
    left = [k for k in sd if k.startswith("encoder.") and "all_modules" not in k and k not in used]
    m.load_state_dict(new, strict=False); return len(new), left
