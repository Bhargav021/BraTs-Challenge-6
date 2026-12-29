"""nnU-Net ResEnc-L U-Net (arm E, PROBE-PROTOCOL-3) in the output contract of plain_unet.PlainUNet, and the strict loader
for the OpenMind MAE encoder (MIC-DKFZ/ResEncL-OpenMind-MAE). Encoder parity with dynamic_network_architectures: 0.0
difference (experiments/enc_spike/parity.py). Module names `enc`, `dec`, `d1` are PlainUNet's: the feature dump hooks them.
"""
import re
from collections import OrderedDict

import torch
import torch.nn as nn

FEATS, BLOCKS = (32, 64, 128, 256, 320, 320), (1, 3, 4, 6, 6, 6)
ENCODER = ("stem.", "enc.")   # parameter-name prefixes of the pretrained part


def _conv(cin, cout, k=3, stride=1, act=True):
    m = OrderedDict(conv=nn.Conv3d(cin, cout, k, stride, k // 2, bias=k > 1), norm=nn.InstanceNorm3d(cout, eps=1e-5, affine=True))
    if act:
        m["act"] = nn.LeakyReLU(0.01, inplace=True)
    return nn.Sequential(m)


class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1, self.conv2 = _conv(cin, cout, stride=stride), _conv(cout, cout, act=False)
        # nnU-Net pools, then projects; only a strided block changes the width here
        self.skip = nn.Sequential(*[nn.AvgPool3d(stride)] * (stride > 1), *[_conv(cin, cout, 1, act=False)] * (cin != cout))
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class ResEncUNet(nn.Module):
    def __init__(self, in_ch=4, nc=5):
        super().__init__()
        n = len(FEATS)
        self.stem = _conv(in_ch, FEATS[0])
        self.enc = nn.ModuleList(nn.Sequential(*(_Block(ci if j == 0 else c, c, 2 if i and j == 0 else 1) for j in range(b)))
                                 for i, (ci, c, b) in enumerate(zip(FEATS[:1] + FEATS, FEATS, BLOCKS)))
        self.up = nn.ModuleList(nn.ConvTranspose3d(FEATS[i + 1], FEATS[i], 2, 2) for i in reversed(range(n - 1)))
        self.dec = nn.ModuleList(_conv(2 * FEATS[i], FEATS[i]) for i in reversed(range(n - 1)))
        self.seg = nn.ModuleList(nn.Conv3d(FEATS[i], nc, 1) for i in reversed(range(n - 2)))   # none on the deepest stage
        self.wt_head = nn.Conv3d(FEATS[0], 1, 1)
        self.pres = None
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, a=1e-2)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @property
    def d1(self):
        return self.dec[-1]

    def forward(self, x, lbl=None):
        x, skips = self.stem(x), []
        for e in self.enc:
            x = e(x)
            skips.append(x)
        skips.pop()
        cls, last = [], len(self.dec) - 1
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            x = dec(torch.cat([up(x), skips.pop()], 1))
            if j and (self.training or j == last):
                cls.append(self.seg[j - 1](x))
        wt = self.wt_head(x)
        if self.training:
            return (wt, cls[::-1]), {}   # full resolution first
        return wt, cls[-1]


def load_encoder(model, path):
    """Load every encoder tensor of the pretrained file or raise, before anything is written. The 1-channel stem filter is
    copied to all input channels and divided by their number. Returns the number of tensors."""
    sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["network_weights"]
    src = {k: v for k, v in sd.items() if k.startswith("encoder.") and ".all_modules." not in k}   # all_modules: aliases
    own = {k: v for k, v in model.state_dict().items() if k.startswith(ENCODER)}
    name = {k: re.sub(r"^enc\.(\d+)\.", r"encoder.stages.\1.blocks.", k).replace("stem.", "encoder.stem.convs.0.", 1) for k in own}
    if diff := sorted(set(name.values()) ^ set(src)):
        raise RuntimeError(f"pretrained encoder {path}: missing or left-over tensors {diff[:5]} ({len(diff)})")
    new = {k: src[name[k]] for k in own}
    stem = new["stem.conv.weight"]
    new["stem.conv.weight"] = stem.repeat(1, (n := own["stem.conv.weight"].shape[1]), 1, 1, 1) / n
    if bad := [k for k in own if new[k].shape != own[k].shape]:
        raise RuntimeError(f"pretrained encoder {path}: wrong shape for {bad[:5]} ({len(bad)})")
    model.load_state_dict(new, strict=False)   # strict=False: the decoder is not in the file; the encoder was checked above
    return len(new)
