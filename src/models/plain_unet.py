"""nnU-Net v2 PlainConvUNet (3d_fullres BraTS plan) in the UNet3D output contract of codebase/Bratsv18.py (B0, D-014).

Encoder: per stage 2 x (conv3 -> InstanceNorm(affine) -> LeakyReLU 0.01), the first conv strided (1 in stage 0, else 2);
features min(f * 2^i, 10 f) = 32..320 at f=32; stages halve until the bottleneck edge is 4 (nnU-Net planner: 6 at 128^3).
Decoder: ConvTranspose3d(k = s = 2), concat skip, 2 conv blocks. Deep-supervision 1x1 heads on every decoder stage but the
deepest (nnU-Net weights that one 0). A 1x1 WT head on the last decoder features keeps the (wt, cls) contract.
He init (a = 1e-2), biases 0, as nnU-Net InitWeights_He.
"""
import math

import torch
import torch.nn as nn

from src.data.preprocess import grad_mag


def _block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, stride, 1), nn.InstanceNorm3d(cout, eps=1e-5, affine=True),
                         nn.LeakyReLU(0.01, inplace=True))


class PlainUNet(nn.Module):
    def __init__(self, in_ch, f=32, patch=(128, 128, 128), grad_idx=(), nc=5, presence=False):
        super().__init__()
        self.grad_idx = tuple(grad_idx)   # data-channel indices whose grad_mag the stem appends (ADR-001)
        n = int(math.log2(min(patch) // 4)) + 1
        feats = [min(f * 2 ** i, 10 * f) for i in range(n)]
        cins = [in_ch + len(self.grad_idx)] + feats[:-1]
        self.enc = nn.ModuleList(nn.Sequential(_block(ci, c, 1 if i == 0 else 2), _block(c, c))
                                 for i, (ci, c) in enumerate(zip(cins, feats)))
        self.up = nn.ModuleList(nn.ConvTranspose3d(feats[i + 1], feats[i], 2, 2) for i in reversed(range(n - 1)))
        self.dec = nn.ModuleList(nn.Sequential(_block(2 * feats[i], feats[i]), _block(feats[i], feats[i]))
                                 for i in reversed(range(n - 1)))
        self.seg = nn.ModuleList(nn.Conv3d(feats[i], nc, 1) for i in reversed(range(n - 2)))
        self.wt_head = nn.Conv3d(f, 1, 1)
        self.pres = nn.Linear(feats[-1], 3) if presence else None   # P probe: ET, CC, ED present in the patch
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, a=1e-2)
                nn.init.zeros_(m.bias)

    @property
    def d1(self):   # last decoder stage, the UNet3D name the embedding audit hooks
        return self.dec[-1]

    def encode(self, x):
        if self.grad_idx:
            x = torch.cat([x, grad_mag(x[:, list(self.grad_idx)])], 1)
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
        return skips

    def presence(self, x):
        """ET, CC, ED presence logits of a patch."""
        return self.pres(self.encode(x)[-1].mean((2, 3, 4)))

    def forward(self, x, lbl=None):
        skips = self.encode(x)
        x = skips.pop()
        aux = {} if self.pres is None or not self.training else {"presence": self.pres(x.mean((2, 3, 4)))}
        cls, last = [], len(self.dec) - 1
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            x = dec(torch.cat([up(x), skips.pop()], 1))
            if j and (self.training or j == last):
                cls.append(self.seg[j - 1](x))
        wt = self.wt_head(x)
        if self.training:
            return (wt, cls[::-1]), aux   # full resolution first, as UNet3D
        return wt, cls[-1]
