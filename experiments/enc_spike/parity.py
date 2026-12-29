import sys, torch; sys.path[:0] = [sys.argv[2], sys.argv[3]]; torch.set_num_threads(2)
from resenc_spike import *
sd = torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True)["network_weights"]
m = ResEncL(1); print("loaded, left over:", load_mae(m, sd)); print("params M", sum(p.numel() for p in ResEncL(4).parameters()) / 1e6)
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
o = ResidualEncoderUNet(1, 6, list(FEATS), nn.Conv3d, 3, [1, 2, 2, 2, 2, 2], list(BLOCKS), 1, [1] * 5, conv_bias=True, norm_op=nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True}, nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True})
print(o.encoder.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=False))
x = torch.randn(1, 1, 64, 64, 64)
with torch.no_grad():
    for a, b in zip(m.encode(x), o.encoder(x)): print(tuple(a.shape), float((a - b).abs().max()), float(b.abs().max()))
