"""Our 2025 scorecard vs the official BraTS 2025 PED scorer output (official_run.py): per-case per-region diffs."""
import json, sys
off, ours = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))["cases"]
NAME = {"ET": "ET", "NET": "NETC", "CC": "CC", "ED": "ED", "TC": "TC", "WT": "WT"}
for r, o in NAME.items():
    cnt = sum(ours[c][r][k] != off[c][o][k] for c in off for k in ("n_tp", "n_fp"))
    dd = max(abs(ours[c][r]["dice"] - off[c][o]["dice"]) for c in off)
    dn = max(abs(ours[c][r]["nsd"] - off[c][o]["nsd10"]) for c in off)
    dh = max(abs(ours[c][r]["hd95"] - off[c][o]["hd95"]) for c in off)
    print(f"{r:4} TP/FP mismatches {cnt} | max |diff| dice {dd:.1e} nsd(1 mm) {dn:.1e} hd95 {dh:.2f} mm   ({len(off)} cases)")
