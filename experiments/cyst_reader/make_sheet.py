"""Blinded cyst reading sheet (CARD.md): sheet.pdf, answers.csv and key/key.csv. Run from the repo root,
PYTHONPATH=$PWD:$PWD/Evals. Refuses to run over an existing sheet, answers or key."""
import csv
import glob
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi


def pick_groups(stats, n=25):
    """stats: (id, true CC voxels, recall). -> (missed, found): the n lowest and n highest recall, ties by id."""
    el = [s for s in stats if s[1] > 50]
    missed = sorted(el, key=lambda s: (s[2], s[0]))[:n]
    found = sorted(el, key=lambda s: (-s[2], s[0]))[:n]
    if {s[0] for s in missed} & {s[0] for s in found} or missed[-1][2] >= found[-1][2]:
        raise ValueError(f"groups overlap: {len(el)} eligible cases for 2 x {n}")
    if missed[-1][2] >= 0.5:
        raise ValueError(f"a missed case has recall {missed[-1][2]:.3f}, not under 0.5")
    return missed, found


def spot(cc):
    """True CC mask (x, y, z) -> voxel on the slice (axis 2, axial in RAS) with most CC, farthest from non-CC in that slice."""
    z = int(cc.sum((0, 1)).argmax())
    depth = ndi.distance_transform_edt(np.pad(cc[:, :, z], 1))[1:-1, 1:-1]
    x, y = np.unravel_index(depth.argmax(), depth.shape)
    return int(x), int(y), z


def view(a, x, y):
    """RAS axial slice a[x, y] and a voxel on it -> (image as a radiologist reads it, (col, row) of the voxel)."""
    return a.T[::-1, ::-1], (a.shape[0] - 1 - x, a.shape[1] - 1 - y)


def shuffle(cases, seed=0):
    cases = sorted(cases)
    return [cases[i] for i in np.random.default_rng(seed).permutation(len(cases))]


PANELS = (("T2W", "t2w"), ("T1C", "t1c"), ("T1N", "t1n"), ("FLAIR", "t2f"))
INTRO = ["Cyst reading sheet", "",
         "Each page shows one spot in one brain scan, as four sequences of the same axial slice.",
         "Top row: the whole head. Bottom row: 60 x 60 mm around the spot.",
         "The patient's right is on the left of each image, the front of the head is at the top.", "",
         "The question is about the marked spot only: the yellow cross points at it (the small gap in the middle).",
         "Is the tissue at the marked spot a cyst?", "",
         "Some cases may not be cysts.",
         "Tick one box: cyst / not cyst / unsure. Please write your answers by case number,",
         "either on the pages or in answers.csv. Judge every case on its own; please do not skip any."]


def sheet_text(n):
    """All text of the sheet and of answers.csv. It gets only the number of cases, so no id or group can get in."""
    nums = [f"{i:02d}" for i in range(1, n + 1)]
    pages = [INTRO] + [[f"Case {c}", *(name for name, _ in PANELS), "☐ cyst     ☐ not cyst     ☐ unsure"] for c in nums]
    return pages, [["case", "answer"], *([c, ""] for c in nums)]


def recall_stats(maps):
    """(id, true CC voxels, share of them P0 names CC after D-019) per npz."""
    out = []
    for cid, f in maps.items():
        z = np.load(f)
        cc = z["gt"] == 3
        n = int(cc.sum())
        out.append((cid, n, float((z["post"][cc] == 3).mean()) if n else 0.0))
    return out


def volume(z, key):
    v = np.zeros(int(np.prod(z["shape"])), np.uint8)
    v[z["ix"]] = z[key]
    return v.reshape(z["shape"])


def draw_case(fig, lines, case, pos):
    """One page. case: load_case dict; pos: (x, y, z) of the spot."""
    title, *names, boxes = lines
    x, y, z = pos
    mask = case["mask"].numpy()
    sp = np.linalg.norm(case["meta"]["affine_native"][:3, :3], axis=0)  # voxel mm; native LPS keeps the axis order of RAS
    axes = fig.subplots(2, 4)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.09, wspace=0.03, hspace=0.03)
    for i, (name, mod) in enumerate(zip(names, (m for _, m in PANELS))):
        a = case["image"][case["meta"]["modalities"].index(mod)].numpy().astype(np.float32)
        lo, hi = np.percentile(a[mask], (1, 99))
        img, (col, row) = view(a[:, :, z], x, y)
        for r, ax in enumerate(axes[:, i]):
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, aspect=sp[1] / sp[0], interpolation="bilinear")
            ax.set_facecolor("black")
            ax.set_xticks([])
            ax.set_yticks([])
            for d in (-1, 1):  # open cross: 3 mm gap, 4 mm arms
                ax.plot([col + d * 3 / sp[0], col + d * 7 / sp[0]], [row, row], color="yellow", lw=0.8)
                ax.plot([col, col], [row + d * 3 / sp[1], row + d * 7 / sp[1]], color="yellow", lw=0.8)
            if r:
                ax.set_xlim(col - 30 / sp[0], col + 30 / sp[0])
                ax.set_ylim(row + 30 / sp[1], row - 30 / sp[1])
            else:
                ax.set_xlim(-0.5, img.shape[1] - 0.5)
                ax.set_ylim(img.shape[0] - 0.5, -0.5)
                ax.set_title(name)
    fig.text(0.5, 0.95, title, ha="center", fontsize=16)
    fig.text(0.5, 0.035, boxes, ha="center", fontsize=14)


def main():
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    from src.data.preprocess import load_case
    from src.pp_tune import CURRENT, apply_rule

    here = Path(__file__).parent
    sheet, answers, key = here / "sheet.pdf", here / "answers.csv", here / "key/key.csv"
    if old := [str(p) for p in (sheet, answers, key) if p.exists()]:
        raise SystemExit(f"refusing to overwrite {old}")
    maps = {Path(f).stem: f for f in glob.glob("experiments/probes3/runs/P0F*/maps/*.npz")}
    for cid in sorted(maps)[:2]:  # the stored "post" map is D-019 applied to "raw"
        z = np.load(maps[cid])
        if not np.array_equal(volume(z, "post"), apply_rule(volume(z, "raw"), CURRENT)):
            raise ValueError(f"{cid}: stored post map is not D-019 of raw")
    stats = recall_stats(maps)
    missed, found = pick_groups(stats)
    print(f"{len(maps)} patients, {sum(s[1] > 50 for s in stats)} with more than 50 true CC voxels")
    for name, g in (("missed", missed), ("found", found)):
        print(f"{name}: {len(g)} cases, recall {min(s[2] for s in g):.3f} to {max(s[2] for s in g):.3f}")
    group = {s[0]: (name, s[2]) for name, g in (("missed", missed), ("found", found)) for s in g}
    order = shuffle(group)
    text, rows = sheet_text(len(order))

    key.parent.mkdir(exist_ok=True)
    keyrows = [["case", "id", "group", "recall", "slice", "x", "y", "z"]]
    with PdfPages(sheet, metadata={"Title": "Cyst reading sheet", "CreationDate": None}) as pdf:
        fig = Figure(figsize=(11.69, 8.27))
        fig.text(0.07, 0.9, "\n".join(text[0]), va="top", fontsize=13, linespacing=1.8)
        pdf.savefig(fig)
        for (num, _), lines, cid in zip(rows[1:], text[1:], order):
            case = load_case(f"/home/bhargav/BraTS2025/cache_v2/base/{cid}.pt")
            gt = volume(np.load(maps[cid]), "gt")
            if not np.array_equal(gt, case["label"].numpy()):
                raise ValueError(f"{cid}: map and cache labels differ")
            x, y, z = spot(gt == 3)
            fig = Figure(figsize=(11.69, 8.27))
            draw_case(fig, lines, case, (x, y, z))
            pdf.savefig(fig, dpi=200)
            keyrows.append([num, cid, group[cid][0], f"{group[cid][1]:.4f}", z, x, y, z])
    for path, table in ((key, keyrows), (answers, rows)):
        with open(path, "x", newline="") as f:
            csv.writer(f).writerows(table)


if __name__ == "__main__":
    main()
