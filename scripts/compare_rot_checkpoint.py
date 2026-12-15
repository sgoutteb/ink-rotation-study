"""Visual comparison of Argus-v3 and the fine-tuned Argus-v3-rot on unlabelled segments.

usage:
  python compare_rot_checkpoint.py study RENDER.zarr ARGUS_STUDY_DIR ROT_STUDY_DIR OUT.png
         [--crop Y X SIZE] [--angles 0 30] [--aligned -22]
      angle-study outputs (rotation_study.py infer: back/pred_backNNN.tif, rotated back to the original frame)
  python compare_rot_checkpoint.py pair RENDER.zarr ARGUS.tif ROT.tif OUT.png [--layers 11 16] [--title T]
      two plain `infer` predictions of the same render
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tifffile
import zarr


def load(p):
    a = tifffile.imread(p).astype(np.float32)
    return a / 255.0 if a.max() > 1.5 else a


def ct(render, layers=None):
    z = zarr.open(render, mode="r"); a = z["0"] if "0" in z else z
    if layers is None:
        return np.asarray(a[a.shape[0] // 2]).astype(np.float32)
    return np.asarray(a[layers[0]:layers[1] + 1]).astype(np.float32).mean(0)


def norm(img, valid):
    lo, hi = np.percentile(img[valid], [1, 99]) if valid.any() else (0, 1)
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def tag(name):
    return f"{int(round(float(name))):03d}" if float(name) >= 0 else f"m{int(round(-float(name))):03d}"


def stats(p, valid):
    v = p[valid]
    return f"mean {v.mean():.3f}, p50 {np.median(v):.3f}"


def cmd_study(a):
    c = ct(a.render); valid = c > 0
    sl = (slice(a.crop[0], a.crop[0] + a.crop[2]), slice(a.crop[1], a.crop[1] + a.crop[2])) if a.crop else \
        (slice(None), slice(None))
    cols = [("Argus-v3", a.argus, ang) for ang in a.angles] + \
           ([("Argus-v3", a.argus, a.aligned)] if a.aligned is not None else [])
    fig, ax = plt.subplots(2, len(cols) + 1, figsize=(4.3 * (len(cols) + 1), 8.8))
    ax[0, 0].imshow(norm(c, valid)[sl], cmap="gray"); ax[0, 0].set_title("CT, middle layer", fontsize=9)
    ax[1, 0].axis("off")
    for j, (name, d, ang) in enumerate(cols):
        p = load(os.path.join(d, "back", f"pred_back{tag(ang)}.tif"))
        lab = "fibre-aligned" if a.aligned is not None and ang == a.aligned else f"surface rotated {ang:+g}°"
        ax[0, 1 + j].imshow(p[sl], cmap="gray", vmin=0, vmax=1)
        ax[0, 1 + j].set_title(f"Argus-v3, {lab}\n{stats(p[sl], valid[sl])}", fontsize=9)
        f = os.path.join(a.rot, "back", f"pred_back{tag(ang)}.tif")
        if os.path.exists(f):
            q = load(f)
            ax[1, 1 + j].imshow(q[sl], cmap="gray", vmin=0, vmax=1)
            ax[1, 1 + j].set_title(f"Argus-v3-rot, {lab}\n{stats(q[sl], valid[sl])}", fontsize=9)
        else:
            ax[1, 1 + j].axis("off")
    for x in ax.ravel():
        x.set_xticks([]); x.set_yticks([])
    fig.suptitle(a.title or "Argus-v3 (top) vs Argus-v3-rot (bottom), predictions rotated back to the original frame",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(a.out, dpi=90); plt.close(fig)


def cmd_pair(a):
    c = ct(a.render, a.layers); valid = c > 0
    p, q = load(a.argus), load(a.rot)
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.6))
    ax[0].imshow(norm(c, valid), cmap="gray")
    ax[0].set_title("CT" + (f", layers {a.layers[0]}-{a.layers[1]}" if a.layers else ""), fontsize=9)
    ax[1].imshow(p, cmap="gray", vmin=0, vmax=1); ax[1].set_title(f"Argus-v3\n{stats(p, valid)}", fontsize=9)
    ax[2].imshow(q, cmap="gray", vmin=0, vmax=1); ax[2].set_title(f"Argus-v3-rot\n{stats(q, valid)}", fontsize=9)
    ax[3].imshow(q - p, cmap="RdBu_r", vmin=-0.4, vmax=0.4)
    ax[3].set_title("Argus-v3-rot − Argus-v3 (blue = lower)", fontsize=9)
    for x in ax:
        x.set_xticks([]); x.set_yticks([])
    if a.title:
        fig.suptitle(a.title, fontsize=11)
    fig.tight_layout(); fig.savefig(a.out, dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("study")
    s.add_argument("render"); s.add_argument("argus"); s.add_argument("rot"); s.add_argument("out")
    s.add_argument("--crop", type=int, nargs=3, default=None)
    s.add_argument("--angles", type=float, nargs="+", default=[0.0, 30.0])
    s.add_argument("--aligned", type=float, default=None)
    s.add_argument("--title", default=None)
    p = sp.add_parser("pair")
    p.add_argument("render"); p.add_argument("argus"); p.add_argument("rot"); p.add_argument("out")
    p.add_argument("--layers", type=int, nargs=2, default=None)
    p.add_argument("--title", default=None)
    a = ap.parse_args()
    cmd_study(a) if a.cmd == "study" else cmd_pair(a)


if __name__ == "__main__":
    main()
