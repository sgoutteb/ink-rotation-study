"""Fibre-aligned rotation vs original orientation, plus PNG export of every prediction.

Reads OUT/back/pred_back000.tif and OUT/back/pred_back<opt>.tif (written by `rotation_study.py analyse`),
writes OUT/optimum.json, OUT/fig_optimum.png, the PNG version of every prediction (OUT/preds/*.png,
OUT/back/*.png) and the middle CT layer in both orientations (OUT/ct_middle_rot*.png).

  python optimum.py RENDER.zarr OUT --opt -22 --crop Y0 Y1 X0 X1
"""
import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import zarr
from PIL import Image
from scipy import ndimage

from rotation_study import rotate_forward, rotated_shape, tag

MODEL = os.environ.get("MODEL_LABEL", "Argus-v3")


def stats(p, m):
    v = p[m]
    hi, lo = np.percentile(v, 95), np.percentile(v, 50)
    return dict(mean=float(v.mean()), frac_ink=float((v >= .5).mean()), p50=float(lo), p95=float(hi),
                contrast_p95_p50=float(hi - lo))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("render"); ap.add_argument("out")
    ap.add_argument("--opt", type=int, default=-22, help="fibre-aligned rotation in degrees")
    ap.add_argument("--crop", type=int, nargs=4, required=True, metavar=("Y0", "Y1", "X0", "X1"))
    a = ap.parse_args()
    out = Path(a.out)

    # PNG of every prediction (rotated frame and original frame)
    for f in sorted(glob.glob(str(out / "preds" / "pred_rot*.tif")) + glob.glob(str(out / "back" / "pred_back*.tif"))):
        png = Path(f).with_suffix(".png")
        if not png.exists() or png.stat().st_mtime < Path(f).stat().st_mtime:
            Image.fromarray(tifffile.imread(f)).save(png, optimize=True)

    # middle CT layer, original and fibre-aligned
    root = zarr.open(a.render, mode="r"); vol = root["0"]; D = vol.shape[0]
    mid = np.asarray(vol[(D - 1) // 2]); h, w = mid.shape
    ct_rot = np.clip(np.rint(rotate_forward(mid, a.opt, rotated_shape(h, w, a.opt))), 0, 255).astype(np.uint8)
    Image.fromarray(mid).save(out / "ct_middle_rot000.png", optimize=True)
    Image.fromarray(ct_rot).save(out / f"ct_middle_rot{tag(a.opt)}.png", optimize=True)

    valid = np.asarray(vol[:]).any(axis=0)
    mask = ndimage.binary_erosion(valid, iterations=64)
    p0 = tifffile.imread(out / "back" / "pred_back000.tif").astype(np.float32) / 255
    po = tifffile.imread(out / "back" / f"pred_back{tag(a.opt)}.tif").astype(np.float32) / 255
    y0, y1, x0, x1 = a.crop
    cm = np.zeros_like(mask); cm[y0:y1, x0:x1] = True; cm &= mask
    res = {"optimum_deg": a.opt,
           "whole_surface": {"0": stats(p0, mask), str(a.opt): stats(po, mask)},
           "text_crop": {"0": stats(p0, cm), str(a.opt): stats(po, cm)},
           "pearson_vs_0": float(np.corrcoef(p0[mask], po[mask])[0, 1])}
    (out / "optimum.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

    fig, ax = plt.subplots(2, 3, figsize=(18, 12 * (y1 - y0) / (x1 - x0) + 1.5))
    ax[0, 0].imshow(p0[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1); ax[0, 0].set_title("0 deg (original orientation)")
    ax[0, 1].imshow(po[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1)
    ax[0, 1].set_title(f"{a.opt} deg (fibres on the pixel axes), rotated back")
    ax[0, 2].imshow(po[y0:y1, x0:x1] - p0[y0:y1, x0:x1], cmap="RdBu_r", vmin=-.4, vmax=.4)
    ax[0, 2].set_title(f"{a.opt} deg minus 0 deg (red = more ink)")
    k = 4
    ax[1, 0].imshow(p0[::k, ::k], cmap="gray", vmin=0, vmax=1); ax[1, 0].set_title("0 deg, whole surface")
    ax[1, 1].imshow(po[::k, ::k], cmap="gray", vmin=0, vmax=1); ax[1, 1].set_title(f"{a.opt} deg, whole surface")
    ax[1, 2].imshow(mid[y0:y1, x0:x1], cmap="gray"); ax[1, 2].set_title("CT, middle layer (area above)")
    for a_ in (ax[1, 0], ax[1, 1]):
        a_.add_patch(plt.Rectangle((x0 / k, y0 / k), (x1 - x0) / k, (y1 - y0) / k, fill=False, ec="orange"))
    for a_ in ax.ravel():
        a_.axis("off")
    fig.suptitle(f"{MODEL} forward - original orientation vs fibre-aligned rotation {a.opt} deg "
                 f"(Pearson {res['pearson_vs_0']:.3f})")
    fig.tight_layout(); fig.savefig(out / "fig_optimum.png", dpi=90); plt.close(fig)
    print("OPTIMUM DONE")


if __name__ == "__main__":
    main()
