"""Dominant fibre orientation of the CT (structure tensor) and text-area crops of every angle.

  python fibre_orientation.py RENDER.zarr OUT --crop Y0 Y1 X0 X1
"""
import os
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import zarr
from scipy import ndimage

ANGLES = [-22, 0, 5, 10, 15, 20, 25, 30, 35, 40, 90, 180]
MODEL = os.environ.get("MODEL_LABEL", "Argus-v3")


def tag(deg):
    """File tag of an angle: 005, 040, m022 for -22."""
    return f"{deg:03d}" if deg >= 0 else f"m{-deg:03d}"


def fibre_orientation(img, mask, sigma_g=1.5, sigma_t=6.0):
    """Structure tensor; returns the orientation of the fibres (direction of lowest intensity change),
    in degrees in [-90, 90), image axes: 0 = horizontal, positive = clockwise (y down), and the coherence."""
    f = img.astype(np.float32)
    gy = ndimage.gaussian_filter(f, sigma_g, order=(1, 0)); gx = ndimage.gaussian_filter(f, sigma_g, order=(0, 1))
    jxx = ndimage.gaussian_filter(gx * gx, sigma_t); jyy = ndimage.gaussian_filter(gy * gy, sigma_t)
    jxy = ndimage.gaussian_filter(gx * gy, sigma_t)
    # gradient direction, then +90 deg for the fibre direction
    theta_g = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    theta_f = np.rad2deg(theta_g) + 90.0
    theta_f = (theta_f + 90.0) % 180.0 - 90.0
    tr = jxx + jyy; det_ = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    coh = np.where(tr > 1e-6, det_ / np.maximum(tr, 1e-6), 0)
    return theta_f[mask], coh[mask]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render"); ap.add_argument("out")
    ap.add_argument("--crop", type=int, nargs=4, required=True, metavar=("Y0", "Y1", "X0", "X1"))
    a = ap.parse_args()
    out = Path(a.out)
    root = zarr.open(a.render, mode="r")
    vol = root["0"]; D = vol.shape[0]
    mid = np.asarray(vol[(D - 1) // 2])
    valid = np.asarray(vol[:]).any(axis=0)
    mask = ndimage.binary_erosion(valid, iterations=64)
    y0, y1, x0, x1 = a.crop

    # ---------------- text crop
    p = {d: tifffile.imread(out / "back" / f"pred_back{tag(d)}.tif").astype(np.float32) / 255 for d in ANGLES}
    nr = int(np.ceil((len(ANGLES) + 1) / 4))
    fig, ax = plt.subplots(nr, 4, figsize=(4 * 4.2, nr * 4.2 * (y1 - y0) / (x1 - x0) + 1))
    ax = ax.ravel()
    ax[0].imshow(mid[y0:y1, x0:x1], cmap="gray"); ax[0].set_title("CT, middle layer")
    for i, d in enumerate(ANGLES, start=1):
        ax[i].imshow(p[d][y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1)
        sub = p[d][y0:y1, x0:x1]
        ax[i].set_title(f"{d} deg  (mean {sub.mean():.2f})")
    for a_ in ax:
        a_.axis("off")
    fig.suptitle(f"{MODEL} forward, predictions rotated back to the original frame - text area "
                 f"y {y0}-{y1}, x {x0}-{x1}", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "fig_crops_text.png", dpi=90); plt.close(fig)

    # ---------------- fibre orientation of the CT (middle layer, whole valid surface)
    th, coh = fibre_orientation(mid, mask)
    w = coh ** 2
    bins = np.arange(-90, 91, 2)
    hist, _ = np.histogram(th, bins=bins, weights=w)
    hist = hist / hist.sum()
    centres = (bins[:-1] + bins[1:]) / 2
    # two dominant fibre families (papyrus: horizontal and vertical layers, ~90 deg apart)
    sm = np.convolve(np.r_[hist[-5:], hist, hist[:5]], np.ones(5) / 5, mode="same")[5:-5]
    i1 = int(np.argmax(sm)); a1 = centres[i1]
    far = np.abs(((centres - a1 + 90) % 180) - 90) > 30
    i2 = int(np.argmax(np.where(far, sm, -1))); a2 = centres[i2]
    res = {"fibre_family_1_deg": float(a1), "fibre_family_2_deg": float(a2),
           "convention": "image axes, 0 = horizontal (x), positive = clockwise on screen (y down)",
           "mean_coherence": float(coh.mean())}
    (out / "fibres.json").write_text(json.dumps(res, indent=1)); print(res)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].bar(centres, hist, width=2, color="tab:brown")
    for v in (a1, a2):
        ax[0].axvline(v, c="k", ls="--"); ax[0].text(v, hist.max(), f" {v:.0f} deg", va="top")
    ax[0].set_xlabel("fibre orientation in the render (deg, 0 = horizontal, + = clockwise)")
    ax[0].set_ylabel("share (coherence-weighted)"); ax[0].set_title("CT fibre orientation, original surface")
    # where the fibres are after rotating the surface by theta (clockwise): orientation + theta
    m = json.loads((out / "metrics.json").read_text())
    ang = [r["angle"] for r in m if r["angle"] <= 45]
    f1 = [((a1 + t + 90) % 180) - 90 for t in ang]; f2 = [((a2 + t + 90) % 180) - 90 for t in ang]
    dist = [min(abs(((x + 90) % 90) - 45) for x in (u, v)) for u, v in zip(f1, f2)]  # 0 = fibres at 45 deg to the axes
    ax2 = ax[1]; ax2.plot(ang, [r["pearson"] for r in m if r["angle"] <= 45], "o-", label="Pearson r vs 0 deg")
    ax2.set_xlabel("rotation of the surface (deg)"); ax2.set_ylabel("Pearson r"); ax2.grid(alpha=.3)
    ax3 = ax2.twinx(); ax3.plot(ang, dist, "s--", c="tab:brown", label="fibres: distance to 45 deg diagonal")
    ax3.set_ylabel("closest fibre family: |angle to the image axes - 45| (deg)")
    ax2.set_title("Model agreement vs orientation of the fibres to the pixel axes")
    h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "fig_fibres.png", dpi=100); plt.close(fig)
    print("fibres after rotation:", list(zip(ang, [round(x) for x in f1], [round(x) for x in f2])))


if __name__ == "__main__":
    main()
