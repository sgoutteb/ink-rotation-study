"""Before / after figures and slider pages: original orientation vs fibre-aligned rotation, for several models.

Writes into DOCS:
  before_after_text.png    text area, one row per model: 0 deg | fibre-aligned | difference
  before_after_zoom.png    closer zoom on a few letters
  slider_<model>_<area>/   before/after slider pages (index.html + two JPEGs, work from file:// and GitHub Pages)

  python make_before_after.py RENDER.zarr DOCS --opt -22 --text Y0 Y1 X0 X1 --zoom Y0 Y1 X0 X1 \
      Argus-v3=out_argus Reader-v3=out_reader
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import zarr
from PIL import Image
from scipy import ndimage

from make_compare import PAGE
from rotation_study import tag


def load(p):
    return tifffile.imread(p).astype(np.float32) / 255.0


def slider(before, after, out, title, lb, la, width):
    out.mkdir(parents=True, exist_ok=True)
    for img, name in ((before, "before.jpg"), (after, "after.jpg")):
        im = Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8))
        if im.width > width:
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        im.save(out / name, quality=90)
    page = (PAGE.replace("__TITLE__", title).replace("__BEFORE__", lb).replace("__AFTER__", la)
            .replace("__W__", str(min(width, before.shape[1]))))
    (out / "index.html").write_text(page, encoding="utf-8")


def grid(models, preds, mid, box, opt, dst, title):
    y0, y1, x0, x1 = box
    n = len(models)
    asp = (y1 - y0) / (x1 - x0)
    fig, ax = plt.subplots(n + 1, 3, figsize=(18, (n + 1) * 6 * asp + 1.2))
    ax[0, 0].imshow(mid[y0:y1, x0:x1], cmap="gray"); ax[0, 0].set_title("CT, middle layer")
    ax[0, 1].axis("off"); ax[0, 2].axis("off")
    for i, m in enumerate(models, start=1):
        b, a = preds[m]
        ax[i, 0].imshow(b[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1); ax[i, 0].set_title(f"{m} - original orientation (0 deg)")
        ax[i, 1].imshow(a[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1)
        ax[i, 1].set_title(f"{m} - fibres aligned ({opt} deg), rotated back")
        ax[i, 2].imshow(a[y0:y1, x0:x1] - b[y0:y1, x0:x1], cmap="RdBu_r", vmin=-.4, vmax=.4)
        ax[i, 2].set_title("aligned minus original (red = more ink)")
    for a_ in ax.ravel():
        a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle(title); fig.tight_layout(); fig.savefig(dst, dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("render"); ap.add_argument("docs")
    ap.add_argument("--opt", type=int, default=-22)
    ap.add_argument("--text", type=int, nargs=4, required=True)
    ap.add_argument("--zoom", type=int, nargs=4, required=True)
    ap.add_argument("models", nargs="+", help="Label=study_output_folder")
    a = ap.parse_args()
    docs = Path(a.docs); docs.mkdir(parents=True, exist_ok=True)
    models = dict(s.split("=", 1) for s in a.models)

    vol = zarr.open(a.render, mode="r")["0"]
    mid = np.asarray(vol[(vol.shape[0] - 1) // 2])
    valid = ndimage.binary_erosion(np.asarray(vol[:]).any(axis=0), iterations=32)
    ys, xs = np.where(valid); whole = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)

    preds = {m: (load(Path(d) / "back" / "pred_back000.tif"), load(Path(d) / "back" / f"pred_back{tag(a.opt)}.tif"))
             for m, d in models.items()}
    grid(list(models), preds, mid, a.text, a.opt, docs / "before_after_text.png",
         f"Text area - original orientation vs fibres aligned on the pixel axes ({a.opt} deg)")
    grid(list(models), preds, mid, a.zoom, a.opt, docs / "before_after_zoom.png",
         f"Zoom - original orientation vs fibres aligned on the pixel axes ({a.opt} deg)")

    for m, (b, f) in preds.items():
        slug = re.sub(r"[^a-z0-9]+", "_", m.lower()).strip("_")
        for area, (y0, y1, x0, x1), width in (("text", a.text, 1700), ("whole", whole, 1800)):
            slider(b[y0:y1, x0:x1], f[y0:y1, x0:x1], docs / f"slider_{slug}_{area}",
                   f"{m} - original orientation vs fibres aligned ({a.opt} deg) - {area} area",
                   "original (0 deg)", f"fibres aligned ({a.opt} deg)", width)
    print("BEFORE/AFTER DONE")


if __name__ == "__main__":
    main()
