"""Figures for the label evaluation (run_label_eval.py output).

usage: python plot_label_eval.py RESULTS_DIR REGIONS_DIR OUT_DIR [--example REGION]

Writes:
  fig_label_eval.png     change vs the original orientation, per region and pooled
                         (AUC, AP, mean background probability), both models
  fig_label_example.png  CT, label and the three predictions of one region
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tifffile

COND = ["aligned", "diagonal"]
COL = {"aligned": "#2a9d5c", "diagonal": "#d1495b"}
LAB = {"aligned": "fibres aligned with the pixel axes", "diagonal": "fibres at 45°"}


def short(r):
    seg, k = r.rsplit("_r", 1)
    return (seg.replace("auto_grown_2026022", "ag…") + " r" + k)


def plot_deltas(res, out):
    models = list(res["models"])
    regions = list(res["regions"])
    metrics = [("auc", "Δ AUC"), ("ap", "Δ AP"), ("mean_p_background", "Δ mean p (background)")]
    fig, axes = plt.subplots(len(models), len(metrics), figsize=(15, 3.6 * len(models)), squeeze=False)
    names = [short(r) for r in regions] + ["pooled"]
    x = np.arange(len(names))
    for i, m in enumerate(models):
        for j, (key, title) in enumerate(metrics):
            ax = axes[i, j]
            for k, c in enumerate(COND):
                vals = [res["models"][m][c]["per_region"][r][key] - res["models"][m]["original"]["per_region"][r][key]
                        for r in regions]
                vals.append(res["models"][m][c]["pooled"][key] - res["models"][m]["original"]["pooled"][key])
                ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, color=COL[c], label=LAB[c])
            ax.axhline(0, color="k", lw=0.8)
            ax.axvline(len(regions) - 0.5, color="0.6", ls=":")
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
            ax.set_title(f"{m}: {title}", fontsize=10)
            ax.grid(axis="y", alpha=0.3)
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
    fig.suptitle("PHerc0841 public ink labels: change against the original orientation "
                 "(positive Δ background = more haze)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def crop_box(mask, size=2000):
    ys, xs = np.nonzero(mask)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    h, w = mask.shape
    y0 = int(np.clip(cy - size // 2, 0, max(0, h - size)))
    x0 = int(np.clip(cx - size // 2, 0, max(0, w - size)))
    return slice(y0, y0 + size), slice(x0, x0 + size)


def plot_example(res, results_dir, regions_dir, region, out):
    import zarr
    d = os.path.join(regions_dir, region)
    ink = tifffile.imread(os.path.join(d, "ink.tif")) > 0
    mask = tifffile.imread(os.path.join(d, "mask.tif")) > 0
    z = zarr.open(os.path.join(d, "render.zarr"), mode="r")
    arr = z["0"] if "0" in z else z
    ct = np.asarray(arr[arr.shape[0] // 2])
    sy, sx = crop_box(mask)
    seg = res["regions"][region]["segment"]
    direction = res["direction"][seg]
    models = list(res["models"])
    fig, axes = plt.subplots(len(models), 5, figsize=(20, 4.2 * len(models)), squeeze=False)
    for i, m in enumerate(models):
        axes[i, 0].imshow(ct[sy, sx], cmap="gray")
        axes[i, 0].set_title("CT, middle layer", fontsize=9)
        lab = np.where(mask, ink.astype(float), 0.5)
        axes[i, 1].imshow(lab[sy, sx], cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title("label (grey = not labelled)", fontsize=9)
        for k, c in enumerate(["original", "aligned", "diagonal"]):
            p = tifffile.imread(os.path.join(results_dir, region, f"{m}_{direction}_{c}.tif")).astype(np.float32)
            p /= 255.0 if p.max() > 1.5 else 1.0
            s = res["models"][m][c]["per_region"][region]
            rot = {"original": 0.0, "aligned": res["regions"][region]["aligned_rotation"],
                   "diagonal": res["regions"][region]["diagonal_rotation"]}[c]
            axes[i, 2 + k].imshow(p[sy, sx], cmap="gray", vmin=0, vmax=1)
            axes[i, 2 + k].set_title(f"{m} {c} ({rot:+.1f}°)\nAUC {s['auc']:.3f}  AP {s['ap']:.3f}  "
                                     f"bg {s['mean_p_background']:.2f}", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"PHerc0841 {region} ({direction})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("regions_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--example", default=None)
    a = ap.parse_args()
    res = json.load(open(os.path.join(a.results_dir, "results.json")))
    os.makedirs(a.out_dir, exist_ok=True)
    plot_deltas(res, os.path.join(a.out_dir, "fig_label_eval.png"))
    ex = a.example or max(res["regions"], key=lambda r: res["regions"][r]["evaluated_px"])
    plot_example(res, a.results_dir, a.regions_dir, ex, os.path.join(a.out_dir, "fig_label_example.png"))
    print("written", a.out_dir)


if __name__ == "__main__":
    main()
