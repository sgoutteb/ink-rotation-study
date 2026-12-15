"""Figures for the fine-tuned checkpoint against the original one (run_label_eval.py output with both).

usage: python plot_rot_eval.py RESULTS_DIR REGIONS_DIR OUT_DIR [--base Argus-v3] [--new Argus-rot-002000]
                               [--example REGION]

Writes:
  fig_rot_eval.png     per region and pooled: AP gain of the new checkpoint (same orientation as the
                       original model); pooled AP and mean background probability per orientation
  fig_rot_example.png  CT, label, and both models in the original and diagonal orientations, one region
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tifffile

from plot_label_eval import crop_box, short

CONDS = ["original", "aligned", "diagonal"]
CCOL = {"original": "#3b6ea5", "aligned": "#2a9d5c", "diagonal": "#d1495b"}


def plot_eval(res, base, new, out):
    regions = list(res["regions"])
    B, N = res["models"][base], res["models"][new]
    models = list(res["models"])
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [1.6, 1, 1]})

    names = [short(r) for r in regions] + ["pooled"]
    x = np.arange(len(names))
    for k, c in enumerate(["original", "diagonal"]):
        v = [N[c]["per_region"][r]["ap"] - B[c]["per_region"][r]["ap"] for r in regions]
        v.append(N[c]["pooled"]["ap"] - B[c]["pooled"]["ap"])
        ax[0].bar(x + (k - 0.5) * 0.38, v, 0.38, color=CCOL[c], label=f"{c} orientation")
    ax[0].axhline(0, color="k", lw=0.8); ax[0].axvline(len(regions) - 0.5, color="0.6", ls=":")
    ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax[0].set_title(f"AP gain: {new} − {base} (same orientation)", fontsize=10)
    ax[0].grid(axis="y", alpha=0.3); ax[0].legend(fontsize=8)

    xm = np.arange(len(models))
    for j, (key, title) in enumerate([("ap", "pooled AP"), ("mean_p_background", "pooled mean p (background)")]):
        a = ax[1 + j]
        for k, c in enumerate(CONDS):
            v = [res["models"][m][c]["pooled"][key] for m in models]
            a.bar(xm + (k - 1) * 0.27, v, 0.27, color=CCOL[c], label=c)
        vals = [res["models"][m][c]["pooled"][key] for m in models for c in CONDS]
        lo, hi = min(vals), max(vals); pad = (hi - lo) * 0.6
        a.set_ylim(lo - pad, hi + pad)
        a.set_xticks(xm); a.set_xticklabels(models, fontsize=8)
        a.set_title(title + (" (lower = less haze)" if key != "ap" else ""), fontsize=10)
        a.grid(axis="y", alpha=0.3)
        if j == 0:
            a.legend(fontsize=8)
    fig.suptitle("PHerc0841 public ink labels (7 regions, never used for training)", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def plot_example(res, results_dir, regions_dir, region, base, new, out):
    import zarr
    d = os.path.join(regions_dir, region)
    ink = tifffile.imread(os.path.join(d, "ink.tif")) > 0
    mask = tifffile.imread(os.path.join(d, "mask.tif")) > 0
    z = zarr.open(os.path.join(d, "render.zarr"), mode="r")
    arr = z["0"] if "0" in z else z
    ct = np.asarray(arr[arr.shape[0] // 2])
    sy, sx = crop_box(mask)
    direction = res["direction"][res["regions"][region]["segment"]]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.6))
    axes[0, 0].imshow(ct[sy, sx], cmap="gray"); axes[0, 0].set_title("CT, middle layer", fontsize=9)
    axes[1, 0].imshow(np.where(mask, ink.astype(float), 0.5)[sy, sx], cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title("label (grey = not labelled)", fontsize=9)
    for i, c in enumerate(["original", "diagonal"]):
        rot = 0.0 if c == "original" else res["regions"][region]["diagonal_rotation"]
        for j, m in enumerate([base, new]):
            p = tifffile.imread(os.path.join(results_dir, region, f"{m}_{direction}_{c}.tif")).astype(np.float32)
            p /= 255.0 if p.max() > 1.5 else 1.0
            s = res["models"][m][c]["per_region"][region]
            a = axes[i, 1 + j]
            a.imshow(p[sy, sx], cmap="gray", vmin=0, vmax=1)
            a.set_title(f"{m}, {c} ({rot:+.1f}°)\nAUC {s['auc']:.3f}  AP {s['ap']:.3f}  "
                        f"bg {s['mean_p_background']:.2f}", fontsize=9)
        pb = tifffile.imread(os.path.join(results_dir, region, f"{base}_{direction}_{c}.tif")).astype(np.float32)
        pn = tifffile.imread(os.path.join(results_dir, region, f"{new}_{direction}_{c}.tif")).astype(np.float32)
        sc = 255.0 if pb.max() > 1.5 else 1.0
        axes[i, 3].imshow(((pn - pb) / sc)[sy, sx], cmap="RdBu_r", vmin=-0.4, vmax=0.4)
        axes[i, 3].set_title(f"{new} − {base}, {c}\n(blue = lower probability)", fontsize=9)
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle(f"PHerc0841 {region} ({direction})", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=90); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir"); ap.add_argument("regions_dir"); ap.add_argument("out_dir")
    ap.add_argument("--base", default="Argus-v3"); ap.add_argument("--new", default="Argus-rot-002000")
    ap.add_argument("--example", default=None)
    a = ap.parse_args()
    res = json.load(open(os.path.join(a.results_dir, "results.json")))
    os.makedirs(a.out_dir, exist_ok=True)
    plot_eval(res, a.base, a.new, os.path.join(a.out_dir, "fig_rot_eval.png"))
    B, N = res["models"][a.base], res["models"][a.new]
    ex = a.example or max(res["regions"], key=lambda r: N["diagonal"]["per_region"][r]["ap"]
                          - B["diagonal"]["per_region"][r]["ap"])
    plot_example(res, a.results_dir, a.regions_dir, ex, a.base, a.new, os.path.join(a.out_dir, "fig_rot_example.png"))
    print("written", a.out_dir, "example", ex)


if __name__ == "__main__":
    main()
