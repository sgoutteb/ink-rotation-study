"""In-plane rotation study of an ink-detection model on a surface render.

For each angle theta the whole render (every layer) is rotated in its plane around its centre,
the model is run on the rotated render (same centred 17-layer window, forward), and the prediction
is rotated back by -theta onto the original pixel grid. Each back-rotated prediction is compared
with the prediction at 0 deg on the valid area of the surface.

Rotating the render around its centre is the same as rotating the surface around its normal:
the model sees the same papyrus with the fibres (and letters) turned by theta.

Controls
- 90 and 180 deg use exact np.rot90 (no interpolation): any change there comes from the model only.
- "interp floor": pred(0) rotated by theta and back by -theta, without the model. It measures the
  loss due to the two bilinear resamplings, the floor to compare the model results with.

Steps (resumable, existing predictions are skipped):
  python rotation_study.py infer   RENDER.zarr CKPT OUT --angles 0 5 10 ... 40 90 180
  python rotation_study.py analyse RENDER.zarr OUT --angles ...
"""
import os
import argparse
import copy
import csv
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import tifffile
import zarr
from scipy import ndimage

WINDOW = 17
MODEL = os.environ.get("MODEL_LABEL", "Argus-v3")


def tag(deg):
    """File tag of an angle: 005, 040, m022 for -22."""
    return f"{deg:03d}" if deg >= 0 else f"m{-deg:03d}"


# ----------------------------------------------------------------------------- geometry
def _M(a):
    """(y, x) rotation matrix, angle in radians."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s], [-s, c]])


def rotated_shape(h, w, deg):
    a = np.deg2rad(deg)
    c, s = abs(np.cos(a)), abs(np.sin(a))
    return int(np.ceil(h * c + w * s - 1e-6)), int(np.ceil(w * c + h * s - 1e-6))


def rotate_forward(img, deg, out_shape, order=1):
    """Rotate a 2D image by deg around its centre onto a canvas of out_shape (float32 output)."""
    if deg % 90 == 0:
        return np.rot90(img, k=-int(deg // 90) % 4).astype(np.float32)  # clockwise, like the general case
    h, w = img.shape; H, W = out_shape
    c0 = np.array([(h - 1) / 2, (w - 1) / 2]); c1 = np.array([(H - 1) / 2, (W - 1) / 2])
    M = _M(-np.deg2rad(deg))
    return ndimage.affine_transform(img.astype(np.float32), M, offset=c0 - M @ c1,
                                    output_shape=out_shape, order=order, cval=0.0)


def rotate_back(img_rot, deg, orig_shape, order=1):
    """Inverse of rotate_forward: sample the rotated image back on the original grid."""
    if deg % 90 == 0:
        return np.rot90(img_rot, k=int(deg // 90) % 4).astype(np.float32)
    H, W = img_rot.shape; h, w = orig_shape
    c0 = np.array([(h - 1) / 2, (w - 1) / 2]); c1 = np.array([(H - 1) / 2, (W - 1) / 2])
    M = _M(np.deg2rad(deg))
    return ndimage.affine_transform(img_rot.astype(np.float32), M, offset=c1 - M @ c0,
                                    output_shape=orig_shape, order=order, cval=0.0)


# ----------------------------------------------------------------------------- zarr
def write_rotated_render(src_root, vol, deg, dst):
    """Write the rotated render as an OME-zarr group 0..5 (level 0 = data, others = max-pool for occupancy)."""
    D, h, w = vol.shape
    H, W = (h, w) if deg % 180 == 0 else ((w, h) if deg % 90 == 0 else rotated_shape(h, w, deg))
    rot = np.empty((D, H, W), np.uint8)
    for z in range(D):
        rot[z] = np.clip(np.rint(rotate_forward(vol[z], deg, (H, W))), 0, 255).astype(np.uint8)
    if dst.exists():
        shutil.rmtree(dst)
    g = zarr.open_group(str(dst), mode="w", zarr_format=2)
    attrs = dict(src_root.attrs); attrs["canvas_size"] = [W, H]; attrs["rotation_deg"] = deg
    g.attrs.update(attrs)
    lvl = rot
    for i in range(6):
        a = g.create_array(str(i), shape=lvl.shape, chunks=(D, 128, 128), dtype=np.uint8)
        a[:] = lvl
        ph, pw = (-lvl.shape[1]) % 2, (-lvl.shape[2]) % 2
        p = np.pad(lvl, ((0, 0), (0, ph), (0, pw)))
        lvl = p.reshape(D, p.shape[1] // 2, 2, p.shape[2] // 2, 2).max(axis=(2, 4))
    return (H, W)


# ----------------------------------------------------------------------------- inference
def cmd_infer(a):
    import torch
    from vesuvius.ink_detection.inference import infer as I

    out = Path(a.out); (out / "preds").mkdir(parents=True, exist_ok=True)
    root = zarr.open(a.render, mode="r")
    vol = np.asarray(root["0"][:])
    D = vol.shape[0]; s = (D - 1) // 2 - WINDOW // 2
    print(f"render {vol.shape}, layers {s}-{s + WINDOW - 1}", flush=True)

    base = I.normalize_inference_paths(I.parse_args([a.render, a.checkpoint, str(out / "x.tif"),
                                                      "--overlap", "0.5", "--blend-mode", "hann",
                                                      "--direction", "forward"]))
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    configured = I.configure_model(base)
    model, device = I.prepare_model_for_inference(configured.model, gpu_ids=base.gpu_ids,
                                                  compile_model=base.compile_model, compile_mode=base.compile_mode)
    configured = replace(configured, model=model)

    for deg in a.angles:
        dst = out / "preds" / f"pred_rot{tag(deg)}.tif"
        if dst.exists():
            continue
        t = time.time()
        tmp = out / "tmp" / f"render_rot{tag(deg)}.zarr"
        if deg == 0:
            src, shape = a.render, vol.shape[1:]
        else:
            shape = write_rotated_render(root, vol, deg, tmp); src = str(tmp)
        t_rot = time.time() - t
        args = copy.copy(base); args.layer_start = s; args.layer_end = s + WINDOW; args.direction = "forward"
        part = dst.with_suffix(".part.tif")
        I.infer_single_zarr(args=args, input_zarr=src, configured_model=configured, device=device,
                            output_tiff=part, layer_direction="forward")
        p = tifffile.imread(part)
        assert p.shape == tuple(shape), (p.shape, shape)
        part.rename(dst)
        if deg != 0:
            shutil.rmtree(tmp)
        print(f"angle {deg:3d}: canvas {shape[1]}x{shape[0]}, rotation {t_rot:.0f} s, "
              f"total {time.time() - t:.0f} s", flush=True)
    print("INFER DONE", flush=True)


# ----------------------------------------------------------------------------- analysis
def metrics(ref, x, m, thr=0.5):
    r, v = ref[m], x[m]
    pr = float(np.corrcoef(r, v)[0, 1])
    d = v - r
    br, bv = r >= thr, v >= thr
    inter = np.logical_and(br, bv).sum(); tot = br.sum() + bv.sum()
    return dict(pearson=pr, mae=float(np.abs(d).mean()), rmse=float(np.sqrt((d ** 2).mean())),
                dice=float(2 * inter / tot) if tot else float("nan"),
                mean=float(v.mean()), frac_ink=float(bv.mean()))


def best_crop(pred0, mask, size):
    """Window of `size` px fully inside the mask with the most ink (90th percentile of the mean)."""
    h, w = pred0.shape; step = size // 4; best, pos = -1, (0, 0)
    for y in range(0, h - size + 1, step):
        for x in range(0, w - size + 1, step):
            if mask[y:y + size, x:x + size].mean() < 0.98:
                continue
            v = float(pred0[y:y + size, x:x + size].mean())
            if v > best:
                best, pos = v, (y, x)
    return pos


def cmd_analyse(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(a.out); P = out / "preds"; B = out / "back"; B.mkdir(exist_ok=True)
    root = zarr.open(a.render, mode="r")
    mid = np.asarray(root["0"][(root["0"].shape[0] - 1) // 2])
    valid = np.asarray(root["0"][:]).any(axis=0)
    mask = ndimage.binary_erosion(valid, iterations=a.margin)
    h, w = valid.shape
    p0 = tifffile.imread(P / "pred_rot000.tif").astype(np.float32) / 255.0

    rows, backs = [], {}
    for deg in a.angles:
        f = P / f"pred_rot{tag(deg)}.tif"
        if not f.exists():
            print(f"missing {f.name}"); continue
        pr = tifffile.imread(f).astype(np.float32) / 255.0
        pb = rotate_back(pr, deg, (h, w))
        backs[deg] = pb
        tifffile.imwrite(B / f"pred_back{tag(deg)}.tif", np.clip(np.rint(pb * 255), 0, 255).astype(np.uint8))
        m_model = metrics(p0, pb, mask)
        # interpolation floor: same two resamplings applied to pred(0), no model
        if deg % 90 == 0:
            m_int = metrics(p0, p0, mask)
        else:
            sh = rotated_shape(h, w, deg)
            m_int = metrics(p0, rotate_back(rotate_forward(p0, deg, sh), deg, (h, w)), mask)
        row = dict(angle=deg, **{k: round(v, 4) for k, v in m_model.items()},
                   interp_pearson=round(m_int["pearson"], 4), interp_mae=round(m_int["mae"], 4),
                   interp_dice=round(m_int["dice"], 4))
        rows.append(row); print(row, flush=True)

    with open(out / "metrics.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    (out / "metrics.json").write_text(json.dumps(rows, indent=1))

    # --- metrics vs angle
    ang = [r["angle"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for i, (k, lab) in enumerate([("pearson", "Pearson r vs 0 deg"), ("dice", "Dice (p >= 0.5) vs 0 deg"),
                                  ("mae", "MAE vs 0 deg (probability)")]):
        ax[i].plot(ang, [r[k] for r in rows], "o-", label="model (rotate, infer, rotate back)")
        ax[i].plot(ang, [r["interp_" + k] for r in rows], "s--", c="gray", label="interpolation only (no model)")
        ax[i].set_xlabel("rotation (deg)"); ax[i].set_title(lab); ax[i].grid(alpha=.3)
        ax[i].set_xticks(ang)
    ax[0].legend(fontsize=8)
    fig.suptitle(f"{MODEL} forward - in-plane rotation of the surface render (PHerc0846B seed_3170)")
    fig.tight_layout(); fig.savefig(out / "fig_metrics.png", dpi=110); plt.close(fig)

    # --- crops
    cs = a.crop
    y, x = best_crop(p0, mask, cs)
    (out / "crop.json").write_text(json.dumps({"y": y, "x": x, "size": cs}))
    n = len(backs); fig, ax = plt.subplots(2, n + 1, figsize=(2.3 * (n + 1), 5.0))
    ax[0, 0].imshow(mid[y:y + cs, x:x + cs], cmap="gray"); ax[0, 0].set_title("CT (middle layer)", fontsize=8)
    ax[1, 0].axis("off")
    for i, (deg, pb) in enumerate(backs.items(), start=1):
        c = pb[y:y + cs, x:x + cs]
        ax[0, i].imshow(c, cmap="gray", vmin=0, vmax=1); ax[0, i].set_title(f"{deg} deg", fontsize=9)
        ax[1, i].imshow(c - p0[y:y + cs, x:x + cs], cmap="RdBu_r", vmin=-.5, vmax=.5)
        ax[1, i].set_title("minus 0 deg", fontsize=8)
    for a_ in ax.ravel():
        a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle(f"Predictions rotated back to the original frame - crop {cs}px at (y={y}, x={x}); "
                 "bottom: difference with 0 deg (red = more ink)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig_crops.png", dpi=110); plt.close(fig)

    # --- full views (downsampled)
    k = max(1, max(h, w) // 900)
    sel = [d for d in backs if d in (0, 10, 20, 30, 40, 90)] or list(backs)
    fig, ax = plt.subplots(1, len(sel), figsize=(4 * len(sel), 4.2))
    for a_, d in zip(np.atleast_1d(ax), sel):
        a_.imshow(backs[d][::k, ::k], cmap="gray", vmin=0, vmax=1); a_.set_title(f"{d} deg"); a_.axis("off")
        a_.add_patch(plt.Rectangle((x / k, y / k), cs / k, cs / k, fill=False, ec="orange", lw=1))
    fig.tight_layout(); fig.savefig(out / "fig_full.png", dpi=100); plt.close(fig)
    print("ANALYSE DONE", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("infer"); pi.add_argument("render"); pi.add_argument("checkpoint"); pi.add_argument("out")
    pa = sub.add_parser("analyse"); pa.add_argument("render"); pa.add_argument("out")
    pa.add_argument("--margin", type=int, default=64, help="erosion of the valid area (px) before metrics")
    pa.add_argument("--crop", type=int, default=700)
    for p in (pi, pa):
        p.add_argument("--angles", type=int, nargs="+", default=[0, 5, 10, 15, 20, 25, 30, 35, 40, 90, 180])
    a = ap.parse_args()
    cmd_infer(a) if a.cmd == "infer" else cmd_analyse(a)


if __name__ == "__main__":
    main()
