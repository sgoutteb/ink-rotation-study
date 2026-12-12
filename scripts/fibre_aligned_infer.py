"""Fibre-aligned ink inference: a drop-in wrapper around villa's `infer`.

    python fibre_aligned_infer.py RENDER.zarr CHECKPOINT OUTPUT.tif [--angle A] [infer options...]

1. measures the dominant orientation of the papyrus fibres in the surface render (structure tensor),
2. rotates every layer of the render in its plane so that the fibres lie on the pixel axes,
3. runs `python -m vesuvius.ink_detection.inference.infer` on the rotated render, with the same options,
4. rotates the prediction back onto the original pixel grid and writes OUTPUT.tif
   (same size and dtype as a plain `infer` output, so nothing else in a pipeline changes).

Every option not listed below is passed unchanged to `infer` (e.g. --direction, --overlap, --blend-mode,
--layer-start/--layer-end). A JSON sidecar (OUTPUT.tif.json) records the measured orientation and the
rotation used.

Why: Argus-v3 and Reader-v3 read best when the fibres are horizontal/vertical in the image and worst when
they are at 45 deg to the pixel axes (see the README of this repository).

Requires the `vesuvius` package from https://github.com/ScrollPrize/villa (run from its environment).
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import tifffile
import zarr
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rotation_study import rotate_back, rotate_forward, rotated_shape  # noqa: E402


# ----------------------------------------------------------------------------- fibre orientation
def orientation_field(img, sigma_g=1.5, sigma_t=6.0):
    """Structure tensor of a 2D image -> fibre orientation (deg, 0 = horizontal, + = clockwise on screen,
    in [-90, 90)) and coherence (0..1) per pixel."""
    f = img.astype(np.float32)
    gy = ndimage.gaussian_filter(f, sigma_g, order=(1, 0))
    gx = ndimage.gaussian_filter(f, sigma_g, order=(0, 1))
    jxx = ndimage.gaussian_filter(gx * gx, sigma_t)
    jyy = ndimage.gaussian_filter(gy * gy, sigma_t)
    jxy = ndimage.gaussian_filter(gx * gy, sigma_t)
    theta = np.rad2deg(0.5 * np.arctan2(2 * jxy, jxx - jyy)) + 90.0       # fibre = across the gradient
    theta = (theta + 90.0) % 180.0 - 90.0
    tr = jxx + jyy
    coh = np.where(tr > 1e-6, np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(tr, 1e-6), 0.0)
    return theta, coh


def measure_alignment(layer, valid, tile=1024, max_tiles=36, margin=32):
    """Rotation (deg) that puts the fibres on the pixel axes.

    Papyrus has two roughly orthogonal fibre families, so the orientation is taken modulo 90 deg:
    phi = arg(sum w * exp(4 i theta)) / 4, weights w = coherence^2, over tiles fully inside the surface.
    Returns (rotation = -phi, strength R in 0..1, phi)."""
    h, w = layer.shape
    t = min(tile, h, w)
    inner = ndimage.binary_erosion(valid, iterations=margin) if valid.any() else valid
    cands = []
    for y in range(0, h - t + 1, max(1, t // 2)):
        for x in range(0, w - t + 1, max(1, t // 2)):
            frac = inner[y:y + t, x:x + t].mean()
            if frac > 0.9:
                cands.append((frac, y, x))
    if not cands:                                           # small or irregular surface: use it whole
        cands = [(1.0, 0, 0)]; t_h, t_w = h, w
    else:
        t_h = t_w = t
    rng = np.random.default_rng(0)
    if len(cands) > max_tiles:
        cands = [cands[i] for i in rng.choice(len(cands), max_tiles, replace=False)]
    s = 0j; sw = 0.0
    for _, y, x in cands:
        th, coh = orientation_field(layer[y:y + t_h, x:x + t_w])
        m = inner[y:y + t_h, x:x + t_w]
        wgt = (coh ** 2)[m]
        s += np.sum(wgt * np.exp(4j * np.deg2rad(th[m]))); sw += float(wgt.sum())
    if sw == 0:
        return 0.0, 0.0, 0.0
    phi = float(np.rad2deg(np.angle(s)) / 4.0)              # in (-45, 45]
    return -phi, float(abs(s) / sw), phi


# ----------------------------------------------------------------------------- rotated render
def write_rotated(src, dst, deg):
    """Rotate every layer of an OME-zarr render (level 0) by deg and write a render-like OME-zarr
    (levels 0..5; levels 1..5 are max-pooled and only used by `infer` to skip empty tiles)."""
    root = zarr.open(str(src), mode="r")
    a0 = root["0"] if "0" in root else root
    D, h, w = a0.shape
    H, W = (h, w) if deg % 180 == 0 else ((w, h) if deg % 90 == 0 else rotated_shape(h, w, deg))
    rot = np.empty((D, H, W), np.uint8)
    for z in range(D):
        rot[z] = np.clip(np.rint(rotate_forward(np.asarray(a0[z]), deg, (H, W))), 0, 255).astype(np.uint8)
    g = zarr.open_group(str(dst), mode="w", zarr_format=2)
    attrs = dict(getattr(root, "attrs", {}))
    attrs["canvas_size"] = [W, H]; attrs["fibre_alignment_rotation_deg"] = deg
    g.attrs.update(attrs)
    lvl = rot
    for i in range(6):
        g.create_array(str(i), shape=lvl.shape, chunks=(D, 128, 128), dtype=np.uint8)[:] = lvl
        p = np.pad(lvl, ((0, 0), (0, lvl.shape[1] % 2), (0, lvl.shape[2] % 2)))
        lvl = p.reshape(D, p.shape[1] // 2, 2, p.shape[2] // 2, 2).max(axis=(2, 4))
    return (h, w), (H, W)


def run_infer(zarr_path, ckpt, out_tif, extra):
    cmd = [sys.executable, "-m", "vesuvius.ink_detection.inference.infer", str(zarr_path), str(ckpt), str(out_tif), *extra]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("render", help="surface render (OME-zarr from vc_render_tifxyz)")
    ap.add_argument("checkpoint")
    ap.add_argument("output", help="prediction TIFF, same grid as a plain `infer` output")
    ap.add_argument("--angle", type=float, default=None,
                    help="force the rotation in degrees (default: measured from the fibres; 0 = plain infer)")
    ap.add_argument("--min-strength", type=float, default=0.05,
                    help="skip the rotation when the fibre orientation is too weak (R below this)")
    ap.add_argument("--min-angle", type=float, default=2.0, help="skip rotations smaller than this (deg)")
    ap.add_argument("--orientation-layer", type=int, default=None,
                    help="render layer used to measure the fibres (default: middle layer)")
    ap.add_argument("--tmp", default=None, help="folder for the temporary rotated render (default: system temp)")
    ap.add_argument("--keep-temp", action="store_true")
    ap.add_argument("--measure-only", action="store_true", help="print the measured rotation and exit")
    a, extra = ap.parse_known_args()

    t0 = time.time()
    root = zarr.open(a.render, mode="r")
    a0 = root["0"] if "0" in root else root
    D = a0.shape[0]
    zl = (D - 1) // 2 if a.orientation_layer is None else a.orientation_layer
    layer = np.asarray(a0[zl])
    valid = layer > 0
    rot, strength, phi = measure_alignment(layer, valid)
    info = {"fibre_orientation_mod90_deg": phi, "strength": strength, "measured_rotation_deg": rot,
            "orientation_layer": zl}
    deg = rot if a.angle is None else a.angle
    if a.angle is None and (strength < a.min_strength or abs(deg) < a.min_angle):
        deg = 0.0
    deg = float(round(deg, 1))
    info["applied_rotation_deg"] = deg
    print(json.dumps(info), flush=True)
    if a.measure_only:
        return

    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    if deg == 0:
        run_infer(a.render, a.checkpoint, out, extra)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="fibre_aligned_", dir=a.tmp))
        try:
            (h, w), (H, W) = write_rotated(a.render, tmp / "render_rot.zarr", deg)
            run_infer(tmp / "render_rot.zarr", a.checkpoint, tmp / "pred_rot.tif", extra)
            p = tifffile.imread(tmp / "pred_rot.tif")
            assert p.shape == (H, W), (p.shape, (H, W))
            back = rotate_back(p.astype(np.float32), deg, (h, w))
            dt = p.dtype
            if np.issubdtype(dt, np.integer):
                back = np.clip(np.rint(back), np.iinfo(dt).min, np.iinfo(dt).max)
            tifffile.imwrite(out, back.astype(dt), compression="zlib")
        finally:
            if not a.keep_temp:
                shutil.rmtree(tmp, ignore_errors=True)
            else:
                print("temporary files kept in", tmp)
    info["seconds"] = round(time.time() - t0, 1)
    Path(str(out) + ".json").write_text(json.dumps(info, indent=1))
    print("fibre-aligned prediction ->", out, flush=True)


if __name__ == "__main__":
    main()
