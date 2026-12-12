"""Prepare evaluation crops from the public ink-label dataset (Hugging Face bucket scrollprize/datasets, ink/).

For one segment: finds the labelled areas (supervision_mask_v2 AND validation_mask_v2), downloads only the
surface-volume chunks that cover them (OME-zarr level 0, 65 layers), bins 2x2x2 (4.68 um -> 9.36 um, the
resolution of the 9 um ink models), and writes per region:
  render.zarr      render-like OME-zarr (32 layers, levels 0..5) for `infer` / `fibre_aligned_infer.py`
  ink.tif          ink label (uint8 0/255, binned: majority)
  mask.tif         evaluated pixels (uint8 0/255: labelled AND validation, binned: all 4 pixels)
  region.json      bbox in the full-resolution segment, source files

Downloaded chunks are cached (raw bytes) so the script can be resumed.

  python prepare_labelled_regions.py 841/w00 LABELS_DIR CACHE_DIR OUT_DIR
"""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
import zarr
from scipy import ndimage

RES = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/"


def fetch(url, dst, tries=5):
    if dst.exists():
        return
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                data = r.read()
            tmp = dst.with_suffix(".part"); tmp.write_bytes(data); tmp.rename(dst)
            return
        except urllib.error.HTTPError as e:
            if e.code == 404:                       # missing chunk = fill value (0)
                dst.write_bytes(b""); return
            err = e
        except Exception as e:  # noqa: BLE001
            err = e
    raise RuntimeError(f"{url}: {err}")


def regions(mask, merge_px=512, margin=256, step=8):
    """Bounding boxes (full resolution) of the labelled areas, close areas merged; even coordinates."""
    small = mask[::step, ::step]
    lab, n = ndimage.label(ndimage.binary_dilation(small, iterations=merge_px // step))
    out = []
    H, W = mask.shape
    for b in ndimage.find_objects(lab):
        y0 = max(0, b[0].start * step - margin); y1 = min(H, b[0].stop * step + margin)
        x0 = max(0, b[1].start * step - margin); x1 = min(W, b[1].stop * step + margin)
        y0 -= y0 % 2; x0 -= x0 % 2; y1 -= (y1 - y0) % 2; x1 -= (x1 - x0) % 2
        out.append((y0, y1, x0, x1))
    return out


def write_render(dst, vol, voxel_um):
    D = vol.shape[0]
    g = zarr.open_group(str(dst), mode="w", zarr_format=2)
    ds = []
    lvl = vol
    for i in range(6):
        g.create_array(str(i), shape=lvl.shape, chunks=(D, 128, 128), dtype=np.uint8)[:] = lvl
        ds.append({"path": str(i), "coordinateTransformations": [
            {"type": "scale", "scale": [voxel_um, voxel_um * 2 ** i, voxel_um * 2 ** i]},
            {"type": "translation", "translation": [0.0, 0.0, 0.0]}]})
        p = np.pad(lvl, ((0, 0), (0, lvl.shape[1] % 2), (0, lvl.shape[2] % 2)))
        lvl = p.reshape(D, p.shape[1] // 2, 2, p.shape[2] // 2, 2).max(axis=(2, 4))
    g.attrs.update({"canvas_size": [vol.shape[2], vol.shape[1]], "chunk_size": [D, 128, 128],
                    "multiscales": [{"axes": [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"],
                                     "datasets": ds}]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("segment", help="scroll/segment inside the ink/ bucket, e.g. 841/w00")
    ap.add_argument("labels", help="folder with <seg>_inklabels_v2.tif, _supervision_mask_v2.tif, _validation_mask_v2.tif")
    ap.add_argument("cache"); ap.add_argument("out")
    ap.add_argument("--voxel-um", type=float, default=4.681, help="voxel size of the dataset volume")
    ap.add_argument("--bin", type=int, default=2, help="binning in x, y and z (2: 4.68 -> 9.36 um)")
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    seg = a.segment.split("/")[-1]
    L = Path(a.labels)
    ink = tifffile.imread(L / f"{seg}_inklabels_v2.tif") > 0
    sup = tifffile.imread(L / f"{seg}_supervision_mask_v2.tif") > 0
    val = tifffile.imread(L / f"{seg}_validation_mask_v2.tif") > 0
    m = sup & val

    za = json.loads(urllib.request.urlopen(f"{RES}{a.segment}/{seg}.zarr/0/.zarray", timeout=60).read())
    D, H, W = za["shape"]; cz, cy, cx = za["chunks"]
    assert za["dtype"] == "|u1" and za["compressor"] is None and cz == D, za
    sep = za.get("dimension_separator", ".")
    assert (H, W) == ink.shape, ((H, W), ink.shape)
    cache = Path(a.cache) / seg; cache.mkdir(parents=True, exist_ok=True)
    b = a.bin

    for i, (y0, y1, x0, x1) in enumerate(regions(m)):
        od = Path(a.out) / f"{seg}_r{i}"
        if (od / "region.json").exists():
            print("done already:", od); continue
        od.mkdir(parents=True, exist_ok=True)
        keys = [(yy, xx) for yy in range(y0 // cy, (y1 - 1) // cy + 1) for xx in range(x0 // cx, (x1 - 1) // cx + 1)]
        print(f"{seg} region {i}: y {y0}-{y1} x {x0}-{x1}, {len(keys)} chunks", flush=True)
        with ThreadPoolExecutor(a.threads) as ex:
            list(ex.map(lambda k: fetch(f"{RES}{a.segment}/{seg}.zarr/0/0{sep}{k[0]}{sep}{k[1]}",
                                        cache / f"0.{k[0]}.{k[1]}"), keys))
        vol = np.zeros((D, y1 - y0, x1 - x0), np.uint8)
        for (yy, xx) in keys:
            raw = (cache / f"0.{yy}.{xx}").read_bytes()
            if not raw:
                continue
            c = np.frombuffer(raw, np.uint8).reshape(cz, cy, cx)
            gy0, gx0 = yy * cy, xx * cx
            sy0, sy1 = max(y0, gy0), min(y1, gy0 + cy); sx0, sx1 = max(x0, gx0), min(x1, gx0 + cx)
            vol[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = c[:, sy0 - gy0:sy1 - gy0, sx0 - gx0:sx1 - gx0]
        Dz = (D // b) * b                                       # 65 -> 64 layers -> 32
        h, w = (y1 - y0) // b, (x1 - x0) // b
        v = np.empty((Dz // b, h, w), np.uint8)                 # bin layer group by layer group (low memory)
        for k in range(Dz // b):
            s = vol[k * b:(k + 1) * b].astype(np.uint16).sum(axis=0)
            s = s[:h * b, :w * b].reshape(h, b, w, b).sum(axis=(1, 3))
            v[k] = np.clip(np.rint(s / float(b ** 3)), 0, 255).astype(np.uint8)
        del vol
        write_render(od / "render.zarr", v, a.voxel_um * b)
        ik = ink[y0:y1, x0:x1].reshape(h, b, w, b).mean(axis=(1, 3)) >= 0.5
        mk = m[y0:y1, x0:x1].reshape(h, b, w, b).all(axis=(1, 3))
        tifffile.imwrite(od / "ink.tif", (ik * 255).astype(np.uint8), compression="zlib")
        tifffile.imwrite(od / "mask.tif", (mk * 255).astype(np.uint8), compression="zlib")
        (od / "region.json").write_text(json.dumps({
            "segment": a.segment, "bbox_full_res": [y0, y1, x0, x1], "bin": b,
            "voxel_um": a.voxel_um * b, "layers": Dz // b, "shape": [h, w],
            "evaluated_px": int(mk.sum()), "ink_fraction": float(ik[mk].mean()) if mk.any() else None,
            "labels": "inklabels_v2, supervision_mask_v2 AND validation_mask_v2"}, indent=1))
        print(f"  -> {od} ({Dz // b} x {h} x {w}, {int(mk.sum())} evaluated px, ink {ik[mk].mean():.3f})", flush=True)


if __name__ == "__main__":
    main()
