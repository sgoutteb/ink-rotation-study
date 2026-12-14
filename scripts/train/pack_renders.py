"""Pack surface renders for a Kaggle dataset (or any upload) used by finetune_rotation.py.

A render OME-zarr holds thousands of small chunk files, which upload badly. This script writes one .zip
per render (only the levels the training reads: 0 and 3) and a sources.json describing each one:

    python pack_renders.py OUT_DIR \
        "D:/renders/PHerc0306B_seg.zarr,forward,,train" \
        "D:/renders/PHerc0172_seg.zarr,reverse,,train" \
        "D:/renders/PHerc0846B_seg.zarr,forward,5,val"

Each argument: PATH,DIRECTION,Z0,ROLE
    DIRECTION  forward | reverse (as for `infer --direction`)
    Z0         first layer of the 17-layer window, empty = centred
    ROLE       train | val (val = held out, used only for the validation curves)

Then upload OUT_DIR as a Kaggle dataset: the website (Datasets > New Dataset, drop the folder), or
`kaggle datasets create -p OUT_DIR` after editing the generated dataset-metadata.json.
Do not include the evaluation data (PHerc0841 label regions).
"""
import argparse
import json
import os
import re
import zipfile
from pathlib import Path

KEEP_LEVELS = {"0", "3"}


def safe_name(path):
    p = Path(path.rstrip("/\\"))
    parts = [x for x in p.parts[-3:] if x not in ("/", "\\")]
    name = "_".join(parts)
    name = re.sub(r"\.zarr$", "", name)
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[-100:] + ".zarr"


def pack(src, dst_zip, top):
    src = Path(src)
    n, size = 0, 0
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for root, dirs, files in os.walk(src):
            rel = Path(root).relative_to(src)
            if rel.parts and rel.parts[0] not in KEEP_LEVELS and rel.parts[0].isdigit():
                dirs[:] = []
                continue
            for f in files:
                fp = Path(root) / f
                z.write(fp, str(Path(top) / rel / f))
                n += 1; size += fp.stat().st_size
    return n, size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("renders", nargs="+", help="PATH,DIRECTION,Z0,ROLE")
    ap.add_argument("--title", default="ink rotation fine-tune renders")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    sources = {}
    for spec in a.renders:
        parts = (spec.split(",") + ["", "", ""])[:4]
        path, direction, z0, role = [p.strip() for p in parts]
        direction = direction or "forward"; role = role or "train"
        if direction not in ("forward", "reverse") or role not in ("train", "val"):
            raise SystemExit(f"bad spec: {spec}")
        region_json = Path(path).parent / "region.json"            # made by prepare_labelled_regions.py
        seg = json.load(open(region_json)).get("segment", "") if region_json.exists() else ""
        if "0841" in path or "/841/" in path.replace("\\", "/") or seg.startswith("841/"):
            raise SystemExit(f"{path}: PHerc0841 is the evaluation set, keep it out of training")
        if not (Path(path) / "0").exists():
            raise SystemExit(f"{path}: no level 0 found (expected an OME-zarr render)")
        name = safe_name(path)
        zp = out / (name + ".zip")
        n, size = pack(path, zp, name)
        sources[name] = {"direction": direction, "z0": int(z0) if z0 else None, "role": role,
                         "original_path": str(path)}
        print(f"{name}: {n} files, {size / 1e9:.2f} GB -> {zp.name}", flush=True)
    json.dump(sources, open(out / "sources.json", "w"), indent=1)
    meta = out / "dataset-metadata.json"
    if not meta.exists():
        json.dump({"title": a.title, "id": "YOUR_KAGGLE_USERNAME/ink-rotation-renders",
                   "licenses": [{"name": "other"}]}, open(meta, "w"), indent=1)
    print(f"written {out / 'sources.json'}")


if __name__ == "__main__":
    main()
