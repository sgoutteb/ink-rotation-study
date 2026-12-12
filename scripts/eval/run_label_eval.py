"""Evaluate plain vs fibre-aligned inference against public ink labels.

For every region prepared by prepare_labelled_regions.py (render.zarr, ink.tif, mask.tif):
  1. measures the fibre orientation (fibre_aligned_infer.measure_alignment),
  2. picks the layer direction per segment (forward / reverse) from the first model at 0 deg (best AUC),
  3. for each model runs three orientations in that direction:
       original  - plain inference (rotation 0)
       aligned   - fibres on the pixel axes (measured rotation)
       diagonal  - fibres at 45 deg to the pixel axes (measured rotation + 45), worst case control
  4. computes AUC, average precision, best F1 and F1 at p >= 0.5 on the labelled pixels, per region,
     per segment and pooled, and writes results.json / results.md.

All inferences go through fibre_aligned_infer.py (rotation 0 = plain `infer`), same options:
  --overlap 0.5 --blend-mode hann --direction <dir> --layer-start c-8 --layer-end c+9 (central 17 layers).

  python run_label_eval.py REGIONS_DIR OUT_DIR --model Argus-v3=argus-v3.pth --model Reader-v3=reader-v3.pth
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import tifffile
import zarr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fibre_aligned_infer import measure_alignment  # noqa: E402

TOOL = HERE.parent / "fibre_aligned_infer.py"
WINDOW = 17


# ----------------------------------------------------------------------------- metrics
def hists(pred, ink, mask):
    p = pred[mask]; y = ink[mask]
    if p.dtype != np.uint8:
        p = np.clip(np.rint(p * 255 if p.max() <= 1.0 else p), 0, 255).astype(np.uint8)
    return (np.bincount(p[y], minlength=256).astype(np.float64),
            np.bincount(p[~y], minlength=256).astype(np.float64))


def scores(hp, hn):
    P, N = hp.sum(), hn.sum()
    tp = np.cumsum(hp[::-1])[::-1]; fp = np.cumsum(hn[::-1])[::-1]          # pred >= t, t = 0..255
    tpr = np.r_[tp / P, 0.0]; fpr = np.r_[fp / N, 0.0]
    trapz = getattr(np, "trapezoid", None) or np.trapz
    auc = float(trapz(tpr[::-1], fpr[::-1]))
    prec = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) > 0)
    rec = tp / P
    rec_next = np.r_[rec[1:], 0.0]
    ap = float(np.sum((rec - rec_next) * prec))
    f1 = 2 * tp / (2 * tp + fp + (P - tp))
    t = int(np.argmax(f1))
    return {"auc": auc, "ap": ap, "best_f1": float(f1[t]), "best_f1_threshold": t / 255,
            "f1_at_0.5": float(f1[128]), "ink_fraction": float(P / (P + N)),
            "mean_p_ink": float((hp * np.arange(256)).sum() / P / 255),
            "mean_p_background": float((hn * np.arange(256)).sum() / N / 255)}


# ----------------------------------------------------------------------------- inference
def infer(region, ckpt, out, angle, direction, depth):
    if out.exists():
        return
    s = (depth - 1) // 2 - WINDOW // 2
    cmd = [sys.executable, str(TOOL), str(region / "render.zarr"), str(ckpt), str(out), "--angle", f"{angle:.1f}",
           "--tmp", str(out.parent), "--overlap", "0.5", "--blend-mode", "hann", "--direction", direction,
           "--layer-start", str(s), "--layer-end", str(s + WINDOW)]
    print("+", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True)


def wrap(a):
    return (a + 90.0) % 180.0 - 90.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("regions"); ap.add_argument("out")
    ap.add_argument("--model", action="append", required=True, help="Label=checkpoint.pth (first one picks the direction)")
    a = ap.parse_args()
    models = dict(m.split("=", 1) for m in a.model)
    first = next(iter(models))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    regs = sorted(p for p in Path(a.regions).iterdir() if (p / "region.json").exists())

    data, info = {}, {}
    for r in regs:
        root = zarr.open(str(r / "render.zarr"), mode="r"); D = root["0"].shape[0]
        mid = np.asarray(root["0"][(D - 1) // 2])
        rot, strength, phi = measure_alignment(mid, mid > 0)
        meta = json.loads((r / "region.json").read_text())
        info[r.name] = {"segment": meta["segment"], "depth": D, "aligned_rotation": round(rot, 1),
                        "diagonal_rotation": round(wrap(rot + 45.0), 1), "orientation_strength": round(strength, 3),
                        "fibre_orientation_mod90": round(phi, 1), "evaluated_px": meta["evaluated_px"]}
        data[r.name] = (tifffile.imread(r / "ink.tif") > 0, tifffile.imread(r / "mask.tif") > 0)
        print(r.name, info[r.name], flush=True)

    # 1. direction per segment from the first model at 0 deg
    direction = {}
    for seg in sorted({v["segment"] for v in info.values()}):
        best = None
        for d in ("forward", "reverse"):
            hp = np.zeros(256); hn = np.zeros(256)
            for r in regs:
                if info[r.name]["segment"] != seg:
                    continue
                f = out / r.name / f"{first}_{d}_original.tif"; f.parent.mkdir(exist_ok=True)
                infer(r, models[first], f, 0.0, d, info[r.name]["depth"])
                p, q = hists(tifffile.imread(f), *data[r.name]); hp += p; hn += q
            auc = scores(hp, hn)["auc"]
            print(f"{seg} {d}: AUC {auc:.3f}", flush=True)
            if best is None or auc > best[1]:
                best = (d, auc)
        direction[seg] = best[0]

    # 2. three orientations per model
    conds = ("original", "aligned", "diagonal")
    results = {"regions": info, "direction": direction, "models": {}}
    for m, ck in models.items():
        H = {c: {} for c in conds}
        for r in regs:
            d = direction[info[r.name]["segment"]]
            for c in conds:
                ang = {"original": 0.0, "aligned": info[r.name]["aligned_rotation"],
                       "diagonal": info[r.name]["diagonal_rotation"]}[c]
                f = out / r.name / f"{m}_{d}_{c}.tif"
                infer(r, ck, f, ang, d, info[r.name]["depth"])
                H[c][r.name] = hists(tifffile.imread(f), *data[r.name])
        res = {}
        for c in conds:
            per_region = {k: scores(*v) for k, v in H[c].items()}
            segs = {}
            for k, (hp, hn) in H[c].items():
                s = info[k]["segment"]; a0, b0 = segs.get(s, (0, 0)); segs[s] = (a0 + hp, b0 + hn)
            pooled = (sum(v[0] for v in H[c].values()), sum(v[1] for v in H[c].values()))
            res[c] = {"pooled": scores(*pooled), "per_segment": {s: scores(*v) for s, v in segs.items()},
                      "per_region": per_region}
        results["models"][m] = res
        (out / "results.json").write_text(json.dumps(results, indent=1))

    # 3. markdown summary
    lines = ["| model | orientation | AUC | AP | best F1 | F1 @ 0.5 | mean p (ink) | mean p (background) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for m, res in results["models"].items():
        for c in conds:
            s = res[c]["pooled"]
            lines.append(f"| {m} | {c} | {s['auc']:.4f} | {s['ap']:.4f} | {s['best_f1']:.4f} | {s['f1_at_0.5']:.4f} | "
                         f"{s['mean_p_ink']:.3f} | {s['mean_p_background']:.3f} |")
    lines += ["", "| model | region | rotation aligned | AUC original | AUC aligned | AUC diagonal | AP original | AP aligned | AP diagonal |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, res in results["models"].items():
        for k in info:
            g = lambda c, key: res[c]["per_region"][k][key]  # noqa: E731
            lines.append(f"| {m} | {k} | {info[k]['aligned_rotation']} | {g('original','auc'):.4f} | {g('aligned','auc'):.4f} | "
                         f"{g('diagonal','auc'):.4f} | {g('original','ap'):.4f} | {g('aligned','ap'):.4f} | {g('diagonal','ap'):.4f} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("EVAL DONE", flush=True)


if __name__ == "__main__":
    main()
