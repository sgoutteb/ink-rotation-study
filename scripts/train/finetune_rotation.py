"""Rotation-consistency fine-tuning of a villa flat ink model (Argus-v3, Reader-v3, ...).

Goal: the same model, the same pipeline (`infer`), new weights that give the fibre-aligned quality at any
in-plane angle.

Self-distillation, no labels needed:
  * teacher = the original checkpoint, frozen. It sees each patch rotated so that the papyrus fibres lie on
    the pixel axes (its best case, see the README) - optionally twice, at alpha and alpha + 90 deg, averaged;
  * student = a copy of the same checkpoint, trained. It sees the same patch rotated by a random angle
    theta in [0, 360) (25 % of the time an exact multiple of 90 deg, i.e. no interpolation, like `infer`);
  * target = the teacher probability map rotated by (theta - alpha) onto the student patch;
  * loss = masked BCE between student logits and that soft target (+ optional soft Dice), weighted by the
    Hann window `infer` uses to blend its patches (the patch centre matters most);
  * optional L2-SP anchor (--anchor): a penalty on the distance to the original weights, so that the student
    does not forget the scrolls that are not in its few training renders.

The teacher is computed exactly as `infer` does by default: patches of the checkpoint's crop_size (384 px for
Argus-v3), each normalised on its own (robust MAD), stride half a patch (overlap 0.5), blended with a Hann
window, sigmoid before upsampling. The student is one such patch normalised on its own, like one `infer` patch. So teacher and student see the same context and
normalisation, and the only thing the student has to learn is the angle. (A first version ran the teacher on
one 448 px patch and the student on 256 px: the student also had to learn that change, and it washed out.)

The written checkpoint has the same layout as the original ({"model", "config", "step"}), so it is a drop-in
replacement for `python -m vesuvius.ink_detection.inference.infer RENDER.zarr NEW.pth out.tif ...`.

    python finetune_rotation.py --init argus-v3.pth --out runs/argus_rot \
        --source "D:/renders/PHerc0846B_seg.zarr,forward,5" \
        --source "D:/renders/PHerc0306B_seg.zarr,forward" \
        --val-source "D:/renders/other_seg.zarr,reverse"

--source PATH[,DIRECTION[,Z0]]
    PATH       render OME-zarr (vc_render_tifxyz output, or render.zarr from prepare_labelled_regions.py)
    DIRECTION  forward (default) or reverse: layer order used by `infer --direction`
    Z0         first layer of the 17-layer window (default: centred, like `infer` without --layer-start)

Keep the evaluation data out of the sources (for this repository: the PHerc0841 label regions).

Requires the `vesuvius` package (ScrollPrize/villa) and a CUDA GPU (tested target: RTX 3060 12 GB).
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import zarr
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fibre_aligned_infer import measure_alignment  # noqa: E402

from vesuvius.image_proc.intensity.normalization import normalize_robust  # noqa: E402
from vesuvius.ink_detection.config import InkConfig  # noqa: E402
from vesuvius.ink_detection.inference.inference_runtime import TargetModel  # noqa: E402
from vesuvius.ink_detection.models.checkpoint import load_checkpoint, select_inference_weights  # noqa: E402
from vesuvius.ink_detection.models.model import make_model  # noqa: E402


# ----------------------------------------------------------------------------- geometry
from rotation_study import _M  # noqa: E402  (y, x) rotation matrix, same convention as the study


def rot_crop(img, deg, size, order=1):
    """Rotate a 2D image by deg (clockwise on screen, same convention as rotation_study.py) around its
    centre and return the centred size x size crop (float32)."""
    h, w = img.shape
    k = deg / 90.0
    if abs(k - round(k)) < 1e-9:                                  # exact: no interpolation
        r = np.rot90(img, k=-int(round(k)) % 4)
        y0, x0 = (r.shape[0] - size) // 2, (r.shape[1] - size) // 2
        return np.ascontiguousarray(r[y0:y0 + size, x0:x0 + size], dtype=np.float32)
    c0 = np.array([(h - 1) / 2, (w - 1) / 2]); c1 = np.array([(size - 1) / 2, (size - 1) / 2])
    M = _M(-np.deg2rad(deg))
    return ndimage.affine_transform(img.astype(np.float32), M, offset=c0 - M @ c1,
                                    output_shape=(size, size), order=order, cval=0.0)


def rot_stack(stack, deg, size):
    return np.stack([rot_crop(layer, deg, size) for layer in stack])


def border_mask(size, border):
    m = np.zeros((size, size), np.float32)
    m[border:size - border, border:size - border] = 1
    return m


def hann2d(size):
    """Hann blend weight of `infer` (villa compute_importance_map_2d, mode hann: floored at 0.001)."""
    w = np.hanning(size).astype(np.float32)
    w = np.outer(w, w); w /= max(float(w.max()), 1e-12)
    return np.maximum(w, 0.001).astype(np.float32)


def tile_positions(length, patch, stride):
    """villa infer _sliding_positions_1d: regular grid plus a last position flush with the end."""
    if length <= patch:
        return [0]
    pos = list(range(0, length - patch + 1, max(1, stride)))
    if pos[-1] != length - patch:
        pos.append(length - patch)
    return pos


def _pct_sorted(s, q):
    """numpy-style linear percentile of rows already sorted along dim 1."""
    n = s.shape[1]
    pos = q * (n - 1)
    lo = int(math.floor(pos)); hi = min(lo + 1, n - 1); f = pos - lo
    return s[:, lo] * (1 - f) + s[:, hi] * f


def normalize_robust_t(x):
    """Torch version of vesuvius normalize_robust (defaults: clip 1/99 percentiles, median, 1.4826 MAD,
    same fallbacks), one normalisation per item of the batch. x: N,... float32 -> same shape."""
    shp = x.shape
    v = x.reshape(shp[0], -1).float()
    std_pre = v.std(dim=1, unbiased=False)
    s = torch.sort(v, dim=1).values
    lo, hi = _pct_sorted(s, 0.01), _pct_sorted(s, 0.99)
    v = torch.maximum(torch.minimum(v, hi[:, None]), lo[:, None])
    s = torch.maximum(torch.minimum(s, hi[:, None]), lo[:, None])      # clipping keeps the order
    med = _pct_sorted(s, 0.5)
    mad = _pct_sorted(torch.sort((v - med[:, None]).abs(), dim=1).values, 0.5)
    smad = 1.4826 * mad
    span = (hi - lo) / 2
    fb = torch.where(std_pre >= 1e-6, std_pre, torch.where(span >= 1e-6, span, torch.ones_like(span)))
    smad = torch.where(torch.isfinite(smad) & (smad >= 1e-6), smad, fb)
    out = (v - med[:, None]) / smad[:, None]
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape(shp)


# ----------------------------------------------------------------------------- data
def parse_source(spec):
    parts = [p.strip() for p in spec.split(",")]
    path = parts[0]
    direction = parts[1] if len(parts) > 1 and parts[1] else "forward"
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be forward or reverse: {spec}")
    z0 = int(parts[2]) if len(parts) > 2 and parts[2] else None
    return {"path": path, "direction": direction, "z0": z0}


def open_level(path, level):
    root = zarr.open(path, mode="r")
    if hasattr(root, "shape"):
        return root
    return root[str(level)] if str(level) in root else root["0"]


class Source:
    """One render: valid crop centres, global fibre alignment, layer window."""

    def __init__(self, spec, raw_size, depth, occupancy_level=3):
        self.path, self.direction = spec["path"], spec["direction"]
        a0 = open_level(self.path, 0)
        self.D, self.H, self.W = a0.shape
        if self.D < depth:
            raise ValueError(f"{self.path}: {self.D} layers < model depth {depth}")
        self.z0 = (self.D - depth) // 2 if spec["z0"] is None else spec["z0"]
        self.z0 = int(np.clip(self.z0, 0, self.D - depth))
        # valid surface from a low-resolution level (any non-zero voxel), eroded so that the raw crop
        # (raw_size) is fully inside the surface
        lv = open_level(self.path, occupancy_level)
        f = self.H / lv.shape[1]
        occ = np.asarray(lv[:]).any(axis=0)
        r = int(math.ceil(raw_size / 2 / f)) + 1
        inner = ndimage.binary_erosion(occ, iterations=r) if occ.any() else occ
        ys, xs = np.nonzero(inner)
        self.centres = np.stack([(ys + 0.5) * f, (xs + 0.5) * f], 1).astype(np.int64)
        # global fibre orientation (fallback when a crop is too weak to measure)
        mid = np.asarray(a0[self.D // 2])
        self.alpha, self.strength, _ = measure_alignment(mid, mid > 0)
        print(f"[source] {self.path}: {self.D}x{self.H}x{self.W}, {self.direction}, layers "
              f"{self.z0}-{self.z0 + depth - 1}, {len(self.centres)} crop centres, "
              f"fibre alignment {self.alpha:+.1f} deg (R {self.strength:.2f})", flush=True)


class RotationPairs(Dataset):
    """Yields (teacher inputs, student input, angles, masks) for one random crop."""

    def __init__(self, specs, n_items, raw_size, teacher_size, student_size, depth, z_jitter,
                 p_exact90, teacher_tta, min_local_strength, seed, fixed=False):
        self.specs = specs
        self.n_items = n_items
        self.raw, self.T, self.S, self.depth = raw_size, teacher_size, student_size, depth
        self.z_jitter, self.p_exact90 = z_jitter, p_exact90
        self.teacher_tta, self.min_local_strength = teacher_tta, min_local_strength
        self.seed, self.fixed = seed, fixed
        self.sources = None
        self.arrays = None

    def _lazy(self):
        if self.sources is None:
            self.sources = [Source(s, self.raw, self.depth) for s in self.specs]
            self.sources = [s for s in self.sources if len(s.centres)]
            if not self.sources:
                raise RuntimeError("no source has a crop fully inside the surface; lower --raw-size")
            self.arrays = [open_level(s.path, 0) for s in self.sources]
            sizes = np.array([len(s.centres) for s in self.sources], np.float64)
            self.p_source = np.sqrt(sizes) / np.sqrt(sizes).sum()      # big renders do not dominate

    def __len__(self):
        return self.n_items

    def __getitem__(self, i):
        self._lazy()
        rng = np.random.default_rng((self.seed, i) if self.fixed else None)
        si = rng.choice(len(self.sources), p=self.p_source)
        src, arr = self.sources[si], self.arrays[si]
        cy, cx = src.centres[rng.integers(len(src.centres))]
        h = self.raw // 2
        y0, x0 = int(cy) - h, int(cx) - h
        dz = 0 if self.fixed else int(rng.integers(-self.z_jitter, self.z_jitter + 1))
        z0 = int(np.clip(src.z0 + dz, 0, src.D - self.depth))
        raw = np.asarray(arr[z0:z0 + self.depth, y0:y0 + self.raw, x0:x0 + self.raw])
        if src.direction == "reverse":
            raw = raw[::-1]
        raw = raw.astype(np.float32)

        # fibre alignment: local measurement on this crop, global value if the crop is too weak
        mid = raw[self.depth // 2]
        a_loc, s_loc, _ = measure_alignment(mid, mid > 0, tile=self.raw)
        alpha = a_loc if s_loc >= self.min_local_strength else src.alpha

        # student angle: random, sometimes an exact multiple of 90 deg (no interpolation, like `infer`)
        if rng.random() < self.p_exact90:
            theta = 90.0 * int(rng.integers(4))
        else:
            theta = float(rng.uniform(0, 360))

        t_angles = [alpha, alpha + 90.0] if self.teacher_tta else [alpha]
        # teacher: raw (rotated) intensities; it is tiled and each tile normalised on the GPU, like `infer`
        teach = np.stack([rot_stack(raw, a, self.T) for a in t_angles])
        stud = normalize_robust(rot_stack(raw, theta, self.S))
        valid = (rot_crop((raw != 0).all(axis=0).astype(np.float32), theta, self.S, order=0) > 0.5)
        return (torch.from_numpy(np.ascontiguousarray(teach, np.float32)).unsqueeze(1),   # K,1,Z,T,T
                torch.from_numpy(np.ascontiguousarray(stud, np.float32)).unsqueeze(0),    # 1,Z,S,S
                torch.tensor([theta - a for a in t_angles], dtype=torch.float32),
                torch.from_numpy(valid.astype(np.float32)))


# ----------------------------------------------------------------------------- model
def build(ckpt_path):
    payload = load_checkpoint(ckpt_path)
    config = InkConfig.from_mapping(payload["config"])
    if config.data.mode != "flat":
        raise ValueError("only flat checkpoints are supported")
    _, state = select_inference_weights(payload, source=ckpt_path)
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    base = make_model(config)
    inc = base.load_state_dict(state, strict=False)
    if inc.missing_keys or inc.unexpected_keys:
        print(f"[model] missing {len(inc.missing_keys)} / unexpected {len(inc.unexpected_keys)} keys",
              flush=True)
    model = TargetModel(base, input_pad_depth_to=config.model.input_pad_depth_to)
    depth = int(config.model.crop_size[0])
    model.infer_patch = int(config.model.crop_size[1])        # the patch size `infer` tiles with
    return payload, base, model, depth


def probs_hw(model, x):
    """Probabilities at the input size, as `infer` computes them (logits_to_probabilities: sigmoid, then
    bilinear upsampling to the patch size)."""
    p = model(x).float().sigmoid()
    if p.shape[-2:] != x.shape[-2:]:
        p = F.interpolate(p, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return p


@torch.no_grad()
def teacher_probs(teacher, teach, patch, stride, chunk=8):
    """teach: N,1,Z,T,T raw intensities (on the device) -> N,T,T probabilities (numpy), computed like
    `infer`: patch x patch tiles, each normalised on its own, Hann-blended."""
    N, _, Z, T, _ = teach.shape
    pos = tile_positions(T, patch, stride)
    boxes = [(y, x) for y in pos for x in pos]
    tiles = torch.stack([teach[:, :, :, y:y + patch, x:x + patch] for y, x in boxes], 1)   # N,nT,1,Z,P,P
    tiles = tiles.flatten(0, 1)
    ps = []
    for i in range(0, tiles.shape[0], chunk):
        t = normalize_robust_t(tiles[i:i + chunk])
        with torch.autocast("cuda", dtype=torch.float16, enabled=t.is_cuda):
            ps.append(probs_hw(teacher, t)[:, 0])
    ps = torch.cat(ps).reshape(N, len(boxes), patch, patch)
    w = torch.from_numpy(hann2d(patch)).to(ps.device)
    acc = torch.zeros((N, T, T), device=ps.device); wsum = torch.zeros((T, T), device=ps.device)
    for j, (y, x) in enumerate(boxes):
        acc[:, y:y + patch, x:x + patch] += ps[:, j] * w
        wsum[y:y + patch, x:x + patch] += w
    return (acc / wsum).cpu().numpy()


def targets_from_probs(p, B, K, deltas, S, T_border):
    """p: B*K,T,T teacher probabilities -> soft target B,1,S,S and coverage mask B,S,S (CPU numpy rotation,
    same convention as the inputs)."""
    T = p.shape[-1]
    bm = border_mask(T, T_border)
    tg = np.zeros((B, S, S), np.float32); cov = np.zeros((B, S, S), np.float32)
    for b in range(B):
        acc = np.zeros((S, S), np.float32); wsum = np.zeros((S, S), np.float32)
        for k in range(K):
            d = float(deltas[b, k])
            w = rot_crop(bm, d, S)
            acc += rot_crop(p[b * K + k], d, S) * w; wsum += w
        tg[b] = acc / np.maximum(wsum, 1e-6)
        cov[b] = (wsum >= K * 0.99).astype(np.float32)
    return torch.from_numpy(tg).unsqueeze(1), torch.from_numpy(cov)


def teacher_targets(teacher, teach, deltas, S, T_border, patch, stride, chunk=8):
    """teach: B,K,1,Z,T,T raw -> soft target B,1,S,S and coverage mask B,S,S."""
    B, K = teach.shape[:2]
    p = teacher_probs(teacher, teach.flatten(0, 1), patch, stride, chunk)
    return targets_from_probs(p, B, K, deltas, S, T_border)


def masked_loss(prob, target, mask, dice_weight):
    """Weighted BCE on probabilities (float32; the student output is upsampled as probabilities, like
    `infer`, so the loss is computed on what `infer` will write)."""
    p = prob.float().clamp(1e-6, 1 - 1e-6)[:, 0]; t = target.float()[:, 0]
    bce = -(t * torch.log(p) + (1 - t) * torch.log1p(-p))
    loss = (bce * mask).sum() / mask.sum().clamp_min(1.0)
    if dice_weight > 0:
        p = p * mask; t = t * mask
        dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
        loss = loss + dice_weight * dice
    return loss


# ----------------------------------------------------------------------------- validation
_VAL_CACHE = {}   # per validation set: the fixed dataset and the teacher probabilities (the teacher is frozen)


@torch.no_grad()
def validate(student, teacher, specs, a, device, key="val", angles=(0.0, 15.0, 30.0, 45.0, 60.0, 75.0)):
    """Mean |student - fibre-aligned teacher| and mean probabilities for fixed crops at fixed angles, plus
    "aligned": the student sees exactly the teacher's orientation (theta = alpha), so its error there is the
    floor that tiling and the alpha + 90 view leave. At step 0 the student is the original model: baseline."""
    student.eval()
    if key not in _VAL_CACHE:
        ds = RotationPairs(specs, a.val_items, a.raw_size, a.teacher_size, a.student_size, a.depth, 0,
                           0.0, a.teacher_tta, a.min_local_strength, seed=1234, fixed=True)
        probs = [teacher_probs(teacher, ds[i][0].to(device), a.student_size, a.teacher_stride, a.teacher_chunk)
                 for i in range(len(ds))]
        _VAL_CACHE[key] = (ds, probs)
    ds, probs = _VAL_CACHE[key]
    K = probs[0].shape[0]
    w = torch.from_numpy(hann2d(a.student_size) if a.student_weight == "hann"
                         else np.ones((a.student_size,) * 2, np.float32)).to(device)
    out = {}
    for th in (*angles, None):
        mae, bce, ms, mt, n = 0.0, 0.0, 0.0, 0.0, 0
        for i in range(len(ds)):
            stud_t, valid_t, deltas_t = _student_at(ds, i, th)          # same crop, forced angle
            tg, cov = targets_from_probs(probs[i], 1, K, deltas_t.unsqueeze(0), a.student_size, a.teacher_border)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                pr = probs_hw(student, stud_t.unsqueeze(0).to(device))
            m = (cov * valid_t.unsqueeze(0)).to(device) * w
            tgd = tg.to(device)
            ps = pr[:, 0]; den = m.sum().clamp_min(1)
            mae += float(((ps - tgd[:, 0]).abs() * m).sum() / den)
            ms += float((ps * m).sum() / den); mt += float((tgd[:, 0] * m).sum() / den)
            bce += float(masked_loss(pr, tgd, m, 0.0))
            n += 1
        out["aligned" if th is None else f"{th:g}"] = {
            "mae": round(mae / n, 4), "bce": round(bce / n, 4),
            "mean_student": round(ms / n, 4), "mean_teacher": round(mt / n, 4)}
    student.train()
    return out


def _student_at(ds, i, theta):
    """Student input of item i of a fixed dataset, at a forced angle (None: theta = alpha, the teacher's
    orientation)."""
    ds._lazy()
    rng = np.random.default_rng((ds.seed, i))
    si = rng.choice(len(ds.sources), p=ds.p_source)
    src, arr = ds.sources[si], ds.arrays[si]
    cy, cx = src.centres[rng.integers(len(src.centres))]
    h = ds.raw // 2
    raw = np.asarray(arr[src.z0:src.z0 + ds.depth, int(cy) - h:int(cy) - h + ds.raw,
                         int(cx) - h:int(cx) - h + ds.raw])
    if src.direction == "reverse":
        raw = raw[::-1]
    raw = raw.astype(np.float32)
    mid = raw[ds.depth // 2]
    a_loc, s_loc, _ = measure_alignment(mid, mid > 0, tile=ds.raw)
    alpha = a_loc if s_loc >= ds.min_local_strength else src.alpha
    if theta is None:
        theta = alpha
    stud = normalize_robust(rot_stack(raw, theta, ds.S))
    valid = rot_crop((raw != 0).all(axis=0).astype(np.float32), theta, ds.S, order=0) > 0.5
    t_angles = [alpha, alpha + 90.0] if ds.teacher_tta else [alpha]
    return (torch.from_numpy(np.ascontiguousarray(stud, np.float32)).unsqueeze(0),
            torch.from_numpy(valid.astype(np.float32)),
            torch.tensor([theta - x for x in t_angles], dtype=torch.float32))


# ----------------------------------------------------------------------------- main
def save(path, payload, base, step, a, history):
    cfg = copy.deepcopy(payload["config"])
    cfg["description"] = (str(cfg.get("description", "")) + " | Rotation-consistency fine-tune "
                          "(self-distillation from the fibre-aligned original model, random in-plane "
                          "angles), ink-rotation-study/scripts/train/finetune_rotation.py").strip(" |")
    cfg["rotation_finetune"] = {k: (v if isinstance(v, (int, float, str, bool, type(None), list)) else str(v))
                                for k, v in vars(a).items()}
    torch.save({"model": base.state_dict(), "config": cfg, "step": int(step),
                "rotation_finetune_history": history}, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="original checkpoint (teacher and student start)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--source", action="append", required=True, help="PATH[,forward|reverse[,Z0]]")
    ap.add_argument("--val-source", action="append", default=None,
                    help="held-out render(s) for validation (default: the training sources)")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd",
                    help="sgd (default) = as the original Argus-v3 training (Nesterov, momentum 0.99); "
                         "AdamW moves every weight by about lr per step and made a first run drift")
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-4 for sgd, 1e-5 for adamw")
    ap.add_argument("--momentum", type=float, default=0.99)
    ap.add_argument("--weight-decay", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--student-size", type=int, default=None,
                    help="student patch (px); default: the patch `infer` uses, crop_size of the checkpoint "
                         "(384 for Argus-v3)")
    ap.add_argument("--teacher-size", type=int, default=None,
                    help="teacher area (px), tiled with student-size patches like `infer`; default: the "
                         "smallest multiple of the stride covering the student at 45 deg")
    ap.add_argument("--teacher-stride", type=int, default=None,
                    help="teacher tile stride (px); default student-size / 2 = `infer` default overlap 0.5")
    ap.add_argument("--student-weight", choices=["hann", "flat"], default="hann",
                    help="loss weight over the student patch: hann = the `infer` blend weight (default)")
    ap.add_argument("--no-val-train", dest="val_train", action="store_false",
                    help="skip the extra validation on fixed crops of the training renders")
    ap.add_argument("--teacher-border", type=int, default=16, help="teacher border ignored (px)")
    ap.add_argument("--raw-size", type=int, default=None, help="raw crop (default: teacher * sqrt 2)")
    ap.add_argument("--z-jitter", type=int, default=2, help="random shift of the layer window")
    ap.add_argument("--p-exact90", type=float, default=0.25)
    ap.add_argument("--no-teacher-tta", dest="teacher_tta", action="store_false",
                    help="teacher at alpha only (default: mean of alpha and alpha + 90)")
    ap.add_argument("--min-local-strength", type=float, default=0.15)
    ap.add_argument("--dice", type=float, default=0.0, help="weight of an extra soft Dice term")
    ap.add_argument("--anchor", type=float, default=0.0,
                    help="L2-SP weight: adds anchor * sum((w - w_original)^2) to the loss, so the weights stay "
                         "close to the original checkpoint and it does not forget the scrolls it does not see "
                         "here (0 = off; try 0.1, range 0.01-1; the log prints the drift |w - w_original|)")
    ap.add_argument("--teacher-chunk", type=int, default=8,
                    help="teacher tiles per forward pass (lower it if the GPU runs out of memory)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-items", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None,
                    help="resume.pt written by a previous run (weights, optimiser, scheduler, step)")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="save and stop cleanly after this many hours (e.g. 11.3 on Kaggle, 12 h sessions)")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("[warn] no CUDA GPU: this will be very slow", flush=True)

    payload, base, student, depth = build(a.init)
    _, _, teacher, _ = build(a.init)
    a.depth = depth
    if a.student_size is None:
        a.student_size = student.infer_patch
    elif a.student_size != student.infer_patch:
        print(f"[warn] student {a.student_size} px but `infer` uses {student.infer_patch} px patches with this "
              f"checkpoint: the training does not match inference", flush=True)
    if a.teacher_stride is None:
        a.teacher_stride = a.student_size // 2
    if a.teacher_size is None:
        st = a.teacher_stride
        a.teacher_size = int(math.ceil((a.student_size * math.sqrt(2) + 2 * a.teacher_border) / st) * st)
    if a.raw_size is None:
        a.raw_size = int(math.ceil(a.teacher_size * math.sqrt(2) / 32) * 32)
    need = a.student_size * math.sqrt(2) / 2
    if need > a.teacher_size / 2 - a.teacher_border + 1:
        print(f"[warn] the student corners at 45 deg ({need:.0f} px from the centre) fall in the teacher "
              f"border; increase --teacher-size", flush=True)
    student.to(device).train()
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    if a.lr is None:
        a.lr = 1e-4 if a.optimizer == "sgd" else 1e-5     # sgd 1e-3 drifted on Kaggle (momentum 0.99)
    params = [p for p in student.parameters() if p.requires_grad]
    if a.optimizer == "sgd":
        opt = torch.optim.SGD(params, lr=a.lr, momentum=a.momentum, nesterov=True, weight_decay=a.weight_decay)
    else:
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, a.warmup)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = {"args": {k: str(v) for k, v in vars(a).items()}, "val": {}, "train": []}
    step0 = 0
    if a.resume:
        st = torch.load(a.resume, map_location="cpu", weights_only=False)
        student.model.load_state_dict(st["student"])
        prev_opt = st.get("optimizer_name", "adamw")
        if prev_opt != a.optimizer:
            raise SystemExit(f"--resume: the run used {prev_opt}, not {a.optimizer}; start a new run instead")
        opt.load_state_dict(st["optimizer"]); sched.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        step0, history = int(st["step"]), st["history"]
        print(f"[resume] {a.resume}: step {step0}/{a.steps}", flush=True)
        if step0 >= a.steps:
            print("[resume] already finished", flush=True)
            return

    specs = [parse_source(s) for s in a.source]
    val_specs = [parse_source(s) for s in (a.val_source or a.source)]
    ds = RotationPairs(specs, (a.steps - step0) * a.batch * a.accum, a.raw_size, a.teacher_size, a.student_size,
                       depth, a.z_jitter, a.p_exact90, a.teacher_tta, a.min_local_strength, a.seed)
    dl = DataLoader(ds, batch_size=a.batch, num_workers=a.workers, shuffle=False, drop_last=True,
                    persistent_workers=a.workers > 0, pin_memory=device.type == "cuda")

    print(f"[run] {a.optimizer} lr {a.lr:g}, {a.steps} steps x batch {a.batch} x accum {a.accum}, student {a.student_size}, teacher "
          f"{a.teacher_size} (tiles {a.student_size}, stride {a.teacher_stride}), raw {a.raw_size}, depth {depth}, "
          f"anchor {a.anchor:g}, p-exact90 {a.p_exact90:g}, device {device}", flush=True)
    history.setdefault("val_train", {})

    def run_validation(step):
        tag = f"step {step}" + (" (original model)" if step == 0 else "")
        v = validate(student, teacher, val_specs, a, device, key="val")
        history["val"][str(step)] = v
        print(f"[val] {tag} " + json.dumps(v), flush=True)
        if a.val_train and a.val_source:
            v = validate(student, teacher, specs, a, device, key="val_train")
            history["val_train"][str(step)] = v
            print(f"[val-train] {tag} " + json.dumps(v), flush=True)

    if step0 == 0:
        run_validation(0)

    def checkpoint(step, numbered):
        if numbered:
            save(out / f"ckpt_{step:06d}.pth", payload, student.model, step, a, history)
        save(out / "last.pth", payload, student.model, step, a, history)
        torch.save({"student": student.model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "optimizer_name": a.optimizer,
                    "history": history}, out / "resume.pt.tmp")
        os.replace(out / "resume.pt.tmp", out / "resume.pt")
        json.dump(history, open(out / "history.json", "w"), indent=1)

    wmap = torch.from_numpy(hann2d(a.student_size) if a.student_weight == "hann"
                            else np.ones((a.student_size,) * 2, np.float32)).to(device)
    # L2-SP anchor: the teacher holds the original weights, frozen; pair the parameters by name
    tparams = dict(teacher.model.named_parameters())
    anchor_pairs = [(p, tparams[n]) for n, p in student.model.named_parameters() if p.requires_grad and n in tparams]

    def drift():
        with torch.no_grad():
            return math.sqrt(sum(float(((p.float() - q.float()) ** 2).sum()) for p, q in anchor_pairs))

    t0 = time.time(); step = step0; run_loss = 0.0; micro = 0
    opt.zero_grad(set_to_none=True)
    for teach, stud, deltas, valid in dl:
        tg, cov = teacher_targets(teacher, teach.to(device, non_blocking=True), deltas, a.student_size,
                                  a.teacher_border, a.student_size, a.teacher_stride, a.teacher_chunk)
        mask = (cov * valid).to(device) * wmap
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            pr = probs_hw(student, stud.to(device, non_blocking=True))
        loss = masked_loss(pr, tg.to(device), mask, a.dice) / a.accum
        run_loss += float(loss.detach()) * a.accum; micro += 1     # logged: distillation loss only
        if a.anchor > 0:
            loss = loss + a.anchor * sum(((p.float() - q.float()) ** 2).sum() for p, q in anchor_pairs) / a.accum
        scaler.scale(loss).backward()
        if micro % a.accum:
            continue
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        step += 1
        if step % a.log_every == 0:
            el = time.time() - t0; done = step - step0
            print(f"[train] step {step}/{a.steps} loss {run_loss / (a.log_every * a.accum):.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} drift {drift():.3f} {el / done:.2f} s/step, "
                  f"eta {(a.steps - step) * el / done / 3600:.1f} h", flush=True)
            history["train"].append([step, run_loss / (a.log_every * a.accum)])
            run_loss = 0.0
        if step % a.val_every == 0 or step == a.steps:
            run_validation(step)
        if step % a.save_every == 0 or step == a.steps:
            checkpoint(step, True)
        if step >= a.steps:
            break
        if a.max_hours is not None and time.time() - t0 > a.max_hours * 3600:
            checkpoint(step, False)
            print(f"[stop] time limit reached at step {step}; continue with --resume {out / 'resume.pt'}",
                  flush=True)
            return
    print(f"[done] {out / 'last.pth'}", flush=True)


if __name__ == "__main__":
    main()
