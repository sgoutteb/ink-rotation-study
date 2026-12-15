# Ink detection is not rotation invariant – align the papyrus fibres before inference

A small study of how two Vesuvius Challenge ink-detection models, **Argus‑v3** and **Reader‑v3**, react when
the surface is rotated in its own plane. It started from a simple doubt: does the model handle papyrus
fibres that are not horizontal or vertical in the rendered image?

**Short answer: no, not fully.** Both models read best when the fibres lie on the pixel axes and worst when
the fibres are at 45° to them. On the tested segment, whose fibres are naturally tilted by 21°, **rotating
the surface by −22° before inference (and rotating the prediction back) gives visibly sharper letters with
both models**: +9 % text contrast with Argus‑v3, +20 % with Reader‑v3. This costs nothing but one rotation,
and the inference pipeline itself does not change.

**Checked against the public ink labels** (PHerc0841, 3 segments, 7 regions, 14.7 M labelled pixels, not
in the training data of either model): fibre alignment **never hurts** (pooled AUC 0.779 → 0.779 for
Argus‑v3, 0.762 → 0.764 for Reader‑v3) and **lowers the background haze in all 14 region × model cases**,
while fibres at 45° raise it in all 14. The AUC/AP/F1 gain against the labels is small, so the benefit is
mainly a cleaner, more readable ink map. A drop-in tool, [`fibre_aligned_infer.py`](#practical-use-fibre_aligned_inferpy),
does the whole thing in one command.

**A fine-tuned checkpoint, Argus‑v3‑rot, is a no-rotation alternative** ([section 5](#5-a-rotation-consistent-checkpoint-argusv3rot)).
It was trained without labels by self-distillation from the fibre-aligned Argus‑v3. On the same PHerc0841
labels, used plainly in `infer`, it matches Argus‑v3 (pooled AUC 0.776 vs 0.779) with a slightly higher AP
(0.602 vs 0.594) and a much cleaner background (mean p 0.275 vs 0.329). Its AP barely depends on the
orientation of the fibres (0.597–0.602, against 0.586–0.594 for Argus‑v3).
Weights: [huggingface.co/sgoutteb/argus-v3-rot](https://huggingface.co/sgoutteb/argus-v3-rot) (MIT).

![before / after, zoom](docs/before_after_zoom.png)
*PHerc0846B, segment `seed_3170_3561_6594/auto_grown_20261118035738486`, forward. Left: inference in the
original orientation. Middle: the same surface rotated by −22° (fibres on the pixel axes), then the
prediction rotated back so it is pixel-aligned with the left image. Right: difference (red = more ink).
Top row: middle CT layer of the same area.*

> [!TIP]
> ### 👉 Interactive before/after sliders: **[sgoutteb.github.io/ink-rotation-study](https://sgoutteb.github.io/ink-rotation-study/)** 👈
> [Argus‑v3 text](https://sgoutteb.github.io/ink-rotation-study/slider_argus_v3_text/) ·
> [Argus‑v3 whole surface](https://sgoutteb.github.io/ink-rotation-study/slider_argus_v3_whole/) ·
> [Reader‑v3 text](https://sgoutteb.github.io/ink-rotation-study/slider_reader_v3_text/) ·
> [Reader‑v3 whole surface](https://sgoutteb.github.io/ink-rotation-study/slider_reader_v3_whole/)
>
> Drag the yellow bar to compare the original orientation with the fibre-aligned one.

![before / after, text area](docs/before_after_text.png)

---

## Setup

| | |
|---|---|
| Segment | PHerc0846B `seed_3170_3561_6594/auto_grown_20261118035738486` (tifxyz, 182 × 182 vertices) |
| Volume | `s3://vesuvius-challenge-open-data/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/` |
| Render | `vc_render_tifxyz` (VC3D), 28 layers, scale 1 → 3640 × 3640 px |
| Models | Argus‑v3 (`argus-v3.pth`), Reader‑v3 (`reader-v3.pth`) |
| Inference | `vesuvius.ink_detection.inference.infer` (villa), **forward**, central 17‑layer window (layers 5–21), overlap 0.5, Hann blending, no TTA |
| Angles | −22, 0, 5, 10, 15, 20, 25, 30, 35, 40° (clockwise on screen), plus 90° and 180° |

## Method

The segment is rendered **once**. Each render layer is a 2D image in the surface (u, v) coordinates, at a
given depth along the normal. Rotating the surface around its normal is the same as rotating (u, v), with
depth unchanged. So, for each angle θ:

1. **Rotate the render.** Every layer of the render is rotated by θ around the image centre, onto a larger
   canvas so nothing is cropped (3640 px at 0°, up to 5129 px at 40°).
   - The rotation is an affine resampling with bilinear interpolation (`scipy.ndimage.affine_transform`).
     For each canvas pixel q, the source is p = M(−θ)·(q − c₁) + c₀.
   - 90° and 180° use `np.rot90`, so they involve no interpolation at all.
   - The depth axis and the 17‑layer window are untouched.
2. **Write it in the same format.** The rotated render is written as an OME‑zarr with the same layout as
   the `vc_render_tifxyz` output (levels 0–5; the low-resolution levels are max-pooled and are only used by
   the inference to skip empty tiles).
3. **Infer.** The model runs normally on it, loaded once for all angles.
4. **Rotate the prediction back.** The prediction is resampled onto the original pixel grid by the inverse
   transform (p → q = M(θ)·(p − c₀) + c₁), so all angles are pixel-aligned with the 0° prediction.
5. **Compare.** Each prediction is compared with the 0° prediction over the valid surface, at least 64 px
   from the edges. Measures: Pearson r, MAE, Dice of ink pixels (p ≥ 0.5), mean ink probability and
   fraction of ink pixels.

**Controls**

- **Exact rotations (90°, 180°).** No interpolation, so they give the baseline variability of the model
  itself, mostly because the 384 px inference tiles fall on different content.
- **Interpolation floor.** The 0° prediction rotated by θ and back by −θ, without the model, keeps
  Pearson = 0.9999 and MAE = 0.001. The resampling of the prediction does not create the differences
  measured below.
- **Geometry check.** The rotate/rotate-back round trip was checked on a synthetic image (max error 0.004
  on a 0–1 scale, no shift), and the direction of rotation was checked with a single bright point.

**Fibre orientation.** The structure tensor of the middle CT layer (gradient σ = 1.5 px, integration
σ = 6 px, coherence-weighted histogram) gives the two fibre families of the papyrus.

## Results

### 1. The fibres of this segment are tilted

![fibres](docs/fig_fibres.png)

The two fibre families are at **21°** and **−67°** in the render (0 = horizontal, positive = clockwise),
88° apart. Rotating the surface by θ moves them to 21° + θ and −67° + θ:

- at **θ ≈ +24°** they are exactly at 45° to the pixel axes (worst case);
- at **θ = −22°** they are at −1° and −89°, almost exactly horizontal and vertical (best case).

### 2. Both models degrade when the fibres become diagonal

![model comparison](docs/fig_model_comparison.png)
*Dotted lines: exact 90° rotation (baseline variability). Green: fibres on the pixel axes. Red: fibres at 45°.*

**Argus‑v3**

| angle | Pearson | Dice p≥0.5 | mean prob. | ink pixels |
|---:|---:|---:|---:|---:|
| −22° *(fibres on axes)* | 0.916 | 0.826 | 0.353 | 24.2 % |
| 0° | 1 | 1 | 0.362 | 24.2 % |
| 5° | 0.969 | 0.889 | 0.383 | 26.6 % |
| 10° | 0.943 | 0.849 | 0.402 | 28.8 % |
| 15° | 0.914 | 0.807 | 0.427 | 32.4 % |
| 20° | 0.891 | 0.773 | 0.442 | 35.0 % |
| **25°** | **0.871** | **0.754** | **0.447** | **35.6 %** |
| 30° | 0.877 | 0.769 | 0.433 | 33.1 % |
| 35° | 0.899 | 0.805 | 0.406 | 28.6 % |
| 40° | 0.904 | 0.804 | 0.382 | 25.7 % |
| 90° *(exact)* | 0.939 | 0.846 | 0.358 | 23.8 % |
| 180° *(exact)* | 0.943 | 0.855 | 0.369 | 25.4 % |

**Reader‑v3**

| angle | Pearson | Dice p≥0.5 | mean prob. | ink pixels |
|---:|---:|---:|---:|---:|
| −22° *(fibres on axes)* | 0.903 | 0.774 | 0.334 | 11.5 % |
| 0° | 1 | 1 | 0.339 | 10.5 % |
| 5° | 0.955 | 0.847 | 0.349 | 10.7 % |
| 10° | 0.934 | 0.801 | 0.360 | 11.5 % |
| 15° | 0.906 | 0.763 | 0.375 | 13.0 % |
| 20° | 0.874 | 0.716 | 0.384 | 14.0 % |
| 25° | 0.852 | 0.707 | **0.387** | 14.2 % |
| **30°** | **0.848** | 0.722 | 0.378 | 12.0 % |
| 35° | 0.858 | 0.715 | 0.360 | 9.8 % |
| 40° | 0.869 | 0.731 | 0.347 | 9.3 % |
| 90° *(exact)* | 0.908 | 0.765 | 0.335 | 9.5 % |
| 180° *(exact)* | 0.910 | 0.763 | 0.341 | 11.0 % |

**What the tables show**

- **Not rotation invariant.** For oblique angles the change is much larger than the exact-rotation
  baseline: Pearson drops to 0.87 for Argus‑v3 and 0.85 for Reader‑v3, against 0.94 / 0.91 at 90°.
  - The worst angle is where the fibres are at 45° to the pixel axes: 25° for Argus‑v3, 30° for Reader‑v3.
  - Agreement recovers as the fibres move back towards an axis.
  - The Pearson curve of Argus‑v3 follows the distance of the fibres to the diagonal almost point by point
    (right panel of the fibre figure).
- **A directed change, not noise.** The models add a diffuse ink haze and the strokes become blurred. The
  mean ink probability rises by +24 % (Argus‑v3) and +14 % (Reader‑v3), and the ink-pixel fraction rises
  too. At 90° and 180° the ink level and the letters stay the same.
- **Reader‑v3 is less stable overall.** Even an exact rotation changes its output more (0.91 vs 0.94).
  Its worst angle is a little later (30°), so it may also be sensitive to the orientation of the letters
  themselves.

Per-model figures: [Argus‑v3 metrics](docs/argus_v3/fig_metrics.png) ·
[Argus‑v3 text crops, all angles](docs/argus_v3/fig_crops_text.png) ·
[Reader‑v3 metrics](docs/reader_v3/fig_metrics.png) ·
[Reader‑v3 text crops, all angles](docs/reader_v3/fig_crops_text.png)

### 3. Aligning the fibres improves the reading

The most useful result is not the drop at 45°: it is that the **original** orientation (fibres at 21°) is
not the best one. Rotating the surface by −22° puts the fibres on the pixel axes.

| | Argus‑v3 0° | Argus‑v3 −22° | Reader‑v3 0° | Reader‑v3 −22° |
|---|---:|---:|---:|---:|
| text area: background (median) | 0.247 | **0.220** | 0.286 | **0.271** |
| text area: strokes (95th percentile) | 0.894 | **0.922** | 0.663 | **0.722** |
| text area: contrast p95 − p50 | 0.647 | **0.702 (+9 %)** | 0.376 | **0.451 (+20 %)** |
| whole surface: contrast p95 − p50 | 0.620 | **0.667 (+8 %)** | 0.333 | **0.373 (+12 %)** |
| whole surface: ink pixels | 24.2 % | 24.2 % | 10.5 % | 11.5 % |
| Pearson vs 0° | 1 | 0.916 | 1 | 0.903 |

- **Cleaner contrast.** The background is darker and the strokes are brighter, with about the same amount
  of ink. This is the opposite of the haze seen at 45°.
- **Visible on the letters.** The central Ϲ and Ο become closed and continuous, where they are fragmented
  in the original orientation, and the upper line stands out better from the background.
- **Biggest gain with Reader‑v3.** For Reader‑v3 the −22° prediction is the best-looking of all 12 angles.

![Argus-v3 optimum](docs/argus_v3/fig_optimum.png)
![Reader-v3 optimum](docs/reader_v3/fig_optimum.png)

### 4. Evaluation against the public ink labels

PHerc0846B has no ink labels, so the gain above is measured with contrast and by eye. To check it against
ground truth, the same comparison was run on the public ink-label dataset
([`scrollprize/datasets`, `ink/`](https://huggingface.co/buckets/scrollprize/datasets/tree/main/ink)).

**Data.**
- **Segments.** The three PHerc0841 segments (`w00`, `auto_grown_20260220144552896`,
  `auto_grown_20260220174252405`). They are at 4.681 µm, so a 2×2×2 binning gives exactly the 9.36 µm of
  the models.
- **Not seen in training.** The training configuration stored in both checkpoints lists its datasets
  (PHerc0139, 1667, 0814, 0172, 0343P, 0500P2, Paris4, 0009b …); PHerc0841 is not among them.
- **Evaluated pixels.** Labelled area = `supervision_mask_v2` AND `validation_mask_v2`, split into 7
  regions, 14.7 M evaluated pixels at 9.36 µm (25 % ink).

**Protocol.**
- **Inference.** Same settings as above (central 17 layers, overlap 0.5, Hann). The layer direction is
  chosen per segment from Argus‑v3 at 0°: reverse for all three.
- **Fibre orientation.** Measured per region; the fibres are at 14–19°.
- **Three orientations per region and model, all through `fibre_aligned_infer.py`:**
  - *original*: plain inference;
  - *aligned*: fibres on the pixel axes;
  - *diagonal*: aligned + 45°, i.e. fibres at 45° (worst-case control).
- **Metrics.** AUC, average precision (AP), best F1 and F1 at p ≥ 0.5, plus the mean probability on ink and
  background pixels.

**Pooled results (7 regions)**

| model | orientation | AUC | AP | best F1 | mean p ink | mean p background |
|---|---|---:|---:|---:|---:|---:|
| Argus‑v3 | original | 0.779 | 0.594 | 0.563 | 0.619 | 0.329 |
| Argus‑v3 | **aligned** | 0.779 | 0.589 | 0.561 | 0.598 | **0.308** |
| Argus‑v3 | diagonal | 0.770 | 0.586 | 0.556 | 0.654 | 0.395 |
| Reader‑v3 | original | 0.762 | 0.589 | 0.560 | 0.498 | 0.323 |
| Reader‑v3 | **aligned** | **0.764** | **0.591** | **0.567** | 0.490 | **0.312** |
| Reader‑v3 | diagonal | 0.767 | 0.593 | 0.558 | 0.520 | 0.360 |

![label evaluation](docs/label_eval/fig_label_eval.png)
*Change against the original orientation, per region and pooled. Green: fibres aligned. Red: fibres at 45°.*

![label example](docs/label_eval/fig_label_example.png)
*One region (`auto_grown_20260220174252405_r1`): CT, label and the three orientations for both models.*

**What it shows**

- **Alignment never hurts.** Pooled AUC is unchanged for Argus‑v3 (0.7789 vs 0.7788) and slightly higher
  for Reader‑v3 (+0.003 AUC, +0.006 best F1). AUC improves in 5 of 7 regions for each model, up to +0.08
  (Reader‑v3, `…144552896_r2`).
- **The haze effect is systematic.**
  - Aligning the fibres lowers the mean background probability in **all 14** region × model cases
    (−0.01 to −0.03).
  - Fibres at 45° raise it in **all 14** (+0.03 to +0.10).
  - This is the same behaviour as on PHerc0846B, on independent data.
- **The haze barely changes the ranking.**
  - The background rises fairly uniformly, so separating ink from papyrus is almost unaffected: AUC/AP vary
    by about ±0.01 pooled.
  - The gain is therefore mainly a cleaner, more readable probability map (darker background, same
    strokes), not a new ability to find ink.
  - Reader‑v3 even scores slightly better at 45° on `w00` (+0.02 AUC), which suggests that orientation is
    not the only factor.
- **Label precision limits the scores.** The labels are wide hand-drawn strokes, and on some regions they
  are shifted by 20–40 px relative to the predicted ink (cross-correlation check). This caps the absolute
  scores, but it affects the three orientations equally.

Full tables: [`results/label_eval/results.md`](results/label_eval/results.md).

### Interpretation

The models look sensitive to the orientation of the papyrus fibres relative to the pixel grid.

- **Training augmentations.** This would fit models trained with 90° rotations and flips, which explains
  the stability at 90° and 180°, but without arbitrary-angle rotations. The Argus‑v3 checkpoint config
  contains `augmentation_preset: default` and `augmentation_rotation_axes: [0]`; I did not check which
  angles the default preset actually uses.
- **Training data.** Most training segments probably had fibres roughly aligned with the image axes.

### 5. A rotation-consistent checkpoint: Argus‑v3‑rot

Instead of rotating the input, the model itself can be taught to give its fibre-aligned output at any
angle. [`scripts/train/`](scripts/train/README.md) fine-tunes Argus‑v3 by **self-distillation, without
labels**:
- **teacher:** the original Argus‑v3, frozen, run exactly like `infer` on the area rotated so that the
  fibres lie on the pixel axes;
- **student:** a copy that sees one `infer` patch of the same area at a random angle, and learns to
  reproduce the teacher's map, rotated accordingly;
- **anchor (L2‑SP):** a penalty keeps the weights close to Argus‑v3, so that the student does not forget
  the scrolls absent from its few training renders. Without it, a first run lost quality on an unseen
  scroll.

**Training.** 5 unlabelled renders (PHerc0306B, 0175A, 0483B, 0846B and one more), PHerc0826 held out for
validation. Free Kaggle T4 GPU, 2000 steps of batch 4 (about 1.5 h). SGD, lr 10⁻⁴, anchor 0.1.

**On the held-out PHerc0826 render**, the error against the fibre-aligned teacher at the worst angle (60°,
fibres diagonal) falls from 0.319 to 0.101, while the error at the aligned angle stays at the floor
(0.012 → 0.019).

**Against the PHerc0841 labels** (same protocol as section 4; PHerc0841 was never used for training):

| model | orientation | AUC | AP | best F1 | mean p (background) |
|---|---|---:|---:|---:|---:|
| Argus‑v3 | original | **0.7789** | 0.5936 | 0.5627 | 0.329 |
| **Argus‑v3‑rot** | original | 0.7764 | **0.6017** | **0.5652** | **0.275** |
| Argus‑v3 | aligned | 0.7788 | 0.5892 | 0.5606 | 0.308 |
| **Argus‑v3‑rot** | aligned | 0.7772 | **0.5965** | 0.5606 | **0.269** |
| Argus‑v3 | diagonal | 0.7704 | 0.5861 | 0.5561 | 0.395 |
| **Argus‑v3‑rot** | diagonal | **0.7726** | **0.6017** | **0.5623** | **0.288** |

![fine-tuned checkpoint against the labels](docs/label_eval_rot/fig_rot_eval.png)

![fine-tuned checkpoint, example region](docs/label_eval_rot/fig_rot_example.png)
*Region `auto_grown_20260220144552896_r1`. Top: original orientation; bottom: fibres at about 45°. Right:
difference to Argus‑v3 (blue = lower probability): the haze between the letters goes away.*

**What it shows:**
- **As a drop-in replacement** (original orientation, plain `infer`), AP improves in 6 of 7 regions
  (+0.008 pooled), AUC is unchanged within noise (−0.0025 pooled, better in 3 of 7 regions), and the
  background is 16 % lower.
- **With the fibres diagonal**, AP improves in **7 of 7 regions** (+0.016 pooled, up to +0.052) and the
  haze of Argus‑v3 disappears (background 0.288 vs 0.395).
- **Rotating the input is no longer useful** with this checkpoint: the aligned orientation (AP 0.597) is not
  better than the original one (0.602).
- **The gain is small in absolute terms**, as for the fibre alignment in section 4: the coarse labels limit
  the scores. The main benefit is a cleaner map that no longer depends on the fibre orientation.
- The mean probability on ink is also lower (0.551 vs 0.619): the best F1 is the same, but its threshold
  moves down a little.
- **On PHerc0846B the fibre-aligned Argus‑v3 stays the most readable.** The fine-tuned checkpoint
  removes the haze (median p at 30°: 0.235 vs 0.373 for Argus‑v3), but its strokes are also fainter: the
  spread between ink and background (p90 − p50 of the whole surface) is 0.435 at 0°, against 0.522 for
  Argus‑v3 at 0° and 0.576 for Argus‑v3 with the fibres aligned. It is not fully angle-independent either
  (0.357 at 30°). So, for reading a segment whose fibres have one clear tilt, `fibre_aligned_infer.py`
  with Argus‑v3 is still the better choice; Argus‑v3‑rot is useful as a plain drop-in with a cleaner
  background, and where the fibre orientation varies within the segment.

  ![PHerc0846B, Argus-v3 vs Argus-v3-rot](docs/label_eval_rot/fig_846B_rot.png)
  *PHerc0846B (in the training set of Argus‑v3‑rot), predictions rotated back to the original frame.
  Top: Argus‑v3 at 0°, at +30° and fibre-aligned. Bottom: Argus‑v3‑rot at 0° and +30°.*
- **On two PHerc0175A patches with wavy fibres** (fibres globally horizontal/vertical; on c30740 the local deviation is
  11° median, 28° at the 90th percentile), the two maps are almost identical: same structures, a slightly
  lower background (mean p 0.224 vs 0.257 and 0.232 vs 0.258). These patches are limited by the surface
  oscillating in depth (about 7 voxels), which no in-plane model change can fix. PHerc0175A has a training
  render of Argus‑v3‑rot (another area of the scroll).

  ![PHerc0175A hx_l2610_c30740](docs/label_eval_rot/fig_175A_c30740_rot.png)
  ![PHerc0175A hx_l2610_c79170](docs/label_eval_rot/fig_175A_c79170_rot.png)
- **Checkpoint choice.** The step-4000 checkpoint of the same run only matches Argus‑v3 (AP 0.595);
  step 2000 is the one evaluated above. Full tables:
  [`results/label_eval_rot/results.md`](results/label_eval_rot/results.md).

**Weights:** `argus-v3-rot.pth`, same format as Argus‑v3, usable directly in
`python -m vesuvius.ink_detection.inference.infer`. Download: [huggingface.co/sgoutteb/argus-v3-rot](https://huggingface.co/sgoutteb/argus-v3-rot). MIT, derived from Argus‑v3
(ruiconte) and Reader‑v3 (Domenico Russo); keep their copyright notices.

## Practical use: `fibre_aligned_infer.py`

A drop-in replacement for villa's `infer`, with the same arguments and the same output:

```bash
# instead of:  python -m vesuvius.ink_detection.inference.infer RENDER.zarr CKPT out.tif [options]
python scripts/fibre_aligned_infer.py RENDER.zarr argus-v3.pth out.tif \
       --direction forward --overlap 0.5 --blend-mode hann
```

1. **Measure.** It measures the dominant fibre orientation of the render (structure tensor on tiles of the
   middle layer).
2. **Rotate.** It rotates every layer so the fibres lie on the pixel axes.
3. **Infer.** It runs the usual `infer` with all your options.
4. **Rotate back.** It rotates the prediction back and writes `out.tif`, with the same size and dtype as
   a plain inference.

A sidecar `out.tif.json` records the measured orientation and the rotation used.

Options:
- `--angle A` forces the rotation.
- `--measure-only` only prints the measurement.
- `--min-strength` and `--min-angle` fall back to plain inference when the fibres are not clear or
  already aligned.

On the PHerc0846B segment above it measures −23.1° (the hand-picked angle was −22°).

**Possible integration into villa.** The wrapper could become an `--align-fibres` option of
`vesuvius.ink_detection.inference.infer` itself, so any existing pipeline gets it with one flag and without
an extra script:

```bash
python -m vesuvius.ink_detection.inference.infer RENDER.zarr argus-v3.pth out.tif --align-fibres
```

The four steps above would run inside `infer`:
- measure the fibre orientation;
- rotate the layers as they are read;
- run the usual tiled inference;
- rotate the blended prediction back before writing.

This would also avoid writing the temporary rotated zarr. It is not implemented in villa yet;
`fibre_aligned_infer.py` is the reference implementation.

A model change is also possible: fine-tune the same architecture so that it gives the fibre-aligned
quality at any angle. The checkpoint would then be a drop-in replacement, with no rotation needed at
inference. An experimental script is provided in [`scripts/train/`](scripts/train/README.md):
- self-distillation from the fibre-aligned original model to a student that sees random angles;
- no labels needed;
- sized for a 12 GB GPU.

A first fine-tuned checkpoint, Argus‑v3‑rot, is described in
[section 5](#5-a-rotation-consistent-checkpoint-argusv3rot): with it, no rotation is needed. The training
history, including the failed first runs, is in [`scripts/train/README.md`](scripts/train/README.md#status).

## Limitations

- **Scope.**
  - The angle sweep covers one segment (PHerc0846B), two models and the forward direction only.
  - The label evaluation covers one scroll (PHerc0841, 7 regions), reverse direction.
  - Argus‑v3‑rot comes from one training run on 5 renders; PHerc0846B is in its training set, so it is not
    an independent test for that checkpoint.
- **Ground truth.**
  - On PHerc0846B every angle is compared with 0°, and "better" at −22° is judged from contrast and by eye.
  - Against the PHerc0841 labels, the gain is a systematically darker background, with only a small
    change in AUC/AP. The labels are coarse and partly shifted.
- **Global orientation.** The fibre orientation is a global estimate from the middle CT layer; it can vary
  locally.
- **Input interpolation.** The input CT is resampled bilinearly once for non-multiple-of-90° angles, which
  blurs it slightly (about half a pixel). It is unlikely to explain the results:
  - the blur is similar at 5° and 40°, while the degradation has a clear minimum where the fibres are
    diagonal;
  - at −22° the same blur is present and the reading improves.

  To remove this factor completely, re-render with `vc_render_tifxyz` from a rotated tifxyz.

## Reproduce

Requirements:

- the `vesuvius` package and its environment from [ScrollPrize/villa](https://github.com/ScrollPrize/villa);
- `vc_render_tifxyz` from VC3D (the Linux AppImage works under WSL2);
- the checkpoints, e.g. Argus‑v3 from <https://huggingface.co/ruiconte/argus-v3>.

A GPU is optional: on CPU, one inference of this 3640 × 3640 px segment takes about 8 min, so one model
over 12 angles takes about 1 h 40.

```bash
export VC_RENDER="./VC3D-xxxx-linux-x86_64.AppImage vc_render_tifxyz"
VOL=s3://vesuvius-challenge-open-data/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/
SEG=seed_3170_3561_6594/auto_grown_20261118035738486
bash scripts/run_study.sh $SEG $VOL argus-v3.pth  Argus-v3  work work/argus_v3
bash scripts/run_study.sh $SEG $VOL reader-v3.pth Reader-v3 work work/reader_v3   # reuses the render
bash scripts/rebuild_figures.sh work/render_28.zarr work/argus_v3 work/reader_v3  # README figures
```

`ANGLES`, `OPT` (fibre-aligned angle) and `TEXT_CROP` can be set as environment variables. For another
segment, run `fibre_orientation.py` first. The fibre-aligned angle is minus the orientation of the fibre
family closest to the horizontal.

**Label evaluation.** About 13 GB of surface-volume chunks are downloaded. On CPU, 2 models × 3
orientations × 7 regions take about 7 h.

```bash
B=https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/841
mkdir -p labels
for s in w00 auto_grown_20260220144552896 auto_grown_20260220174252405; do
  for f in inklabels_v2 supervision_mask_v2 validation_mask_v2; do
    curl -L -o labels/${s}_$f.tif $B/$s/${s}_$f.tif
  done
  python scripts/eval/prepare_labelled_regions.py 841/$s labels cache regions
done
python scripts/eval/run_label_eval.py regions eval_out \
       --model Argus-v3=argus-v3.pth --model Reader-v3=reader-v3.pth
python scripts/eval/plot_label_eval.py eval_out regions docs/label_eval \
       --example auto_grown_20260220174252405_r1
```

**Fine-tuned checkpoint.** Training: see [`scripts/train/README.md`](scripts/train/README.md) (Kaggle
notebook settings: `ANCHOR = 0.1`, `ROLES = {"PHerc0846B": "train", "amplitude_5": "val"}`, checkpoint of
step 2000). Evaluation against Argus‑v3 (the Argus‑v3 predictions of `eval_out` can be copied into the new
folder to skip them):

```bash
python scripts/eval/run_label_eval.py regions eval_rot \
       --model Argus-v3=argus-v3.pth --model Argus-rot-002000=argus-v3-rot.pth
cd scripts/eval && python plot_rot_eval.py ../../eval_rot ../../regions ../../docs/label_eval_rot
```

## Repository content

| file | role |
|---|---|
| `scripts/rotation_study.py` | rotates the render (all layers), writes the rotated OME‑zarr, runs the inference once per angle with the model loaded once (`infer`), rotates the predictions back and computes the metrics and figures (`analyse`) |
| `scripts/fibre_orientation.py` | dominant fibre orientation of the CT (structure tensor) and text-area crops of every angle |
| `scripts/optimum.py` | original vs fibre-aligned orientation (`fig_optimum.png`, `optimum.json`), PNG export of every prediction |
| `scripts/compare_models.py` | overlays the curves of several models |
| `scripts/make_before_after.py` | before/after figures and slider pages for several models |
| `scripts/make_compare.py` | slider page template (from [depth-offset-editor](https://github.com/sgoutteb/depth-offset-editor)) |
| `scripts/fibre_aligned_infer.py` | **drop-in fibre-aligned inference**: measure, rotate, `infer`, rotate back |
| `scripts/eval/prepare_labelled_regions.py` | downloads only the labelled parts of a public ink-label segment, bins to 9.36 µm, writes render-like crops with label and mask |
| `scripts/eval/run_label_eval.py` | original / aligned / 45° inference per region and model, AUC, AP, F1 against the labels |
| `scripts/eval/plot_label_eval.py` | label-evaluation figures |
| `scripts/eval/plot_rot_eval.py` | label-evaluation figures of the fine-tuned checkpoint against Argus‑v3 |
| `scripts/train/finetune_rotation.py` | rotation-consistency fine-tuning by self-distillation, with L2‑SP anchor (see `scripts/train/README.md`) |
| `scripts/train/pack_renders.py`, `scripts/train/kaggle_finetune.ipynb` | run the fine-tuning on a free Kaggle GPU |
| `scripts/run_study.sh` | render + all angles + analysis for one model |
| `scripts/rebuild_figures.sh` | rebuilds every README figure from existing outputs |
| `results/` | metrics per angle (`metrics.csv` / `.json`), fibre-aligned comparison (`optimum.json`), fibre orientations (`fibres.json`), label evaluation (`label_eval/`, and `label_eval_rot/` for Argus‑v3‑rot) |
| `docs/` | figures and before/after slider pages, served by GitHub Pages at <https://sgoutteb.github.io/ink-rotation-study/> (they also work offline: open `docs/index.html`) |

## Related

- [depth-offset-editor](https://github.com/sgoutteb/depth-offset-editor): per-cell depth correction of
  tifxyz surfaces guided by ink detection, on the same segment.

## Credits

- Ink detection network and inference code: Vesuvius Challenge team,
  [ScrollPrize/villa](https://github.com/ScrollPrize/villa).
- Reader‑v3: domenicor046. Argus‑v3: ruiconte ([ink-swarm](https://github.com/ruiconte/ink-swarm)).
- Surface tracing and rendering: VC3D (volume-cartographer).
- Scan data: Vesuvius Challenge open data.

## License

Code: MIT (see `LICENSE`). Images are derived from Vesuvius Challenge open data; check the data terms
before reusing them.
