# Rotation-consistency fine-tuning (experimental)

`finetune_rotation.py` fine-tunes a villa flat ink checkpoint, for example Argus‑v3, so that it gives
the fibre-aligned quality at any in-plane angle. The architecture, the checkpoint format and the
inference pipeline stay the same; only the weights change.

## Principle: self-distillation, no labels

- **Teacher.** The original checkpoint, frozen. It sees the area rotated so that the papyrus fibres
  lie on the pixel axes, its best case. By default it sees it at α and α + 90°, and the two
  predictions are averaged.
  - It is computed **exactly as `infer` does**: patches of the checkpoint's `crop_size` (384 px for
    Argus‑v3), each normalised on its own, stride half a patch (overlap 0.5), blended with a Hann
    window.
- **Student.** A trainable copy of the same checkpoint. It sees one `infer`-sized patch of the same
  area at a random angle θ ∈ [0, 360). 25 % of the time θ is an exact multiple of 90°, with no
  interpolation, as in `infer`.
- **Target.** The teacher probability map, rotated by θ − α onto the student patch. The teacher's
  border and the pixels outside the surface are ignored.
- **Loss.** BCE between the student probability and the soft target, weighted by the Hann window `infer`
  blends with (the patch centre counts most), with an optional soft Dice term.

So teacher and student differ only by the angle: same patch size, same normalisation, same
upsampling as `infer`.

The student learns to reproduce, at any angle, what the original model gives with the fibres aligned.
No ink labels are used, so any unlabelled surface render can serve as training data.

## Requirements

- the `vesuvius` package from [ScrollPrize/villa](https://github.com/ScrollPrize/villa), with PyTorch
  CUDA;
- a CUDA GPU (target: RTX 3060, 12 GB);
- this repository, since the script imports `../fibre_aligned_infer.py` and `../rotation_study.py`;
- surface renders (`vc_render_tifxyz` OME-zarr) of several segments, ideally from several scrolls.

**Keep the evaluation data out of training.** The PHerc0841 label regions of `scripts/eval` must stay
unseen. Also keep at least one render out for the angle sweep (`--val-source`).

**Licence of the starting checkpoint.** Argus‑v3 and Reader‑v3 are MIT. Keep their copyright notices in
any derived weights.

## Run

```bash
python scripts/train/finetune_rotation.py --init argus-v3.pth --out runs/argus_rot \
    --source "D:/renders/PHerc0306B_seg.zarr,forward" \
    --source "D:/renders/PHerc0172_seg.zarr,reverse" \
    --source "D:/renders/PHerc1667_seg.zarr,forward,6" \
    --val-source "D:/renders/PHerc0846B_seg.zarr,forward,5"
```

Each `--source` is `PATH[,forward|reverse[,Z0]]`:
- the direction is the one you would give to `infer --direction` for that segment;
- `Z0` is the first layer of the 17-layer window (default: centred).

**Defaults:**

| setting | default |
|---|---|
| steps | 8000 |
| batch | 4 |
| optimiser | SGD Nesterov, momentum 0.99, lr 10⁻⁴, cosine, 200 warm-up steps |
| patch size | student = `infer` patch (384 px for Argus‑v3); teacher area 576 px, tiled with 384 px patches, stride 192 (raw crop 832 px) |
| exact multiples of 90° | 25 % (`--p-exact90`; 0.5 in the Kaggle notebook) |
| anchor (L2-SP) | off (`--anchor 0`; 0.1 in the Kaggle notebook) |

**`--anchor W`** adds W · Σ(w − w_original)² to the loss. The weights then stay close to the original
checkpoint, which limits forgetting on scrolls absent from the training renders. Each `[train]` line
prints `drift`, the distance |w − w_original|: compare it between runs to tune W (0.01 to 1).
| depth jitter | ±2 layers |

A checkpoint is saved every 2000 steps (`ckpt_XXXXXX.pth`, plus `last.pth`), and `history.json` is
written alongside.

**Out of GPU memory?** Try, in this order:
1. `--batch 2 --accum 2`;
2. `--teacher-chunk 2` (teacher patches per forward pass, default 8);
3. `--batch 1 --accum 4`.

**Data loading too slow?** Raise `--workers`. On Windows, keep the renders on a local SSD.

**Interrupted runs.** Each save also writes `resume.pt` (weights, optimiser, scheduler, step, history).
- `--resume OUT/resume.pt` continues the run where it stopped.
- `--max-hours H` saves and stops cleanly after H hours.

## Run on Kaggle (free GPU)

Kaggle gives about 30 GPU hours per week, in sessions of 12 h at most. 8000 steps should fit in one or
two sessions.

1. **Pack the renders** on your computer. This writes one zip per render, keeping only the levels the
   training reads, plus a `sources.json`:
   ```bash
   python scripts/train/pack_renders.py kaggle_renders \
       "D:/renders/PHerc0306B_seg.zarr,forward,,train" \
       "D:/renders/PHerc0172_seg.zarr,reverse,,train" \
       "D:/renders/PHerc0846B_seg.zarr,forward,5,val"
   ```
   Each argument is `PATH,DIRECTION,Z0,ROLE`. The script refuses PHerc0841 renders, which are the
   evaluation set.
2. **Upload the folder** as a Kaggle dataset: *Datasets → New Dataset*, then drop the folder.
3. **Import the notebook** [`kaggle_finetune.ipynb`](kaggle_finetune.ipynb): *Code → New Notebook →
   File → Import Notebook*.
4. **Set it up:**
   - *Accelerator*: **GPU T4 x2** (one GPU is used);
   - *Internet*: **on**;
   - *Add Input*: your dataset.
5. **Run it:** *Save Version → Save & Run All*. The run continues after you close the tab.
   - The notebook fetches the tested villa commit and uses it from source. villa declares Python 3.14,
     but its ink modules run on Kaggle's Python.
   - It downloads Argus‑v3, trains with `--max-hours 11.3`, and plots the per-angle error curves.
   - To change the role of a render without re-uploading the dataset, set `ROLES` in the settings cell,
     for example `ROLES = {"PHerc0846B": "train", "amplitude_5": "val"}` (roles: `train`, `val`, `both`,
     `skip`). The notebook refuses any PHerc0841 render.
6. **If it stopped at the time limit:** create a new version with the previous version's **output** added
   as input. The notebook finds `resume.pt` and continues.
7. **Download** `argus_rot/last.pth` from the *Output* tab.

### What the log shows

```
[val] step 0 (original model) {"0": {"mae": ..., "mean_student": ..., "mean_teacher": ...}, "15": {...}, ..., "aligned": {...}}
[val-train] step 0 (original model) {...}
[train] step 50/8000 loss 0.51 lr ... 1.9 s/step, eta 4.1 h
[val] step 1000 {...}
```

- **`[val]`** gives, for fixed held-out crops at fixed angles, the mean |student − fibre-aligned teacher|
  (`mae`) and the mean probabilities of both.
- **`aligned`** is the student at the teacher's own orientation (θ = α): the error floor left by the
  tiling and the α + 90° view.
- **`[val-train]`** is the same on fixed crops of the training renders. If it improves while `[val]`
  does not, the model learns but does not transfer.
- **Step 0** is the original model. Its error has a peak at the angles where the fibres are diagonal.
- **Success** means the curve becomes flat and close to the `aligned` floor at all angles, while
  `mean_student` stays close to `mean_teacher`. A falling `mean_student` means the map is washing out.
- The train loss is a BCE against soft targets: it has a high floor and says little; read `[val]`.

## Evaluate the new checkpoint

The new `.pth` replaces the original in any command.

1. **Angle sweep** on a held-out segment, as in the main README:
   ```bash
   bash scripts/run_study.sh $SEG $VOL runs/argus_rot/last.pth Argus-v3-rot work work/argus_rot
   ```
   Expected: Pearson against 0° close to the exact-rotation baseline at every angle, and no rise of the
   mean probability at 45°.
2. **Public labels** (PHerc0841, unseen):
   ```bash
   python scripts/eval/run_label_eval.py regions eval_rot \
       --model Argus-v3=argus-v3.pth --model Argus-v3-rot=runs/argus_rot/last.pth
   ```
   Expected: AUC/AP at least equal to Argus‑v3, and the original, aligned and diagonal scores close to
   each other.

## Status

- **Checked on CPU first, on small patches.** The checks covered:
  - the geometry (the rotation composition is consistent and 90° matches `np.rot90`);
  - a 3-step training run, and a 1-step run at the default sizes (384 px student, 576 px tiled teacher);
  - the GPU normalisation of the teacher patches, identical to villa `normalize_robust` (max difference
    7·10⁻⁷);
  - the tiled teacher against villa `infer` on a 512 px crop: mean difference 0.002, max 0.004, which
    is the uint8 rounding of the `infer` output;
  - the written checkpoint, which has the same 508 keys as Argus‑v3 and is accepted by `infer`;
  - the Kaggle workflow, simulated with Python 3.12 and villa used from source: pack, extract, stop with
    `--max-hours`, `--resume`.
- **Licence.** Argus‑v3 (ruiconte) and Reader‑v3 (Domenico Russo) are MIT. Derived weights must keep both
  copyright notices.
- **First Kaggle runs (December 2026): not successful yet.** They used an earlier version of the
  script, where the teacher ran on one 448 px patch and the student on one 256 px patch.
  - Step 0 on PHerc0846B reproduces the haze profile of the study: the error against the aligned
    teacher peaks at 15–30° (0.115–0.126, against 0.056–0.070 at the other angles).
  - With AdamW (lr 10⁻⁵) and with SGD (lr 10⁻³ and 10⁻⁴), the student became nearly angle-independent
    but washed out: its mean probability fell from about 0.34 to 0.27–0.30 (teacher 0.355), and the
    mean error rose above the original model's.
  - Likely cause: teacher and student did not see the same context and normalisation (448 vs 256 px,
    while `infer` itself uses 384 px patches), so the student also had to learn that change. The current
    version computes the teacher exactly as `infer` and trains the student at the `infer` patch size.
- **Kaggle run with the current version (December 2026): the method works, but the result does not
  transfer yet.**
  - **Setup:** SGD with lr 10⁻⁴, 50 % exact multiples of 90°, batch 4, T4 GPU at 2.7 s/step. The 5
    training renders come from PHerc0306B, 0175A, 0826 and 0483B (two renders); PHerc0846B is held out.
  - **Step 0 is consistent:** at the teacher's own orientation (`aligned`), student and teacher give
    the same mean probability (0.391 vs 0.396 on 846B, 0.223 vs 0.223 on the training renders).
  - **Results** (mean |student − fibre-aligned teacher|, fixed crops):

    | | angle | step 0 | step 1000 | step 2000 |
    |---|---|---|---|---|
    | training renders | 0° | 0.027 | 0.022 | 0.022 |
    | | 30° | 0.061 | 0.033 | 0.032 |
    | | 45° (haze peak) | 0.125 | 0.037 | 0.035 |
    | | 60° | 0.104 | 0.037 | 0.035 |
    | | aligned (floor) | 0.024 | 0.021 | 0.021 |
    | PHerc0846B (held out) | 0° | 0.068 | 0.097 | 0.097 |
    | | 30° (haze peak) | 0.138 | 0.111 | 0.109 |
    | | 60° | 0.045 | 0.075 | 0.074 |
    | | aligned (floor) | 0.041 | 0.068 | 0.067 |

  - **On the training renders,** the haze is almost gone: the error at the peak is divided by 3.5, and
    the mean probability stays on the teacher's (0.219 vs 0.222 at 45°, against 0.336 at step 0).
  - **On PHerc0846B,** the haze peak shrinks, but everything else gets worse, the aligned floor included.
    The map washes out: mean probability 0.31–0.34 against 0.40 for the teacher. The numbers were stable
    between steps 1000 and 2000.
  - **Reading:** the student learns the rotation consistency, but with five renders it also adapts to
    their appearance and partly forgets how to handle another scroll.
  - **Next:**
    - add the target segment to the training set (self-distillation needs no labels, so this is
      unsupervised adaptation; the PHerc0841 evaluation set stays out);
    - add a penalty keeping the weights close to the original ones (L2-SP);
    - add more scrolls;
    - then test on the PHerc0841 labels.
- **Run with the L2-SP anchor (December 2026): it transfers.**
  - **Setup:** as above, plus `--anchor 0.1`. PHerc0846B is moved into the training set (unsupervised
    adaptation), and the PHerc0826 render is held out for validation.
  - **Held-out PHerc0826** (mean |student − fibre-aligned teacher|):

    | angle | 0° | 45° | 60° (haze peak) | 75° | aligned (floor) |
    |---|---|---|---|---|---|
    | step 0 | 0.039 | 0.110 | 0.319 | 0.182 | 0.012 |
    | step 2000 | 0.024 | 0.045 | 0.101 | 0.063 | 0.019 |
    | step 4000 | 0.026 | 0.050 | 0.122 | 0.076 | 0.015 |

  - **Training renders:** the 45° peak falls from 0.115 to 0.049–0.054, the aligned floor stays at
    0.024–0.028. `drift` (|w − w_original|) settles at about 0.13 after 500 steps.
  - **PHerc0841 labels** (never used): the step-2000 checkpoint matches Argus‑v3 in AUC, with a higher AP
    and a cleaner background in every orientation; step 4000 only matches Argus‑v3. See section 5 of the
    main README. The step-2000 checkpoint is released as Argus‑v3‑rot:
    [huggingface.co/sgoutteb/argus-v3-rot](https://huggingface.co/sgoutteb/argus-v3-rot).
