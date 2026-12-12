#!/usr/bin/env bash
# Rotation study of an ink-detection model on one tifxyz segment (CPU or GPU).
# Run from the villa/vesuvius environment (it provides the `vesuvius` package and `python`).
#
#   VC_RENDER="./VC3D-xxxx-linux-x86_64.AppImage vc_render_tifxyz" \
#   bash run_study.sh <surface_dir> <volume_url> <checkpoint.pth> <model_label> <work_dir> <out_dir>
#
# Example:
#   bash run_study.sh seed_3170_3561_6594/auto_grown_20261118035738486 \
#     s3://vesuvius-challenge-open-data/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/ \
#     argus-v3.pth Argus-v3 work work/argus_v3
set -euo pipefail
SURF=$1; VOL=$2; CKPT=$3; LABEL=$4; WORK=$5; OUT=$6
VC_RENDER=${VC_RENDER:-vc_render_tifxyz}
ANGLES=${ANGLES:-"0 -22 5 10 15 20 25 30 35 40 90 180"}   # -22 = fibres on the pixel axes for this segment
OPT=${OPT:--22}
TEXT_CROP=${TEXT_CROP:-"1350 2550 1250 2950"}               # y0 y1 x0 x1 of a text area (render pixels)
HERE=$(cd "$(dirname "$0")" && pwd)
export MODEL_LABEL=$LABEL
mkdir -p "$WORK" "$OUT"

if [ ! -d "$WORK/render_28.zarr" ]; then
  $VC_RENDER --volume "$VOL" --segmentation "$SURF" --zarr-output "$WORK/render_28.tmp.zarr" \
    --scale 1 --group-idx 0 --num-slices 28 --cache-gb 2
  mv "$WORK/render_28.tmp.zarr" "$WORK/render_28.zarr"
fi
python "$HERE/rotation_study.py" infer "$WORK/render_28.zarr" "$CKPT" "$OUT" --angles $ANGLES
python "$HERE/rotation_study.py" analyse "$WORK/render_28.zarr" "$OUT" --angles $(echo $ANGLES | tr ' ' '\n' | sort -n | tr '\n' ' ')
python "$HERE/fibre_orientation.py" "$WORK/render_28.zarr" "$OUT" --crop $TEXT_CROP
python "$HERE/optimum.py" "$WORK/render_28.zarr" "$OUT" --opt "$OPT" --crop $TEXT_CROP
echo "done: $OUT"
