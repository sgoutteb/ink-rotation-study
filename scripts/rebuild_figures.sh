#!/usr/bin/env bash
# Rebuild every figure of the README from existing study outputs (no inference).
#   bash rebuild_figures.sh <render_28.zarr> <argus_out> <reader_out>
set -euo pipefail
R=$1; A=$2; B=$3
CROP=${TEXT_CROP:-"1350 2550 1250 2950"}
ZOOM=${ZOOM_CROP:-"1750 2450 1950 2950"}
S=$(cd "$(dirname "$0")" && pwd); D=$S/../docs
PY=${PY:-python}
for pair in "Argus-v3:$A" "Reader-v3:$B"; do
  export MODEL_LABEL=${pair%%:*}; O=${pair#*:}
  "$PY" "$S/rotation_study.py" analyse "$R" "$O" --angles -22 0 5 10 15 20 25 30 35 40 90 180 | tail -1
  "$PY" "$S/fibre_orientation.py" "$R" "$O" --crop $CROP | tail -1
  "$PY" "$S/optimum.py" "$R" "$O" --opt -22 --crop $CROP | tail -1
done
cd "$S"
"$PY" compare_models.py "$D/fig_model_comparison.png" "Argus-v3=$A" "Reader-v3=$B"
"$PY" make_before_after.py "$R" "$D" --opt -22 --text $CROP --zoom $ZOOM "Argus-v3=$A" "Reader-v3=$B"
