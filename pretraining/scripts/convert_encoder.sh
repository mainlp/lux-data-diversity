#!/usr/bin/env bash
# Usage: convert_encoder.sh <mini|base> <luni|diverse|para|ltz-e1|vanilla> [checkpoint]
# Converts the final checkpoint (latest-rank0.pt, i.e. end of epoch 10; this is what was released)
# to Hugging Face format in $LUX_RUNS_DIR/<run_name>/huggingface. Requires LUX_DATA_DIR, LUX_RUNS_DIR.
set -euo pipefail
SIZE="${1:?size: mini|base}"
SETTING="${2:?setting: luni|diverse|para|ltz-e1|vanilla}"
: "${LUX_DATA_DIR:?set LUX_DATA_DIR}" "${LUX_RUNS_DIR:?set LUX_RUNS_DIR}"

HERE="$(cd "$(dirname "$0")" && pwd)"
RUN_NAME="encoder_${SIZE}_${SETTING}"
CKPT="${3:-$LUX_RUNS_DIR/$RUN_NAME/latest-rank0.pt}"

python "$HERE/convert_to_hf.py" \
    -c "$CKPT" \
    -p "$HERE/../configs/${SIZE}/${RUN_NAME}.yaml" \
    -o "$LUX_RUNS_DIR/$RUN_NAME/huggingface"
