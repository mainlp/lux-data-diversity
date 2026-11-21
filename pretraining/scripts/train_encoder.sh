#!/usr/bin/env bash
# Usage: train_encoder.sh <mini|base> <luni|diverse|para|ltz-e1|vanilla> [key=value overrides ...]
# Run from anywhere; requires BERT24_DIR (patched bert24 checkout), LUX_DATA_DIR, LUX_RUNS_DIR.
set -euo pipefail
SIZE="${1:?size: mini|base}"
SETTING="${2:?setting: luni|diverse|para|ltz-e1|vanilla}"
: "${BERT24_DIR:?set BERT24_DIR}" "${LUX_DATA_DIR:?set LUX_DATA_DIR}" "${LUX_RUNS_DIR:?set LUX_RUNS_DIR}"
: "${WANDB_ENTITY:?set WANDB_ENTITY (any name works with WANDB_MODE=offline; see README)}"

HERE="$(cd "$(dirname "$0")" && pwd)"
RUN_NAME="encoder_${SIZE}_${SETTING}"
CONFIG="$HERE/../configs/${SIZE}/${RUN_NAME}.yaml"
OUTPUT_DIR="$LUX_RUNS_DIR/$RUN_NAME"
mkdir -p "$OUTPUT_DIR"

cd "$BERT24_DIR"
composer main.py "$CONFIG" "${@:3}" >> "$OUTPUT_DIR/train.log" 2>&1
