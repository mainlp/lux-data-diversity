#!/usr/bin/env bash
# Train the two BPE tokenizers used for pretraining (vocab 50,368, min_freq 2).
#   union-tokenizer    -> trained on union; used by luni, diverse, para, vanilla
#   original-tokenizer -> trained on original; used by ltz-e1 only
set -euo pipefail
: "${LUX_DATA_DIR:?set LUX_DATA_DIR}"
HERE="$(cd "$(dirname "$0")" && pwd)"

python "$HERE/train_tokenizer.py" \
    --data_files "$LUX_DATA_DIR/union.txt" \
    --tokenizer_path "$LUX_DATA_DIR/union-tokenizer"

python "$HERE/train_tokenizer.py" \
    --data_files "$LUX_DATA_DIR/original.txt" \
    --tokenizer_path "$LUX_DATA_DIR/original-tokenizer"
