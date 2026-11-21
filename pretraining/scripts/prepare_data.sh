#!/usr/bin/env bash
# Convert each plain-text corpus (one document per line) to MDS shards.
# The first 1,024 non-empty lines become the validation split; the rest is train.
set -euo pipefail
: "${LUX_DATA_DIR:?set LUX_DATA_DIR}"
HERE="$(cd "$(dirname "$0")" && pwd)"

for corpus in \
    original \
    union \
    half-para \
    half-diverse; do
    python "$HERE/text_to_mds.py" \
        --input_path "$LUX_DATA_DIR/$corpus.txt" \
        --output_root "$LUX_DATA_DIR/mds_data"
done
