#!/usr/bin/env bash
# Download the public fine-tuning data from ltzGLUE (pinned commit) into $FT_DATA_DIR.
# POS, IC and all destandardized test sets are not public (see README.md).
set -euo pipefail

LTZGLUE_COMMIT=30b16b961cfac3cac8e1221a9d5ca3cdc3427974
: "${FT_DATA_DIR:?set FT_DATA_DIR to the target directory}"

if [ -e "$FT_DATA_DIR" ] && [ -n "$(ls -A "$FT_DATA_DIR")" ]; then
    echo "$FT_DATA_DIR exists and is not empty; refusing to overwrite" >&2
    exit 1
fi
mkdir -p "$FT_DATA_DIR"

curl -fsSL "https://codeload.github.com/plumaj/ltzGLUE/tar.gz/$LTZGLUE_COMMIT" \
    | tar -xz -C "$FT_DATA_DIR" --strip-components=2 "ltzGLUE-$LTZGLUE_COMMIT/data"

# The JSON files are stored with Git LFS, so the archive only contains pointer files.
# Replace each pointer with the actual file and check it against the pointer's hash and size.
cd "$FT_DATA_DIR"
grep -rl --null "^version https://git-lfs.github.com/spec/v1" . | while IFS= read -r -d '' f; do
    oid=$(sed -n 's/^oid sha256:\([0-9a-f]*\)$/\1/p' "$f")
    size=$(sed -n 's/^size \([0-9]*\)$/\1/p' "$f")
    rel=${f#./}
    echo "fetching $rel"
    curl -fsSL -o "$f.part" "https://media.githubusercontent.com/media/plumaj/ltzGLUE/$LTZGLUE_COMMIT/data/$rel"
    if [ "$(sha256sum "$f.part" | cut -d' ' -f1)" != "$oid" ] || [ "$(stat -c %s "$f.part")" != "$size" ]; then
        echo "checksum mismatch for $rel" >&2
        exit 1
    fi
    mv "$f.part" "$f"
done

echo "Fine-tuning data written to $FT_DATA_DIR:"
ls "$FT_DATA_DIR"
