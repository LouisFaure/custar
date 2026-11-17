#!/usr/bin/env bash
# Build the stage oracle: STAR 2.7.2a (.ref/STAR) with the dump hooks of oracle_dump.h, into .ref/STAR-oracle.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$HERE/../..
SRC=$ROOT/.ref/STAR
DEST=$ROOT/.ref/STAR-oracle
if [[ ! -d $DEST ]]; then
    mkdir -p "$DEST"
    cp -r "$SRC/source" "$DEST/source"
    make -C "$DEST/source" clean >/dev/null 2>&1 || true
fi
cp "$HERE/oracle_dump.h" "$DEST/source/"
python3 "$HERE/patch_star.py" "$DEST/source"
make -C "$DEST/source" -j"$(nproc)" STAR CC=/usr/bin/gcc CXX=/usr/bin/g++ AR=/usr/bin/ar >/dev/null
echo "$DEST/source/STAR"
