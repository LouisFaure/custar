#!/usr/bin/env bash
# Build the CPU STAR that custar must match, into .ref/STAR (git-ignored).
set -euo pipefail
VERSION=${STAR_VERSION:-2.7.2a}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST=$ROOT/.ref/STAR
if [[ ! -d $DEST ]]; then
    git clone -q --depth 1 --branch "$VERSION" https://github.com/alexdobin/STAR "$DEST"
fi
# The system compilers: they find the system zlib
make -C "$DEST/source" -j"$(nproc)" STAR CC=/usr/bin/gcc CXX=/usr/bin/g++ AR=/usr/bin/ar >/dev/null
"$DEST/source/STAR" --version
