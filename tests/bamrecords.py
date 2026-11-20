"""The alignment records of a BAM file as raw bytes (BGZF is multi-member gzip), without the header."""

from __future__ import annotations

import struct

try:  # (5x faster than gzip)
    from isal.igzip import decompress
except ImportError:  # pragma: no cover
    from gzip import decompress


def records(path) -> list[bytes]:
    data = decompress(open(path, "rb").read())
    assert data[:4] == b"BAM\1"
    (l_text,) = struct.unpack_from("<i", data, 4)
    p = 8 + l_text
    (n_ref,) = struct.unpack_from("<i", data, p)
    p += 4
    for _ in range(n_ref):
        (l_name,) = struct.unpack_from("<i", data, p)
        p += 4 + l_name + 4
    out = []
    while p < len(data):
        (size,) = struct.unpack_from("<i", data, p)
        out.append(data[p : p + 4 + size])
        p += 4 + size
    return out


def header(path) -> str:
    """The header text of a BAM file."""
    with open(path, "rb") as fh:
        data = decompress(fh.read())
    (l_text,) = struct.unpack_from("<i", data, 4)
    return data[8 : 8 + l_text].decode()
