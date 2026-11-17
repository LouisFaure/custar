"""Loading a STAR index: the packed arrays read as STAR's PackedArray."""

from __future__ import annotations

import numpy as np


def packed(raw: bytes, i: int, bits: int) -> int:
    b = i * bits
    v = int.from_bytes(raw[b // 8 : b // 8 + 8], "little")
    return (v >> (b % 8)) & ((1 << bits) - 1)


def test_load(chr19_dense):
    g = chr19_dense
    assert g.chr_names == ["chr19"]
    assert g.GstrandBit == 32
    assert g.sjdbN > 0 and g.sjdbOverhang == 100
    raw = open(g.dir / "SA", "rb").read(1 << 16)
    sa = g.SA[: 1 << 16].get().tobytes()
    assert sa == raw
    # a few SA values, as the GPU reads them
    from custar import _kernels as K  # noqa: F401  (the module compiles)

    vals = [packed(raw, i, g.GstrandBit + 1) for i in range(100)]
    assert all(v & ~(1 << g.GstrandBit) < g.nGenome for v in vals)


def test_genome_padding(chr19_dense):
    g = chr19_dense
    G = g.G[:300].get()
    assert (G[:200] == 5).all()
    assert np.isin(G[200:300], [0, 1, 2, 3, 4, 5]).all()


def test_struct_sizes():
    """The sizes align.py assumes for the device structs."""
    from custar import align as A

    s = A.struct_sizes()
    assert s["PieceC"] == A.PIECE_BYTES
    assert s["SeedOut"] == A.SEEDOUT_BYTES
    assert s["WinC"] == A.WINC_BYTES
    assert s["WinA"] == A.WINA_BYTES
    assert s["WinState"] == A.WINSTATE_BYTES
    assert s["WinJob"] == A.WINJOB_BYTES
    assert s["WinOut"] == A.WINOUT_BYTES
