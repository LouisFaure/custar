"""Chimeric alignments (--chimSegmentMin > 0): Chimeric.out.junction from the records of kernels/chim.cu, as STAR
2.7.2a's chimericDetectionOldOutput writes it."""

from __future__ import annotations

import numpy as np

from .align import Aligned


def junction_lines(al: Aligned, batch, paired: bool, chr_tab, rg_tab, with_rg: bool) -> bytes:
    """The lines of Chimeric.out.junction for the chimeric reads of a batch (input order). chr_tab, rg_tab: the
    chromosome names and read group IDs (output.rg_table); with_rg: --outSAMattrRGline was given."""
    if al.chim is None or not int(al.chim[0].size):
        return b""
    import cupy as cp

    from . import _kernels as K
    from .align import _scan
    from .output import BLOCK, file_index

    mult = len(al.chim) == 3  # chimericDetectionMult: (reads, records, offsets)
    n = int(al.chim[2][-1]) if mult else int(al.chim[0].size)
    lens = cp.zeros(n, dtype=cp.uint64)
    k = K.kernel("chim_mult_junctions" if mult else "chim_junctions")
    rl = (al.reads.rlen0, al.reads.rlen1) if mult else ()

    def args(out, off, ln):
        return (np.int32(n), al.chim[1], np.int32(paired), batch.names, batch.name_offsets.astype(cp.int64),
                batch.name_lengths.astype(cp.int32), batch.lengths.astype(cp.int32), *rl, *chr_tab, *rg_tab,
                file_index(batch, len(al.reads)), np.int32(with_rg), out, off, ln)

    grid = ((n + BLOCK - 1) // BLOCK,)
    k(grid, (BLOCK,), args(0, 0, lens))
    off = _scan(lens)
    out = cp.empty(int(off[-1]), dtype=cp.uint8)
    k(grid, (BLOCK,), args(out, off, 0))
    return out.get().tobytes()


def sam_lines(al: Aligned, batch, paired: bool, rg_tab, chr_tab) -> bytes:
    """The lines of Chimeric.out.sam (--chimOutType SeparateSAMold) for the chimeric reads of a batch."""
    if al.chim is None or not int(al.chim[0].size):
        return b""
    import cupy as cp

    from . import _kernels as K
    from .align import _scan
    from .output import BLOCK, extras, file_index

    n = int(al.chim[0].size)
    lens = cp.zeros(n, dtype=cp.uint64)
    k = K.kernel("chim_sam")
    r = al.reads

    def args(out, off, ln):
        return (np.int32(n), al.chim[1], r.rlen0, r.rlen1, batch.names, batch.name_offsets.astype(cp.int64),
                batch.name_lengths.astype(cp.int32), batch.seqs, batch.quals, batch.offsets.astype(cp.int64),
                batch.lengths.astype(cp.int32), np.int32(paired), r.R0, r.R2, r.roff, *rg_tab,
                file_index(batch, len(r)), batch.filt, *chr_tab, *extras(batch, bam=False), out, off, ln)

    grid = ((n + BLOCK - 1) // BLOCK,)
    k(grid, (BLOCK,), args(0, 0, lens))
    off = _scan(lens)
    out = cp.empty(int(off[-1]), dtype=cp.uint8)
    k(grid, (BLOCK,), args(out, off, 0))
    return out.get().tobytes()
