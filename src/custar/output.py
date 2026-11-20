"""The BAM output of STAR (Aligned.out.bam): header and records, written on the GPU."""

from __future__ import annotations

import struct

import numpy as np

from . import _kernels as K
from .align import BLOCK, Aligned, _scan, struct_sizes

STAR_VERSION = "2.7.2a"


def sam_header(g, command_line: str = "", sorted_coord: bool = False, rg: list[str] | None = None,
               opt=None) -> str:
    """STAR.cpp's header: @HD (--outSAMheaderHD), @SQ, --outSAMheaderPG, @PG, the non-blank lines of
    --outSAMheaderCommentFile, @RG, @CO. The sorted BAM's @HD gets SO:coordinate added."""
    hd = list(getattr(opt, "outSAMheaderHD", ("-",)))
    pg = list(getattr(opt, "outSAMheaderPG", ("-",)))
    com = getattr(opt, "outSAMheaderCommentFile", "-")
    lines = ["\t".join(hd) if hd[0] != "-" else "@HD\tVN:1.4"]
    if sorted_coord:
        lines[0] += "\tSO:coordinate"
    for name, length in zip(g.chr_names, g.chr_length, strict=True):
        lines.append(f"@SQ\tSN:{name}\tLN:{int(length)}")
    if pg[0] != "-":
        lines.append("\t".join(pg))
    from . import __version__

    lines.append(f"@PG\tID:custar\tPN:custar\tVN:{__version__}\tCL:{command_line}")
    if com != "-":
        with open(com, newline="") as fh:  # (a \r stays, as in STAR)
            lines += [x.rstrip("\n") for x in fh if x.strip(" \t\n\v\f\r")]
    lines += rg or []
    lines.append(f"@CO\tuser command line: {command_line}")
    return "\n".join(lines) + "\n"


def bam_header(g, text: str) -> bytes:
    t = text.encode()
    out = [b"BAM\1", struct.pack("<i", len(t)), t, struct.pack("<i", g.nChrReal)]
    for name, length in zip(g.chr_names, g.chr_length, strict=True):
        nm = name.encode() + b"\0"
        out += [struct.pack("<i", len(nm)), nm, struct.pack("<i", int(length))]
    return b"".join(out)


def rg_table(rg_ids: list[bytes]):
    """The read group IDs for the kernels: bytes, offsets, lengths (cupy)."""
    import cupy as cp

    ids = rg_ids or [b""]
    off = np.cumsum([0] + [len(x) for x in ids[:-1]]).astype(np.uint32)
    data = b"".join(ids) or b"\0"
    return (cp.asarray(np.frombuffer(data, dtype=np.uint8)), cp.asarray(off),
            cp.asarray(np.array([len(x) for x in ids], dtype=np.uint32)))


def file_index(batch, n: int):
    """Per read, the index of its read file (its read group)."""
    import cupy as cp

    f = getattr(batch, "file_indices", None)
    if f is not None:
        return f
    return cp.full(n, getattr(batch, "file_index", 0), dtype=cp.uint32)


def extras(batch, text: bool = True, bam: bool = True) -> tuple:
    """The kernel arguments of SAM input's attributes (null pointers otherwise): BAM ones, then text ones."""
    import cupy as cp

    out = []
    for want, x in ((bam, getattr(batch, "extra_bam", None)), (text, getattr(batch, "extra_text", None))):
        if want:
            out += [x[0], x[1].astype(cp.int64), x[2].astype(cp.int32)] if x is not None else [0, 0, 0]
    return tuple(out)


def bam_records(al: Aligned, batch, paired: bool, sort_keys: bool = False, rg=None, unmapped: int = 0,
                both: bool = False, mult_nmax: int = -1, only_unmapped: bool = False, sam: bool = False,
                chrs=None, wasp=None):
    """The BAM records of a batch, in input order (as STAR on one thread): the alignments of the mapped reads and,
    with ``unmapped`` (1 Within, 2 Within KeepPairs), the unmapped reads and mates.

    With sort_keys, the records of the sorted BAM instead, and the keys of STAR's coordinate sort per record:
    (refID << 32 | pos), (iRead << 32 | iTr << 8 | mate of the first exon) or iRead for unmapped records, and the
    record's offset in the bytes; iRead counts from ``batch.first_id``. ``both``: the unsorted BAM is written too
    (STAR then sends KeepPairs records to the sorted BAM in place of some alignments). ``sam``: write the lines of
    Aligned.out.sam instead of BAM records. ``chrs``: the chromosome names (``rg_table`` of them), for SAM and for
    the SA tags of chimeric records (--chimOutType WithinBAM).
    """
    import cupy as cp

    rb = struct_sizes()["ReadRes"]
    n = len(al.reads)
    res32 = al.res.view(cp.int32).reshape(n, rb // 4)
    ut = res32[:, 0]
    mapped = ut == -1
    ntr = cp.where(mapped, res32[:, 1], 0).astype(cp.int64)
    if mult_nmax >= 0:  # --outSAMmultNmax: the first alignments only (the best ones are at the top)
        ntr = cp.minimum(ntr, mult_nmax)
    extra = cp.zeros(n, dtype=cp.int64)
    if unmapped:
        extra = cp.where(~mapped & (ut >= 0), 1, 0)  # the unmapped read (-3: held for BySJout)
        if paired and (unmapped == 1 or sort_keys):
            extra = cp.where(mapped, 1, extra)  # the unmapped mate of a half-mapped pair
    if only_unmapped:  # the records of the reads with no alignment (as the transcriptome BAM gets them), and per read
        ntr = cp.zeros(n, dtype=cp.int64)
        extra = cp.where(~mapped & (ut >= 0), 1, 0)
    chimj = ut <= -9  # chimeric reads of --chimOutType WithinBAM: their chimeric records only
    if only_unmapped:
        chimj = cp.zeros(n, dtype=cp.bool_)
    per = ntr + extra + chimj.astype(cp.int64)
    total = int(per.sum())
    first_read = batch.first_id // (2 if paired else 1)
    if total == 0:
        e = cp.empty(0, dtype=cp.uint8)
        if only_unmapped:
            return e, cp.zeros(n, dtype=cp.uint64)
        return (e, cp.empty((0, 3), dtype=cp.uint64)) if sort_keys else e
    t = cp.repeat(cp.arange(n, dtype=cp.uint32), per)
    start = cp.cumsum(per) - per
    m = (cp.arange(total, dtype=cp.int64) - start[t]).astype(cp.uint32)
    last = m == per[t].astype(cp.uint32) - 1
    hasx = extra[t] > 0
    m = cp.where(last & hasx, cp.where(mapped[t], cp.uint32(0xFFFFFFFE), cp.uint32(0xFFFFFFFF)), m)
    m = cp.where(chimj[t], cp.uint32(0xFFFFFFFD), m)
    recs = cp.stack([t, m], axis=1).reshape(-1)
    lens = cp.zeros(total, dtype=cp.uint64)
    nrec = cp.zeros(total, dtype=cp.uint32)
    grid = ((total + BLOCK - 1) // BLOCK,)
    rgs, rg_off, rg_len = rg if rg is not None else rg_table([b""])
    fidx = file_index(batch, n)
    filt = batch.filt[0::2] if paired else batch.filt
    filt_rows = batch.filt  # per row (mates alternate); the kernel reads the row of mate 1
    del filt

    chim_idx, chim_recs = 0, 0
    if al.chim is not None and bool(chimj.any()):
        chim_idx = cp.full(n, 0xFFFFFFFF, dtype=cp.uint32)
        chim_idx[al.chim[0]] = cp.arange(al.chim[0].size, dtype=cp.uint32)
        chim_recs = al.chim[1]
    chr_tab = chrs if chrs is not None else (0, 0, 0)
    k_main = K.kernel("bam_records")
    k_chim = K.kernel("bam_records_chim") if not isinstance(chim_recs, int) else None

    def k(grid, block, a):  # the chimeric records of WithinBAM by a kernel of their own (its local memory)
        k_main(grid, block, a)
        if k_chim is not None:
            k_chim(grid, block, a)

    def args(out, off, ln, nr, roff, keys):
        return (recs, np.int32(total), al.res, al.slots.slotptr, al.reads.rlen0, al.reads.rlen1, batch.names,
                batch.name_offsets.astype(cp.int64), batch.name_lengths.astype(cp.int32), batch.seqs, batch.quals,
                batch.offsets.astype(cp.int64), batch.lengths.astype(cp.int32), np.int32(paired), out, off, ln, nr,
                roff, keys, al.reads.R0, al.reads.R2, al.reads.roff, rgs, rg_off, rg_len, fidx, filt_rows,
                np.int32(unmapped), np.int32(2 if sort_keys and both else int(sort_keys)), np.uint64(first_read),
                getattr(batch, "read_ids", None) if getattr(batch, "read_ids", None) is not None else 0,
                np.int32(sam), *chr_tab, chim_idx, chim_recs, *extras(batch),
                *(wasp if wasp is not None else (0, 0)), al.reads.clip5 if al.reads.clip5 is not None else 0)

    k(grid, (BLOCK,), args(0, 0, lens, nrec, 0, 0))
    off = _scan(lens)
    out = cp.empty(int(off[-1]), dtype=cp.uint8)
    if only_unmapped:
        k(grid, (BLOCK,), args(out, off, 0, 0, 0, 0))
        per_read = cp.zeros(n, dtype=cp.uint64)
        cp.add.at(per_read, t.astype(cp.int64), lens)
        return out, per_read
    if not sort_keys:
        k(grid, (BLOCK,), args(out, off, 0, 0, 0, 0))
        return out
    roff = _scan(nrec)
    nr = int(roff[-1])
    keys = cp.empty(3 * max(nr, 1), dtype=cp.uint64)
    k(grid, (BLOCK,), args(out, off, 0, 0, roff, keys))
    return out, keys[: 3 * nr].reshape(nr, 3)


def unmapped_fastx(al: Aligned, batch, paired: bool, which: int, bc=None) -> bytes:
    """--outReadsUnmapped Fastx: the text of Unmapped.out.mate1 (which 0) or mate2 (1, or 2: STARsolo's barcode
    reads) for a batch."""
    import cupy as cp

    n = len(al.reads)
    k = K.kernel("unmapped_fastx")
    lens = cp.zeros(n, dtype=cp.uint64)
    b = bc if bc is not None else batch
    i64 = lambda x: x.astype(cp.int64)  # noqa: E731
    i32 = lambda x: x.astype(cp.int32)  # noqa: E731

    def args(out, off, ln):
        return (np.int32(n), al.res, al.slots.slotptr, np.int32(paired), np.int32(which), batch.names,
                i64(batch.name_offsets), i32(batch.name_lengths), batch.seqs, batch.quals, i64(batch.offsets),
                i32(batch.lengths), batch.filt, b.seqs, b.quals, i64(b.offsets), i32(b.lengths),
                np.int32(bc is not None), *extras(batch, bam=False), out, off, ln)

    grid = ((n + BLOCK - 1) // BLOCK,)
    k(grid, (BLOCK,), args(0, 0, lens))
    off = _scan(lens)
    out = cp.empty(max(int(off[-1]), 1), dtype=cp.uint8)
    k(grid, (BLOCK,), args(out, off, 0))
    return out[: int(off[-1])].get().tobytes()
