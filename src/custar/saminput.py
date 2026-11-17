"""SAM input (--readFilesType SAM SE|PE), as STAR 2.7.2a's processChunks reads it: each record a read (the two
records of a pair one after the other), its sequence and qualities turned back when the record is reversed (0x10),
the filter flag from 0x800, and the record's attributes kept for the outputs (readNameExtra): as text, and as
BAM attributes (bamAttrArrayWriteSAMtags: i as int32, A, Z, f; the other types skipped)."""

from __future__ import annotations

import gzip
import struct

import numpy as np

from .fastq import NT4, ReadBatch

COMP = bytes.maketrans(b"ACGTNRYKMSWBDVHacgtnrykmswbdvh", b"TGCANYRMKSWVHBDtgcanyrmkswvhbd")


def _open(path):
    p = str(path)
    return gzip.open(p, "rb") if p.endswith(".gz") else open(p, "rb")


def _bam_tags(extra: bytes) -> bytes:
    out = []
    for a in extra.split(b"\t"):
        if len(a) < 5:
            continue
        t = a[3:4]
        v = a[5:]
        if t == b"i":
            out.append(a[:2] + b"i" + struct.pack("<i", int(v)))
        elif t == b"A":
            out.append(a[:2] + b"A" + v[:1])
        elif t == b"Z":
            out.append(a[:2] + b"Z" + v + b"\0")
        elif t == b"f":
            out.append(a[:2] + b"f" + struct.pack("<f", float(v)))
    return b"".join(out)


def _records(paths, pe: bool):
    """(name, flag, seq, qual, extra) per read, mates in their order (the first record's 0x80 sets its mate)."""
    for fi, p in enumerate(paths):
        with _open(p) as fh:
            pending = None
            for line in fh:
                if line.startswith(b"@"):
                    continue
                f = line.rstrip(b"\r\n").split(b"\t", 11)
                if len(f) < 11:
                    continue
                if f[0] == b"FILE":
                    continue
                flag = int(f[1])
                seq, qual = f[9], f[10]
                if flag & 0x10:
                    seq = seq.translate(COMP)[::-1]
                    qual = qual[::-1]
                rec = (f[0], flag, seq, qual, f[11].lstrip(b" \t") if len(f) > 11 else b"", fi)
                if not pe:
                    yield (rec,)
                elif pending is None:
                    pending = rec
                else:
                    first, second = pending, rec
                    pending = None
                    yield (second, first) if first[1] & 0x80 else (first, second)


def read_sam_groups(paths, pe: bool, group_bases: int):
    """ReadBatch groups of about group_bases bases from the SAM files, with xt (attribute text) and xb (BAM)
    attributes per row (``extra_text``, ``extra_bam``: bytes, offsets, lengths, on the GPU)."""
    import cupy as cp

    first_id = 0
    buf = []
    bases = 0

    def flush():
        nonlocal first_id, buf, bases
        rows = [r for rd in buf for r in rd]
        names = [r[0] for r in rows]  # (cut at --readNameSeparator by run.trim_names)
        seqs = [r[2] for r in rows]
        quals = [r[3] for r in rows]
        xt = [r[4] for r in rows]
        xb = [_bam_tags(x) for x in xt]

        def col(items):
            ln = np.array([len(x) for x in items], dtype=np.int64)
            off = np.cumsum(ln) - ln
            data = np.frombuffer(b"".join(items) or b"\0", dtype=np.uint8)
            return cp.asarray(data), cp.asarray(off), cp.asarray(ln.astype(np.int32))

        seq_d, off, ln = col(seqs)
        qual_d, _, _ = col(quals)
        name_d, noff, nln = col(names)
        codes = cp.asarray(NT4)[seq_d]
        # readFilter: readLoad sets it per mate, the last one (mate 2) stays
        filt = cp.asarray(np.array([1 if rd[-1][1] & 0x800 else 0 for rd in buf for _ in rd], dtype=np.int32))
        batch = ReadBatch(codes, qual_d, off, ln, name_d, noff, nln, first_id, seqs=seq_d, filt=filt)
        files = np.array([rd[0][5] for rd in buf], dtype=np.uint32)
        if (files == files[0]).all():
            batch.file_index = int(files[0])
        else:
            batch.file_indices = cp.asarray(files)
        batch.extra_text = col(xt)
        batch.extra_bam = col(xb)
        first_id += len(rows)
        buf = []
        bases = 0
        return batch

    for rd in _records(paths, pe):
        buf.append(rd)
        bases += sum(len(r[2]) for r in rd)
        if bases >= group_bases:
            yield flush()
    if buf:
        yield flush()
