"""Signal output (--outWigType bedGraph|wiggle [read1_5p|read2], --outWigStrand, --outWigNorm,
--outWigReferencesPrefix): signalFromBAM of STAR 2.7.2a, from a coordinate-sorted BAM file, on the GPU."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from . import _kernels as K
from .align import _scan

BLOCK = 128


def _read_bam_raw(path):
    """A BAM file inflated: the header's bytes, the records' bytes and the offsets of the records."""
    from isal import igzip

    data = igzip.decompress(Path(path).read_bytes())
    if data[:4] != b"BAM\1":
        raise ValueError(f"{path}: not a BAM file")
    (l_text,) = struct.unpack_from("<i", data, 4)
    o = 8 + l_text
    (n_ref,) = struct.unpack_from("<i", data, o)
    o += 4
    for _ in range(n_ref):
        (ln,) = struct.unpack_from("<i", data, o)
        o += 8 + ln
    recs = memoryview(data)[o:]
    offs = []
    p = 0
    end = len(recs)
    unpack = struct.Struct("<i").unpack_from
    while p + 4 <= end:
        offs.append(p)
        p += 4 + unpack(recs, p)[0]
    return data[:o], recs, np.array(offs, dtype=np.uint64)


def _read_bam(path):
    """The references (names, lengths) and the records' bytes and offsets of a BAM file."""
    header, recs, offs = _read_bam_raw(path)
    (l_text,) = struct.unpack_from("<i", header, 4)
    o = 12 + l_text
    names, lens = [], []
    while o < len(header):
        (ln,) = struct.unpack_from("<i", header, o)
        names.append(bytes(header[o + 4 : o + 4 + ln - 1]).decode())
        (L,) = struct.unpack_from("<i", header, o + 4 + ln)
        lens.append(L)
        o += 8 + ln
    return names, lens, recs, offs


def _lines(head: tuple, k: int) -> bytes:
    """sig_lines: the size pass, then the text."""
    import cupy as cp

    ln = cp.zeros(k, dtype=cp.uint64)
    grid = ((k + BLOCK - 1) // BLOCK,)
    K.kernel("sig_lines")(grid, (BLOCK,), (*head, 0, 0, ln))
    off = _scan(ln)
    buf = cp.empty(int(off[-1]), dtype=cp.uint8)
    K.kernel("sig_lines")(grid, (BLOCK,), (*head, buf, off, 0))
    return buf.get().tobytes()


def wig_flags(opt) -> dict:
    t = list(opt.outWigType)
    fmt = {"bedGraph": 0, "wiggle": 1}.get(t[0])
    if fmt is None:
        raise ValueError("--outWigType: None, bedGraph or wiggle")
    wtype = 0 if len(t) == 1 else {"read1_5p": 1, "read2": 2}.get(t[1])
    if wtype is None:
        raise ValueError("--outWigType: the 2nd word is read1_5p or read2")
    strand = {"Stranded": True, "Unstranded": False}.get(opt.outWigStrand)
    if strand is None:
        raise ValueError("--outWigStrand: Stranded or Unstranded")
    norm = {"None": 0, "RPM": 1}.get(opt.outWigNorm)
    if norm is None:
        raise ValueError("--outWigNorm: None or RPM")
    return {"fmt": fmt, "type": wtype, "strand": strand, "norm": norm, "prefix": opt.outWigReferencesPrefix}


def signal_from_bam(bam_path, out_prefix: str, opt) -> None:
    """<out_prefix>Signal.{Unique,UniqueMultiple}.str{1,2}.out.{bg,wig}."""
    import cupy as cp

    f = wig_flags(opt)
    names, lens, recs, offs = _read_bam(bam_path)
    n = int(offs.size)
    keep_ref = [f["prefix"] == "-" or nm.startswith(f["prefix"]) for nm in names]
    d_bam = cp.asarray(np.frombuffer(recs, dtype=np.uint8) if len(recs) else np.zeros(1, np.uint8))
    d_off = cp.asarray(offs if n else np.zeros(1, np.uint64))
    tid = cp.zeros(max(n, 1), dtype=cp.int32)
    nh = cp.zeros(max(n, 1), dtype=cp.uint32)
    ncon = cp.zeros(max(n, 1), dtype=cp.uint32)
    nh_raw = cp.zeros(max(n, 1), dtype=cp.uint32)
    if n:
        K.kernel("sig_records")(((n + BLOCK - 1) // BLOCK,), (BLOCK,),
                                (np.int32(n), d_bam, d_off, np.int32(f["type"]), tid, nh, ncon, nh_raw))
    tid_h = tid.get()[:n]
    sigN = 4 if f["strand"] else 2
    norm = [1.0] * sigN
    rpm = f["norm"] == 1
    if rpm:  # the reads (records) of the references kept, from their NH
        raw = nh_raw.get()[:n]
        ok = (tid_h >= 0) & np.array([keep_ref[t] if t >= 0 else False for t in tid_h], dtype=bool) & \
            (raw != 0xFFFFFFFF)
        n_uniq = float(np.count_nonzero(ok & (raw == 1)))
        mult = raw[ok & (raw > 1)].astype(np.float64)
        n_mult = float(np.add.accumulate(1.0 / mult)[-1]) if mult.size else 0.0  # summed in order
        n0 = 1.0e6 / n_uniq if n_uniq else float("inf")
        n1 = 1.0e6 / (n_uniq + n_mult) if n_uniq + n_mult else float("inf")
        norm = [n0, n1, n0, n1][:sigN]
    ext = ".bg" if f["fmt"] == 0 else ".wig"
    files = [f"{out_prefix}Signal.Unique.str1.out{ext}", f"{out_prefix}Signal.UniqueMultiple.str1.out{ext}",
             f"{out_prefix}Signal.Unique.str2.out{ext}", f"{out_prefix}Signal.UniqueMultiple.str2.out{ext}"][:sigN]
    outs = [open(p, "wb") for p in files]  # noqa: SIM115 (closed below)
    coff = _scan(ncon[:n].astype(cp.uint64)) if n else cp.zeros(1, dtype=cp.uint64)
    try:
        # the records of each reference, as STAR goes through them (a change of tid closes the reference)
        starts = np.flatnonzero(np.concatenate([[True], tid_h[1:] != tid_h[:-1]])) if n else np.zeros(0, int)
        bounds = list(starts) + [n]
        for a, z in zip(bounds[:-1], bounds[1:], strict=True):
            t = int(tid_h[a])
            if t < 0 or not keep_ref[t]:
                continue
            chr_len = lens[t] + 1  # one extra base, always 0
            sig = cp.zeros(chr_len * sigN, dtype=cp.float64)
            m = int(coff[z] - coff[a])
            if m:
                key = cp.empty(m, dtype=cp.uint64)
                cnh = cp.empty(m, dtype=cp.uint32)
                K.kernel("sig_contrib")((((z - a) + BLOCK - 1) // BLOCK,), (BLOCK,),
                                        (np.int32(a), np.int32(z), d_bam, d_off, nh, coff, np.int32(f["type"]),
                                         np.int32(f["strand"]), key, cnh))
                # stable order by (position, strand): the contributions of a position stay in record order
                order = cp.argsort(key * cp.uint64(m) + cp.arange(m, dtype=cp.uint64))
                key = key[order]
                cnh = cnh[order]
                new = cp.ones(m, dtype=cp.bool_)
                new[1:] = key[1:] != key[:-1]
                rs = cp.flatnonzero(new).astype(cp.uint64)
                rs = cp.concatenate([rs, cp.array([m], dtype=cp.uint64)])
                nrun = int(rs.size) - 1
                K.kernel("sig_sum")(((nrun + BLOCK - 1) // BLOCK,), (BLOCK,),
                                    (np.int32(nrun), rs, key, cnh, np.int32(sigN), sig))
            chr_b = cp.asarray(np.frombuffer(names[t].encode(), dtype=np.uint8))
            for is_ in range(sigN):
                v = sig[is_::sigN]
                if f["fmt"] == 1:
                    outs[is_].write(f"variableStep chrom={names[t]}\n".encode())
                    st = cp.flatnonzero(v != 0).astype(cp.uint64)
                    en = st
                else:
                    prev = cp.concatenate([cp.zeros(1, dtype=cp.float64), v[:-1]])
                    ch = cp.flatnonzero(v != prev).astype(cp.uint64)
                    nz = v[ch] != 0
                    nxt = cp.concatenate([ch[1:], cp.array([chr_len], dtype=cp.uint64)])
                    st, en = ch[nz], nxt[nz]
                k = int(st.size)
                if not k:
                    continue
                head = (np.int32(k), st, en, sig, np.int32(sigN), np.int32(is_), chr_b, np.int32(chr_b.size),
                        np.float64(norm[is_]), np.int32(rpm), np.int32(f["fmt"]))
                outs[is_].write(_lines(head, k))
    finally:
        for o in outs:
            o.close()
