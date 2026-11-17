"""--runMode genomeGenerate on the GPU: the genome, its suffix array and SAindex, and the annotations inserted, as
STAR 2.7.2a writes them (Genome::genomeGenerate)."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

from . import _kernels as K

BLOCK = 256
SPACER = 5
LUT = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate(b"ACGT"):
    LUT[_c] = _i
    LUT[_c + 32] = _i


def scan_fasta(paths, bin_bits: int):
    """genomeScanFastaFiles: names, chrStart (padded to the bins), lengths and the genome (codes, spacers between)."""
    nbin = 1 << bin_bits
    names, starts, lengths, seqs = [], [], [], []
    n = 0

    def pad(x):
        return ((x + 1) // nbin + 1) * nbin

    for p in paths:
        data = Path(p).read_bytes()
        if not data.startswith(b">"):
            raise ValueError(f"--genomeFastaFiles {p}: not a FASTA file")
        for rec in data[1:].split(b"\n>"):
            head, _, body = rec.partition(b"\n")
            tok = head.split()
            if n > 0:
                n = pad(n)
            names.append(tok[0].decode() if tok else "")
            starts.append(n)
            raw = np.frombuffer(body, dtype=np.uint8)
            raw = raw[raw >= 32]  # control characters (and the line ends) skipped
            seqs.append(LUT[raw])
            lengths.append(int(raw.size))
            n += int(raw.size)
    n = pad(n)
    G = np.full(n, SPACER, dtype=np.uint8)
    for s, q in zip(starts, seqs, strict=True):
        G[s : s + q.size] = q
    return names, starts + [n], lengths, G


def apply_consensus(path, names, starts, G) -> None:
    """--genomeConsensusFile: the alternative allele of each line (chr, position, id, ref, alt) written into the
    genome where the reference base agrees (or is N). As STAR reads the file (a stream of words): a line whose
    position is not a number (a VCF header) stops it."""
    import re

    cs = {n: s for n, s in zip(names, starts, strict=False)}
    code = {"A": 0, "C": 1, "G": 2, "T": 3, "a": 0, "c": 1, "g": 2, "t": 3}
    num = re.compile(r"\+?\d+")
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if not f:
            continue
        m = num.match(f[1]) if len(f) > 1 else None
        if m is None:
            return  # the stream failed
        if len(f) < 5 or f[0] not in cs:
            continue
        ref, alt = code.get(f[3][:1], 4), code.get(f[4][:1], 4)  # convertNucleotidesToNumbers of the first base
        p = int(m.group()) - 1 + cs[f[0]]
        if G[p] == ref or G[p] > 3:
            G[p] = alt


def _sort_chunk(G2, pos, lim):
    """The positions of one chunk sorted as STAR's funCompareSuffixes: by the bases (keys of 21, the spacer ending
    the comparison), the position breaking the ties. brk[i]: element i starts a new class (differs from i - 1)."""
    import cupy as cp

    pos = cp.sort(pos)  # (ties: by position; every later sort is stable)
    n = int(pos.size)

    def keys_at(p, off):
        m = int(p.size)
        k = cp.empty(m, dtype=cp.uint64)
        f = cp.empty(m, dtype=cp.uint8)
        K.kernel("gg_keys")(((m + BLOCK - 1) // BLOCK,), (BLOCK,),
                            (G2, p, np.uint64(m), np.uint64(off), np.uint64(lim), k, f))
        return k, f

    k, f = keys_at(pos, 0)
    o = cp.argsort(k, kind="stable")
    pos, k, f = pos[o], k[o], f[o]
    # the elements still tied (equal keys, no spacer reached), as a subset: their slots in pos (in order) and class
    brk = cp.ones(n, dtype=cp.bool_)
    if n > 1:
        brk[1:] = (k[1:] != k[:-1]) | (f[:-1] == 1)
    cls = cp.cumsum(brk) - 1
    del k, f
    keep = cp.bincount(cls)[cls] > 1
    slot = cp.flatnonzero(keep)
    cls = cls[slot]
    off = 21
    while slot.size:
        p = pos[slot]
        k2, f2 = keys_at(p, off)
        o = cp.argsort(k2, kind="stable")
        o = o[cp.argsort(cls[o], kind="stable")]  # by (class, key, position)
        p, k2, f2, c = p[o], k2[o], f2[o], cls[o]
        pos[slot] = p  # (the slots of a class are contiguous and in order)
        nb = cp.ones(slot.size, dtype=cp.bool_)
        if slot.size > 1:
            nb[1:] = (c[1:] != c[:-1]) | (k2[1:] != k2[:-1]) | (f2[:-1] == 1)
        c = cp.cumsum(nb) - 1
        keep = cp.bincount(c)[c] > 1
        slot = slot[keep]
        cls = c[keep]
        off += 21
    return pos


def _sai_chunk(G2, pos, isa0, nb, rec_pref, rec_isa, nmark, last_valid, live) -> None:
    """The SAindex of SA entries [isa0, isa0 + size): genomeSAindexChunk's records, as (prefix, isa) pairs per level,
    and the targets of its N marks."""
    import cupy as cp

    m = int(pos.size)
    ind = cp.empty(m, dtype=cp.uint32)
    l4 = cp.empty(m, dtype=cp.int8)
    K.kernel("gg_sai_ind")(((m + BLOCK - 1) // BLOCK,), (BLOCK,), (G2, pos, np.uint64(m), np.int32(nb), ind, l4))
    isa = cp.arange(isa0, isa0 + m, dtype=cp.uint64)
    for L in range(nb):
        pref = (ind >> np.uint32(2 * (nb - 1 - L))).astype(cp.int64)
        valid = (l4 < 0) | (l4 > L)
        if live[L] is None:  # the level is recorded only when SA[0] is valid at it (ind0 starts at -1)
            live[L] = bool(valid[0])
        vi = cp.flatnonzero(valid)
        vp = pref[vi]
        prev = cp.concatenate([cp.array([-1 if last_valid[L] is None else last_valid[L]], dtype=cp.int64), vp[:-1]])
        if live[L]:
            new = vp != prev
            if last_valid[L] is None and vi.size:
                new[0] = True
            rec_pref[L].append(vp[new].get())
            rec_isa[L].append(isa[vi][new].get())
        # N marks: entries with a non-base at L or before; the last valid prefix before them
        nm = cp.flatnonzero((l4 >= 0) & (l4 <= L))
        if nm.size:
            j = cp.searchsorted(vi, nm) - 1  # the last valid entry before
            lv = cp.where(j >= 0, vp[cp.maximum(j, 0)],
                          cp.int64(-1 if last_valid[L] is None or not live[L] else last_valid[L]))
            if not live[L]:
                lv = cp.full(nm.size, -1, dtype=cp.int64)
            nmark[L].append(lv.get())
        if vi.size:
            last_valid[L] = int(vp[-1])


def sai_pack(rec_pref, rec_isa, nmark, nb: int, gsb: int, sai_start):
    """The packed SAi (cupy, padded) and its size in bytes, from the records of _sai_chunk over the whole SA."""
    import cupy as cp

    n_sai = sai_start[nb]
    absent = 1 << (gsb + 2)
    nbit = 1 << (gsb + 1)
    sai = np.zeros(n_sai, dtype=np.uint64)
    for L in range(nb):
        size = 1 << (2 * (L + 1))
        vals = np.zeros(size, dtype=np.uint64)
        if rec_pref[L]:
            p = np.concatenate(rec_pref[L])
            i = np.concatenate(rec_isa[L]).astype(np.uint64)
            if p.size:
                present = np.zeros(size, dtype=bool)
                present[p] = True
                vals[p] = i
                # absent prefixes before a present one: the next present isa, marked absent
                nxt = np.full(size + 1, np.iinfo(np.uint64).max, dtype=np.uint64)
                nxt[p] = i
                nxt = np.minimum.accumulate(nxt[::-1])[::-1][:size]
                fill = (~present) & (np.arange(size) < p.max())
                vals[fill] = nxt[fill] | np.uint64(absent)
        sai[sai_start[L] : sai_start[L] + size] = vals
        if nmark[L]:
            t = np.concatenate(nmark[L])
            tgt = sai_start[L] + t  # (-1: the last entry of the level before, as STAR's ind0 = -1)
            tgt = tgt[tgt >= 0]
            sai[np.unique(tgt)] |= np.uint64(nbit)
    swl = gsb + 3
    sai_bytes = (n_sai - 1) * swl // 8 + 8
    d_sai = cp.zeros(sai_bytes + 16, dtype=cp.uint8)
    K.kernel("gg_pack_plain")(((n_sai + BLOCK - 1) // BLOCK,), (BLOCK,),
                              (cp.asarray(sai), np.uint64(n_sai), np.uint64(swl), d_sai))
    return d_sai, sai_bytes


def _bucket_edges(counts, cap: int) -> list:
    cum = np.cumsum(counts)
    edges = [0]
    while edges[-1] < counts.size:
        base = cum[edges[-1] - 1] if edges[-1] else 0
        nxt = int(np.searchsorted(cum, base + cap, side="right"))
        edges.append(min(max(nxt, edges[-1] + 1), counts.size))
    return edges


def _sa_chunks_sorted(G2, N2, D, lim):
    """With --genomeSuffixLengthMax: the sampled suffixes chunk by chunk, sorted by keys of 21 characters (n first)."""
    import cupy as cp

    nthreads = (N2 + D - 1) // D
    grid = ((nthreads + BLOCK - 1) // BLOCK,)
    bins = cp.zeros(1 << 24, dtype=cp.uint64)
    K.kernel("gg_scan")(grid, (BLOCK,), (G2, np.uint64(N2), np.uint64(D), np.int32(0), np.uint64(0), np.uint64(0),
                                         np.uint64(lim), bins, 0, 0))
    counts = bins.get()
    del bins
    yield int(counts.sum())
    cum = np.cumsum(counts)
    edges = _bucket_edges(counts, 200_000_000)
    counter = cp.zeros(1, dtype=cp.uint64)
    for b0, b1 in zip(edges[:-1], edges[1:], strict=True):
        m = int(cum[b1 - 1] - (cum[b0 - 1] if b0 else 0))
        if not m:
            continue
        counter[...] = 0
        pos = cp.empty(m, dtype=cp.uint64)
        K.kernel("gg_scan")(grid, (BLOCK,), (G2, np.uint64(N2), np.uint64(D), np.int32(1), np.uint64(b0),
                                             np.uint64(b1), np.uint64(lim), 0, counter, pos))
        yield _sort_chunk(G2, pos, lim)


def _suffix_array(G2, N2):
    """The order of every suffix starting with a base or N (prefix doubling): the 21 first characters sorted chunk by
    chunk, then the tied groups refined by the rank h further, h doubling. The spacers rank above all the suffixes,
    by position: two suffixes equal up to a spacer they share end up in the order of their positions."""
    import cupy as cp

    t_start = time.perf_counter()
    grid = ((N2 + BLOCK - 1) // BLOCK,)
    bins = cp.zeros(1 << 24, dtype=cp.uint64)
    K.kernel("gg_scan_all")(grid, (BLOCK,), (G2, np.uint64(N2), np.int32(0), np.uint64(0), np.uint64(0), bins, 0, 0))
    counts = bins.get()
    del bins
    M = int(counts.sum())
    SA = cp.empty(M, dtype=cp.uint64)
    rank = cp.empty(N2, dtype=cp.uint64)
    K.kernel("gg_rank_spacers")(grid, (BLOCK,), (G2, np.uint64(N2), np.uint64(M), rank))
    cum = np.cumsum(counts)
    edges = _bucket_edges(counts, 400_000_000)
    counter = cp.zeros(1, dtype=cp.uint64)
    groups = []  # the tied groups: (start, end) in SA, end exclusive
    g0 = 0
    for b0, b1 in zip(edges[:-1], edges[1:], strict=True):
        m = int(cum[b1 - 1] - (cum[b0 - 1] if b0 else 0))
        if not m:
            continue
        counter[...] = 0
        pos = cp.empty(m, dtype=cp.uint64)
        K.kernel("gg_scan_all")(grid, (BLOCK,), (G2, np.uint64(N2), np.int32(1), np.uint64(b0), np.uint64(b1), 0,
                                                 counter, pos))
        pos = cp.sort(pos)
        k = cp.empty(m, dtype=cp.uint64)
        f = cp.empty(m, dtype=cp.uint8)
        K.kernel("gg_keys")(((m + BLOCK - 1) // BLOCK,), (BLOCK,),
                            (G2, pos, np.uint64(m), np.uint64(0), np.uint64(1 << 62), k, f))
        o = cp.argsort(k, kind="stable")
        pos, k, f = pos[o], k[o], f[o]
        brk = cp.ones(m, dtype=cp.bool_)
        if m > 1:
            brk[1:] = (k[1:] != k[:-1]) | (f[:-1] == 1)
        del k, f, o
        _set_groups(SA, rank, pos, brk, g0, groups)
        g0 += m
        del pos, brk
    h = 21
    t0 = time.perf_counter()
    print(f"genomeGenerate: {M} suffixes sorted by 21 bases ({time.perf_counter() - t_start:.0f} s)", file=sys.stderr,
          flush=True)
    while groups:
        tied = sum(int((g[1] - g[0]).sum()) for g in groups)
        print(f"genomeGenerate: doubling h={h}, {tied} suffixes tied ({time.perf_counter() - t0:.0f} s)",
              file=sys.stderr, flush=True)
        nxt = []
        st = np.concatenate([g[0] for g in groups])
        en = np.concatenate([g[1] for g in groups])
        sizes = en - st
        cs = np.cumsum(sizes)
        cap = 300_000_000
        i = 0
        while i < st.size:
            j = int(np.searchsorted(cs, (cs[i - 1] if i else 0) + cap, side="right"))
            j = min(max(j, i + 1), st.size)
            _refine(SA, rank, st[i:j], sizes[i:j], h, N2, M, nxt)
            i = j
        groups = nxt
        h *= 2
    del rank
    return SA, M


def _set_groups(SA, rank, pos, brk, g0, groups) -> None:
    """Elements of one sorted range at SA[g0:]: their ranks (the index of their group's last element) and the groups
    of more than one."""
    import cupy as cp

    m = int(pos.size)
    SA[g0 : g0 + m] = pos
    cls = cp.cumsum(brk) - 1
    starts = cp.flatnonzero(brk)
    ends = cp.concatenate([starts[1:], cp.array([m], dtype=starts.dtype)])
    last = (ends - 1)[cls]
    K.kernel("gg_rank_set")(((m + BLOCK - 1) // BLOCK,), (BLOCK,),
                            (pos, (last + g0).astype(cp.uint64), np.uint64(m), rank))
    big = (ends - starts) > 1
    if bool(big.any()):
        groups.append(((starts[big] + g0).get().astype(np.int64), (ends[big] + g0).get().astype(np.int64)))


def _refine(SA, rank, st, sizes, h, N2, M, groups) -> None:
    """One batch of tied groups: sorted by the rank h further, their ranks updated in place, the groups still tied
    kept for the next round."""
    import cupy as cp

    d_st = cp.asarray(st)
    d_sz = cp.asarray(sizes)
    total = int(sizes.sum())
    gid = cp.repeat(cp.arange(st.size, dtype=cp.int64), d_sz)
    first = cp.cumsum(d_sz) - d_sz
    idx = d_st[gid] + (cp.arange(total, dtype=cp.int64) - first[gid])
    p = SA[idx]
    key = cp.empty(total, dtype=cp.uint64)
    K.kernel("gg_rank_at")(((total + BLOCK - 1) // BLOCK,), (BLOCK,),
                           (rank, p, np.uint64(total), np.uint64(h), np.uint64(N2), np.uint64(M), key))
    o = cp.argsort(key, kind="stable")
    o = o[cp.argsort(gid[o], kind="stable")]
    p, key, g = p[o], key[o], gid[o]
    SA[idx] = p
    brk = cp.ones(total, dtype=cp.bool_)
    if total > 1:
        brk[1:] = (g[1:] != g[:-1]) | (key[1:] != key[:-1])
    del key, o
    cls = cp.cumsum(brk) - 1
    starts = cp.flatnonzero(brk)
    ends = cp.concatenate([starts[1:], cp.array([total], dtype=starts.dtype)])
    last_idx = idx[(ends - 1)[cls]]  # the global index of each element's new group's last element
    K.kernel("gg_rank_set")(((total + BLOCK - 1) // BLOCK,), (BLOCK,),
                            (p, last_idx.astype(cp.uint64), np.uint64(total), rank))
    big = (ends - starts) > 1
    if bool(big.any()):
        gs, ge = idx[starts[big]], idx[ends[big] - 1] + 1
        groups.append((gs.get().astype(np.int64), ge.get().astype(np.int64)))


def _sa_chunks_filtered(G2, N2, D, SA, M):
    """The suffix array of STAR from the full order: the sampled suffixes (a base at p, (N2 - 1 - p) % D == 0), in
    order, chunk by chunk (their number first)."""
    import cupy as cp

    chunk = 400_000_000
    keeps = []
    n = 0
    for a in range(0, M, chunk):
        p = SA[a : a + chunk]
        keep = (G2[p] < 4) & (((N2 - 1) - p) % D == 0) if D > 1 else (G2[p] < 4)
        keeps.append(int(cp.count_nonzero(keep)))
        n += keeps[-1]
    yield n
    for a in range(0, M, chunk):
        p = SA[a : a + chunk]
        keep = (G2[p] < 4) & (((N2 - 1) - p) % D == 0) if D > 1 else (G2[p] < 4)
        yield p[keep]


def genome_generate(gdir, fasta, opt, command_line: str = "", sa_index_nbases: int = 14, chr_bin_bits: int = 18,
                    sparse_d: int = 1, suffix_max: int = -1, sjdb_overhang: int | None = None,
                    limit_sjdb_insert: int = 1000000, consensus: str = "-") -> None:
    """``--runMode genomeGenerate``: write STAR's index of the FASTA files into gdir (Genome, SA, SAindex,
    chromosome tables, and with ``opt.sjdbGTFfile`` or ``opt.sjdbFileChrStartEnd`` the junctions inserted), the same
    files as STAR 2.7.2a. The suffix array is sorted on the GPU."""
    import cupy as cp

    gdir = Path(gdir)
    gdir.mkdir(parents=True, exist_ok=True)
    annot = opt.sjdbGTFfile != "-" or opt.sjdbFileChrStartEnd[0] != "-"
    overhang = (sjdb_overhang if sjdb_overhang is not None else 100) if annot else 0
    names, starts, lengths, G = scan_fasta(fasta, chr_bin_bits)
    if consensus != "-":
        apply_consensus(consensus, names, starts, G)
    N = int(starts[-1])
    with open(gdir / "chrName.txt", "w") as a, open(gdir / "chrStart.txt", "w") as b, \
            open(gdir / "chrLength.txt", "w") as c, open(gdir / "chrNameLength.txt", "w") as d:
        for nm, s, ln in zip(names, starts, lengths, strict=False):
            a.write(f"{nm}\n")
            b.write(f"{s}\n")
            c.write(f"{ln}\n")
            d.write(f"{nm}\t{ln}\n")
        b.write(f"{N}\n")
    sjdb_length = overhang * 2 + 1 if overhang > 0 else 0
    gsb = max(32, int(math.floor(math.log(N + limit_sjdb_insert * sjdb_length) / math.log(2))) + 1)
    wl = gsb + 1
    # the doubled genome (the reverse complement after it), spacers after
    rc = G[::-1].copy()
    rc[rc < 4] = 3 - rc[rc < 4]
    N2 = 2 * N
    G2 = cp.full(N2 + 4096, SPACER, dtype=cp.uint8)
    G2[:N] = cp.asarray(G)
    G2[N:N2] = cp.asarray(rc)
    del rc
    lim = (suffix_max // 8) * 8 if suffix_max >= 0 else (1 << 62)
    D = sparse_d
    sa_full, M = _suffix_array(G2, N2) if suffix_max < 0 else (None, 0)
    sa_bytes = None
    nb = sa_index_nbases
    sai_start = [0]
    for i in range(1, nb + 1):
        sai_start.append(sai_start[-1] + (1 << (2 * i)))
    # SAindex state per level: recorded (prefix, isa) pairs, N marks, the last valid prefix, whether the level is live
    rec_pref = [[] for _ in range(nb)]
    rec_isa = [[] for _ in range(nb)]
    nmark = [[] for _ in range(nb)]
    last_valid = [None] * nb
    live = [None] * nb
    chunks = _sa_chunks_sorted(G2, N2, D, lim) if sa_full is None else _sa_chunks_filtered(G2, N2, D, sa_full, M)
    n_sa = next(chunks)
    sa_bytes = (n_sa - 1) * wl // 8 + 8
    sa = np.zeros(sa_bytes + 16, dtype=np.uint8)
    isa0 = 0
    for pos in chunks:
        m = int(pos.size)
        if not m:
            continue
        # the SA entries [isa0, isa0 + m)
        bit0 = isa0 * wl
        out = cp.zeros((m * wl) // 8 + 24, dtype=cp.uint8)
        K.kernel("gg_pack")(((m + BLOCK - 1) // BLOCK,), (BLOCK,),
                            (pos, np.uint64(m), np.uint64(N), np.uint64(gsb), np.uint64(wl), np.uint64(bit0 & 7), out))
        ob = out.get()
        B = bit0 >> 3
        k = min(ob.size, sa.size - B)
        sa[B : B + k] |= ob[:k]
        del out
        _sai_chunk(G2, pos, isa0, nb, rec_pref, rec_isa, nmark, last_valid, live)
        isa0 += m
        del pos
    del sa_full
    d_sai, sai_bytes = sai_pack(rec_pref, rec_isa, nmark, nb, gsb, sai_start)
    (gdir / "Genome").write_bytes(G.tobytes())
    (gdir / "SA").write_bytes(sa[:sa_bytes].tobytes())
    with open(gdir / "SAindex", "wb") as f:
        f.write(np.array([nb], dtype=np.uint64).tobytes())
        f.write(np.array(sai_start, dtype=np.uint64).tobytes())
        f.write(d_sai[:sai_bytes].get().tobytes())
    del G2, sa, d_sai, G, rec_pref, rec_isa, nmark
    cp.get_default_memory_pool().free_all_blocks()
    _write_parameters(gdir, opt, fasta, command_line, gsb, nb, chr_bin_bits, sparse_d, overhang, [N, sa_bytes])
    if annot:
        _insert(gdir, opt, overhang, command_line, gsb, nb, chr_bin_bits, sparse_d, fasta)


def _write_parameters(gdir, opt, fasta, command_line, gsb, nb, bin_bits, d, overhang, sizes):
    lines = [f"### {command_line}", f"### GstrandBit {gsb}", "versionGenome\t2.7.1a",
             "genomeFastaFiles\t" + "".join(f"{x} " for x in fasta), f"genomeSAindexNbases\t{nb}",
             f"genomeChrBinNbits\t{bin_bits}", f"genomeSAsparseD\t{d}", f"sjdbOverhang\t{overhang}",
             "sjdbFileChrStartEnd\t" + "".join(f"{x} " for x in opt.sjdbFileChrStartEnd),
             f"sjdbGTFfile\t{opt.sjdbGTFfile}", f"sjdbGTFchrPrefix\t{opt.sjdbGTFchrPrefix}",
             f"sjdbGTFfeatureExon\t{opt.sjdbGTFfeatureExon}",
             f"sjdbGTFtagExonParentTranscript\t{opt.sjdbGTFtagExonParentTranscript}",
             f"sjdbGTFtagExonParentGene\t{opt.sjdbGTFtagExonParentGene}", f"sjdbInsertSave\t{opt.sjdbInsertSave}",
             "genomeFileSizes\t" + " ".join(str(x) for x in sizes)]
    (Path(gdir) / "genomeParameters.txt").write_text("\n".join(lines) + "\n")


def _insert(gdir, opt, overhang, command_line, gsb, nb, bin_bits, d, fasta) -> None:
    """sjdbInsertJunctions into the new genome: its files rewritten with the junctions."""
    from .genome import Genome
    from .gtf import load_gtf, load_junction_files
    from .insert import insert_junctions

    g = Genome.load(gdir)
    loci = {"chr": [], "start": [], "end": [], "str": [], "priority": []}
    if opt.sjdbFileChrStartEnd[0] != "-":
        f = load_junction_files(opt.sjdbFileChrStartEnd, 10)
        loci = {k: loci[k] + f[k] for k in loci}
    if opt.sjdbGTFfile != "-":
        f = load_gtf(opt.sjdbGTFfile, g.host_view(), Path(gdir), opt, 20)
        loci = {k: loci[k] + f[k] for k in loci}
    from .align import prepare

    prepare(g, opt, stage=0)
    insert_junctions(g, loci, overhang, Path(gdir), save_all=True)
    sizes = [(Path(gdir) / "Genome").stat().st_size, (Path(gdir) / "SA").stat().st_size]  # nGenome, SA.lengthByte
    _write_parameters(gdir, opt, fasta, command_line, gsb, nb, bin_bits, d, overhang, sizes)
