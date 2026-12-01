"""The stages of STAR's ReadAlign::oneRead on a batch of reads, on the GPU: seeds, windows, stitching, selection."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from types import SimpleNamespace

import numpy as np

from . import _kernels as K
from .genome import Genome
from .options import StarOptions

BLOCK = 128
DEBUG: dict = {}  # custar.align.DEBUG["nodes"] = a cupy uint64 array: the DFS steps of each stitching job
PC_CAP = 32  # pieces per read in the first pass (STAR's seedPerReadNmax in the second)
TR_CAPS = (2, 16)  # transcripts per window in the first passes, then alignTranscriptsPerWindowNmax
SERIAL_BUDGET = 4096  # DFS steps a window gets on one thread; past them its subtrees become jobs (stitch_subtrees)
HEAVY_DEPTH = 8  # a heavy window's first subtrees: the decisions on its first aligns
SUB_BUDGET = 512  # DFS steps per subtree job; past them it stops, and the branches it left become jobs
SUB_POOL = 32  # leaves a subtree job keeps; with a full pool it stops as with no budget left
SUB_SLICE = 1 << 20  # subtree jobs per launch

# sizes of the device structs, checked against the kernels in tests (test_struct_sizes)
PIECE_BYTES = 32
SEEDOUT_BYTES = 56
WINC_BYTES = 24
WINA_BYTES = 32
WINSTATE_BYTES = 16
WINJOB_BYTES = 16
WINOUT_BYTES = 24


def _grid(n: int) -> tuple:
    return ((n + BLOCK - 1) // BLOCK,)


def _scan(counts):
    """Exclusive prefix sum with the total appended (offsets of n + 1 values)."""
    import cupy as cp

    out = cp.zeros(counts.shape[0] + 1, dtype=cp.uint64)
    cp.cumsum(counts.astype(cp.uint64), out=out[1:])
    return out


@dataclass
class Reads:
    """Read1[0], Read1[1], Read1[2] of every read of a batch, and their lengths."""

    R0: object
    R1: object
    R2: object
    roff: object
    Lread: object
    rlen0: object
    rlen1: object
    mm: object = None  # the length for outFilterMismatchNoverReadLmax: rlen0 + rlen1, the pair's for merged mates
    clip5: object = None  # --clipAdapterType CellRanger4: the bases clipped at the 5' end of each read (cupy uint32)

    def __len__(self) -> int:
        return int(self.Lread.shape[0])


# STAR >= 2.7.9a re-reads the reads BySJout holds from its own FASTQ file, whose third line is a plain '+': the byte
# ClipMate takes as the 5' clip of CellRanger4 (clippedInfo, written there by clipChunk for the input reads)
CR4_HELD_CLIP = ord("+")


def build_reads(codes, offsets, lengths, paired: bool, noclip: bool = False, cr4_tso=None, seqs=None,
                cr4_held: bool = False) -> Reads:
    """The read arrays of a batch. cr4_tso: the codes of the 5' adapter of --clipAdapterType CellRanger4 (single
    reads), found in ``seqs`` (the bases as in the files)."""
    import cupy as cp

    n = int(lengths.shape[0]) // (2 if paired else 1)
    lens = lengths.astype(cp.int64)
    L = lens[0::2] + lens[1::2] + 1 if paired else lens
    roff = _scan(L + 16)
    total = int(roff[-1])
    R0 = cp.empty(total + 64, dtype=cp.uint8)
    R1 = cp.empty(total + 64, dtype=cp.uint8)
    R2 = cp.empty(total + 64, dtype=cp.uint8)
    Lread = cp.empty(n, dtype=cp.uint32)
    rlen0 = cp.empty(n, dtype=cp.uint32)
    rlen1 = cp.empty(n, dtype=cp.uint32)
    mm = cp.empty(n, dtype=cp.uint32)
    cr4 = clip5 = 0
    if cr4_tso is not None:
        if paired:
            raise ValueError("--clipAdapterType CellRanger4: single reads only")
        if cr4_held:  # (the second stage of BySJout)
            cr4 = cp.full(n, CR4_HELD_CLIP, dtype=cp.uint8)
        else:
            cr4 = cp.empty(n, dtype=cp.uint8)
            q = cp.asarray(np.asarray(cr4_tso, dtype=np.uint8))
            K.kernel("cr4_tso")(_grid(n), (BLOCK,), (np.int32(n), seqs, offsets.astype(cp.int64),
                                                      lengths.astype(cp.int32), q, np.int32(q.size), cr4))
        clip5 = cp.empty(n, dtype=cp.uint32)
    K.kernel("build_reads")(
        _grid(n), (BLOCK,),
        (codes, offsets.astype(cp.int64), lengths.astype(cp.int32), np.int32(paired), np.int32(n), roff, R0, R1, R2,
         Lread, rlen0, rlen1, mm, np.int32(noclip), cr4, clip5),
    )
    return Reads(R0, R1, R2, roff, Lread, rlen0, rlen1, mm, clip5=clip5 if cr4_tso is not None else None)


@dataclass
class Aligned:
    """The per-read results of a batch and the buffers they point into."""

    reads: Reads
    res: object  # ReadRes records (bytes)
    slots: object  # Slots
    jobs: object
    tr_bytes: int
    res_bytes: int
    chim: object = None  # chimeric reads: (read indices, ChimRec records) (cupy)


def seed(reads: Reads, opt: StarOptions):
    """seed_reads, then again with room for seedPerReadNmax pieces for the reads that had more than PC_CAP."""
    import cupy as cp

    n = len(reads)
    caps = cp.full(n, PC_CAP, dtype=cp.uint64)
    pcoff = _scan(caps)
    PC = cp.empty(int(pcoff[-1]) * PIECE_BYTES, dtype=cp.uint8)
    seeds = cp.empty(n * SEEDOUT_BYTES, dtype=cp.uint8)
    K.kernel("seed_reads")(
        _grid(n), (BLOCK,), (reads.R0, reads.R1, reads.roff, reads.Lread, 0, np.int32(n), PC, pcoff, seeds)
    )
    so = seeds.view(cp.uint32).reshape(n, SEEDOUT_BYTES // 4)
    over = cp.flatnonzero(so[:, 11] != 0).astype(cp.uint32)  # SeedOut.overflow
    if over.size:
        caps[over] = opt.seedPerReadNmax
        pcoff2 = _scan(caps)
        PC2 = cp.empty(int(pcoff2[-1]) * PIECE_BYTES, dtype=cp.uint8)
        # keep the pieces of the reads that fit
        _copy_rows(PC, pcoff, PC2, pcoff2, PIECE_BYTES)
        K.kernel("seed_reads")(
            _grid(int(over.size)), (BLOCK,),
            (reads.R0, reads.R1, reads.roff, reads.Lread, over, np.int32(over.size), PC2, pcoff2, seeds),
        )
        PC, pcoff = PC2, pcoff2
        so = seeds.view(cp.uint32).reshape(n, SEEDOUT_BYTES // 4)
        if int(cp.count_nonzero(so[over, 11])):
            raise RuntimeError("EXITING because of FATAL error: too many pieces pere read (seedPerReadNmax)")
    return PC, pcoff, seeds


def _copy_rows(src, srcoff, dst, dstoff, itemsize: int) -> None:
    """Copy the rows of each read from one offset layout to another (the shorter of the two lengths)."""
    import cupy as cp

    n = int(srcoff.shape[0]) - 1
    lens = cp.minimum(srcoff[1:] - srcoff[:-1], dstoff[1:] - dstoff[:-1])
    total = int(lens.sum())
    if total == 0:
        return
    rid = cp.repeat(cp.arange(n, dtype=cp.int64), lens.astype(cp.int64))
    start = cp.cumsum(lens) - lens
    k = cp.arange(total, dtype=cp.uint64) - start[rid]
    s = (srcoff[:-1][rid] + k).astype(cp.int64)
    d = (dstoff[:-1][rid] + k).astype(cp.int64)
    sv = src.reshape(-1, itemsize)
    dv = dst.reshape(-1, itemsize)
    dv[d] = sv[s]


WC_CAP = 64  # windows per read in the first pass (the bound from the anchors in the second)
WA_CAP = 8  # aligns per window in the first pass (seedPerWindowNmax in the second)


def windows(reads: Reads, PC, pcoff, seeds, g: Genome, opt: StarOptions):
    """create_windows, then assign_aligns. Both start with little room per read, and run again on the reads that
    need more: windows up to a bound from the anchor loci, aligns up to seedPerWindowNmax per window."""
    import cupy as cp

    n = len(reads)
    so = seeds.view(cp.uint64).reshape(n, SEEDOUT_BYTES // 8)
    loci = so[:, 6]  # SeedOut.anchorLoci
    bound = cp.minimum(loci * (2 if g.sjdbN > 0 else 1), opt.alignWindowsPerReadNmax)
    cap = cp.minimum(bound, WC_CAP)
    wcoff = _scan(cap)
    WC = cp.empty(max(int(wcoff[-1]), 1) * WINC_BYTES, dtype=cp.uint8)
    nW = cp.zeros(n, dtype=cp.uint32)
    over = cp.zeros(n, dtype=cp.uint32)
    create = K.kernel("create_windows")
    create(_grid(n), (BLOCK,), (PC, pcoff, seeds, reads.Lread, 0, np.int32(n), WC, wcoff, nW, over))
    if int((over == 2).sum()):
        raise RuntimeError("alignWindowsPerReadNmax reached: not supported yet")
    rows = cp.flatnonzero(over == 1).astype(cp.uint32)
    if rows.size:
        cap[rows] = bound[rows]
        wcoff2 = _scan(cap)
        WC2 = cp.empty(int(wcoff2[-1]) * WINC_BYTES, dtype=cp.uint8)
        _copy_rows(WC, wcoff, WC2, wcoff2, WINC_BYTES)
        WC, wcoff = WC2, wcoff2
        # (a warp per read: these reads have up to alignWindowsPerReadNmax windows, each align scans them)
        K.kernel("create_windows_warp")(_grid(int(rows.size) * 32), (BLOCK,),
                                        (PC, pcoff, seeds, reads.Lread, rows, np.int32(rows.size), WC, wcoff, nW,
                                         over))
    waoff = _scan(nW)
    nwin = int(waoff[-1])
    wacap = cp.full(n, WA_CAP, dtype=cp.uint32)
    read_of_win = cp.repeat(cp.arange(n, dtype=cp.int64), nW.astype(cp.int64))

    def positions():
        per_win = wacap[read_of_win].astype(cp.uint64)
        return _scan(per_win)

    wapos = positions()
    WA = cp.empty(max(int(wapos[-1]), 1) * WINA_BYTES, dtype=cp.uint8)
    WS = cp.empty(max(nwin, 1) * WINSTATE_BYTES, dtype=cp.uint8)
    nW2 = nW.copy()
    wsorted = _sorted_windows(WC, wcoff, nW, read_of_win, waoff)
    assign = K.kernel("assign_aligns_warp")
    over = cp.zeros(n, dtype=cp.uint32)
    wgrid = ((n * 32 + BLOCK - 1) // BLOCK,)
    assign(wgrid, (BLOCK,),
           (PC, pcoff, seeds, reads.Lread, 0, np.int32(n), WC, wcoff, nW2, waoff, WA, WS, wapos, wacap, over, wsorted))
    rows = cp.flatnonzero(over).astype(cp.uint32)
    if rows.size:
        wacap[rows] = opt.seedPerWindowNmax
        wapos2 = positions()
        WA2 = cp.empty(int(wapos2[-1]) * WINA_BYTES, dtype=cp.uint8)
        _copy_rows(WA, wapos, WA2, wapos2, WINA_BYTES)
        WA, wapos = WA2, wapos2
        nW2[rows] = nW[rows]
        assign(((int(rows.size) * 32 + BLOCK - 1) // BLOCK,), (BLOCK,),
               (PC, pcoff, seeds, reads.Lread, rows, np.int32(rows.size), WC, wcoff, nW2, waoff, WA, WS, wapos,
                wacap, over, wsorted))
    # WC of window w at the window's own index: compact from wcoff to waoff
    WCw = cp.empty(max(nwin, 1) * WINC_BYTES, dtype=cp.uint8)
    _copy_rows(WC, wcoff, WCw, waoff, WINC_BYTES)
    return WCw, waoff, nW, nW2, WA, WS, wapos


def _sorted_windows(WC, wcoff, nW, read_of_win, waoff):
    """For each read, its window indices sorted by (Str, gStart), the dead windows last within their strand."""
    import cupy as cp

    nwin = int(read_of_win.size)
    if nwin == 0:
        return cp.zeros(1, dtype=cp.uint32)
    local = cp.arange(nwin, dtype=cp.int64) - waoff[:-1].astype(cp.int64)[read_of_win]
    rows = (wcoff[:-1].astype(cp.int64)[read_of_win] + local) * WINC_BYTES
    wc = WC.view(cp.uint64)
    g_start = wc[rows // 8]
    g_end = wc[rows // 8 + 1]
    strand = WC.view(cp.uint32)[rows // 4 + 5]
    key = cp.where(g_start > g_end, cp.uint64(0xFFFFFFFFFFFFFFFF), g_start)
    order = cp.lexsort(cp.stack([key, strand.astype(cp.uint64), read_of_win.astype(cp.uint64)]))
    return local[order].astype(cp.uint32)


def stitch(reads: Reads, WC, waoff, nW, nW2, WA, WS, wapos, opt: StarOptions, read_range=None, compact=True,
           arena=None):
    """stitch_windows on every window with aligns (of the reads in read_range = (a, b) when given); windows over
    TR_CAP transcripts run again with room for alignTranscriptsPerWindowNmax; windows of pairs that recorded a
    transcript through maxScoreMate run again with the maxScoreMate of the windows before them. With compact, the
    transcripts are then packed (_compact): less memory to hold, but a copy of them while packing. arena: a buffer for
    the first room for transcripts (used if large enough; free again once packed)."""
    import cupy as cp

    n = len(reads)
    nwin = int(waoff[-1])
    ws = WS.view(cp.uint32).reshape(-1, WINSTATE_BYTES // 4)[:nwin]
    # windows of reads that kept their windows (nW2 > 0), with aligns
    read_of_win = cp.repeat(cp.arange(n, dtype=cp.uint32), nW.astype(cp.int64))
    live = (ws[:, 0] > 0) & (nW2[read_of_win] > 0)
    if read_range is not None:
        live &= (read_of_win >= read_range[0]) & (read_of_win < read_range[1])
    wins = cp.flatnonzero(live).astype(cp.uint32)
    nj = int(wins.size)
    win_job = cp.full(max(nwin, 1), -1, dtype=cp.int32)
    win_job[wins] = cp.arange(nj, dtype=cp.int32)
    jobs = cp.zeros((max(nj, 1), WINJOB_BYTES // 4), dtype=cp.uint32)
    jobs[:nj, 0] = read_of_win[wins]
    jobs[:nj, 1] = wins
    sizes = struct_sizes()
    tr_bytes = sizes["Tr"]
    FRAME_BYTES, LIGHT_WA = sizes["Frame2"], sizes["LIGHT_WA"]  # (stitch.cu)
    nwa = ws[wins.astype(cp.int64), 0] if nj else cp.zeros(0, dtype=cp.uint32)
    # transcripts per window in the first pass, from its aligns: few aligns, few transcripts
    caps = cp.where(nwa <= 4, TR_CAPS[0], cp.where(nwa <= 12, TR_CAPS[1], opt.alignTranscriptsPerWindowNmax))
    caps = cp.minimum(caps, opt.alignTranscriptsPerWindowNmax).astype(cp.uint32)
    paired = nj > 0 and int(reads.rlen1.max()) > 0
    if paired:
        # maxScoreMate before a read's first window is 0; the others are known after this pass
        first = cp.ones(nj, dtype=cp.bool_)
        first[1:] = jobs[1:nj, 0] != jobs[: nj - 1, 0]
        jobs[:nj, 2] = cp.where(first, 0, 0x7FFFFFFF).astype(cp.uint32)
        jobs[:nj, 3] = jobs[:nj, 2]
    slots, slotptr, idxptr = _slot_buffers(caps, tr_bytes, arena)
    buffers = [slots]
    outs = cp.zeros((max(nj, 1), WINOUT_BYTES // 4), dtype=cp.uint32)
    common = (WC, WA, WS, reads.R0, reads.R2, reads.roff, reads.Lread, reads.rlen0, reads.rlen1, reads.mm)

    def scratch(rows):
        """Global room for the aligns and the DFS stack of each row's window (padding rows -1: none), and offsets."""
        valid = rows != cp.uint32(0xFFFFFFFF)
        na = cp.where(valid, nwa[cp.where(valid, rows, 0).astype(cp.int64)], 0).astype(cp.int64)
        size = cp.where(valid, na * WINA_BYTES + (na + 1) * FRAME_BYTES, 0)
        off = (cp.cumsum(size) - size).astype(cp.uint64)
        return cp.empty(max(int(size.sum()), 8), dtype=cp.uint8), off

    def serial(rows):
        # A warp runs its threads' different paths one after the other: deal the windows out by their aligns
        # (rank k to warp k mod nwarps), so that each warp holds at most one of the heaviest. The windows of at most
        # LIGHT_WA aligns run with their state in local memory, the others with it in global memory.
        light = nwa[rows] <= LIGHT_WA
        for part, deep in ((rows[light], False), (rows[~light], True)):
            if not part.size:
                continue
            dealt = deal(part, nwa[part])
            args = (jobs, dealt, np.int32(dealt.size), *common, slotptr, idxptr, caps, outs, wapos,
                    DEBUG.get("nodes", 0), np.uint64(SERIAL_BUDGET))
            if deep:
                scr, off = scratch(dealt)
                K.kernel("stitch_windows_deep")(_grid(int(dealt.size)), (BLOCK,), (*args, scr, off))
                del scr, off
            else:
                K.kernel("stitch_windows")(_grid(int(dealt.size)), (BLOCK,), args)

    def deal(order, key):
        """order dealt over warps by key, largest first: rank k to warp k mod nwarps (padding rows -1)."""
        order = order[cp.argsort(-key.astype(cp.int64), kind="stable")].astype(cp.uint32)
        m = int(order.size)
        nw = (m + 31) // 32
        dealt = cp.full(nw * 32, 0xFFFFFFFF, dtype=cp.uint32)
        k = cp.arange(m, dtype=cp.int64)
        dealt[(k % nw) * 32 + k // nw] = order
        return dealt

    heavy_states = []  # per heavy_run: the commit arguments of its windows, and the leaf pools they point to

    def commit(state, rows):
        r = rows.astype(cp.uint32)
        scr, off = scratch(r)
        K.kernel("commit_heavy")(_grid(int(r.size)), (BLOCK,),
                                 (jobs, r, np.int32(r.size), *common, slotptr, idxptr, caps, outs, wapos,
                                  *state["args"], scr, off))

    def heavy_run(rows):
        """The windows over the budget: their subtrees as jobs (split again while a job runs out of budget), then
        the commit of each window. The leaves stay for later commits (overflow, maxScoreMate)."""
        r = rows.astype(cp.int64)
        m = int(r.size)
        # first subtrees: the decisions on the first min(nA, HEAVY_DEPTH) aligns
        jj, dd, kk = _children(r, cp.zeros(m, dtype=cp.int64), cp.zeros(m, dtype=cp.uint64), nwa)
        final_j, final_k, final_d, final_ptr, final_cnt, keep = [], [], [], [], [], []
        while jj.size:
            if DEBUG.get("sub"):
                DEBUG["sub"].append(int(jj.size))
            nxt = []
            for a, b in _sub_slices(nwa[jj], FRAME_BYTES):  # at most SUB_SLICE jobs, and the stitching budget
                sj, sd, sk = jj[a:b], dd[a:b], kk[a:b]
                ns = int(sj.size)
                sub = cp.empty((ns, 4), dtype=cp.uint32)
                sub[:, 0] = sj.astype(cp.uint32)
                sub[:, 1] = sd.astype(cp.uint32)
                sub[:, 2:4] = sk.reshape(-1, 1).view(cp.uint32)
                pool = cp.empty(ns * SUB_POOL * 16, dtype=cp.uint8)
                cnt = cp.zeros(ns, dtype=cp.uint32)
                fl = cp.zeros(ns, dtype=cp.uint32)
                front = cp.empty(ns * 52 * 16, dtype=cp.uint8)
                nfront = cp.zeros(ns, dtype=cp.uint32)
                scr, soff = scratch(sj.astype(cp.uint32))
                K.kernel("stitch_subtrees")(_grid(ns), (BLOCK,),
                                            (jobs, cp.arange(ns, dtype=cp.uint32), np.int32(ns), sub, *common, wapos,
                                             pool, np.uint64(SUB_BUDGET), np.uint64(SUB_POOL), cnt, fl, front,
                                             nfront, scr, soff))
                del scr, soff
                # the leaves of every job (the ones stopped too: theirs come first in their subtree), compacted
                c = cnt.astype(cp.int64)
                off = cp.cumsum(c) - c
                total = int(c.sum())
                packed = cp.empty(max(total, 1) * 16, dtype=cp.uint8)
                if total:
                    who = cp.repeat(cp.arange(ns, dtype=cp.int64), c)
                    q = cp.arange(total, dtype=cp.int64) - off[who]
                    packed.reshape(-1, 16)[:total] = pool.reshape(-1, 16)[who * SUB_POOL + q]
                del pool
                final_j.append(sj)
                final_k.append(sk)
                final_d.append(sd)
                final_ptr.append(cp.uint64(packed.data.ptr) + off.astype(cp.uint64) * cp.uint64(16))
                final_cnt.append(cnt)
                keep.append(packed)
                # the branches the stopped jobs left
                nf = nfront.astype(cp.int64)
                if int(nf.sum()):
                    fo = cp.cumsum(nf) - nf
                    who = cp.repeat(cp.arange(ns, dtype=cp.int64), nf)
                    q = cp.arange(int(nf.sum()), dtype=cp.int64) - fo[who]
                    fr = front.reshape(ns * 52, 4 * 4).view(cp.uint32).reshape(ns * 52, 4)[who * 52 + q]
                    nxt.append((fr[:, 0].astype(cp.int64), fr[:, 1].astype(cp.int64),
                                fr[:, 2:4].copy().view(cp.uint64).reshape(-1)))
            if nxt:
                jj = cp.concatenate([x[0] for x in nxt])
                dd = cp.concatenate([x[1] for x in nxt])
                kk = cp.concatenate([x[2] for x in nxt])
            else:
                jj = cp.zeros(0, dtype=cp.int64)
        fj = cp.concatenate(final_j)
        fk = cp.concatenate(final_k)
        fd = cp.concatenate(final_d)
        fptr = cp.concatenate(final_ptr)
        fcnt = cp.concatenate(final_cnt)
        # STAR's order: by window, then the decisions (a stopped job before the branches it left: same or larger key,
        # larger depth)
        order = cp.lexsort(cp.stack([fd.astype(cp.uint64), fk, fj.astype(cp.uint64)])).astype(cp.uint32)
        sj = fj[order]
        sub0 = cp.zeros(max(nj, 1), dtype=cp.uint32)
        nsub = cp.zeros(max(nj, 1), dtype=cp.uint32)
        starts = cp.searchsorted(sj, r)
        ends = cp.searchsorted(sj, r, side="right")
        sub0[r] = starts.astype(cp.uint32)
        nsub[r] = (ends - starts).astype(cp.uint32)
        state = {"args": (sub0, nsub, order, fptr, fcnt), "keep": keep, "rows": r}
        heavy_states.append(state)
        state_of[r] = len(heavy_states) - 1
        commit(state, r)

    heavy = cp.zeros(max(nj, 1), dtype=cp.bool_)
    state_of = cp.full(max(nj, 1), -1, dtype=cp.int64)
    if nj:
        serial(cp.arange(nj, dtype=cp.uint32))
    mate_fixed = not paired
    for _ in range(16):
        flags = outs[:nj, 1]
        pending = cp.flatnonzero(flags & (1 | 4)).astype(cp.uint32)
        heavy[cp.flatnonzero(flags & 4)] = True
        over = cp.flatnonzero(flags & 1).astype(cp.uint32)
        if over.size:
            # the next capacity for the windows that overflowed, in buffers of their own
            nxt = cp.full(over.size, opt.alignTranscriptsPerWindowNmax, dtype=cp.uint32)
            for c in reversed(TR_CAPS[1:]):
                nxt = cp.where(caps[over] < c, cp.uint32(c), nxt)
            caps[over] = cp.minimum(nxt, opt.alignTranscriptsPerWindowNmax)
            buf, p_tr, p_idx = _slot_buffers(caps[over], tr_bytes)
            buffers.append(buf)
            slotptr[over] = p_tr
            idxptr[over] = p_idx
        mate = cp.zeros(0, cp.uint32)
        if not pending.size and not mate_fixed:
            # every window is done: the exact maxScoreMate of each, then the windows whose transcripts depend on it
            unknown = jobs[:nj, 2] == 0x7FFFFFFF
            job_start = cp.searchsorted(jobs[:nj, 0], cp.arange(n + 1, dtype=cp.uint32)).astype(cp.uint64)
            K.kernel("mate_prefix")(_grid(n), (BLOCK,), (job_start, np.int32(n), outs, jobs))
            need = outs[:nj, 4:6].view(cp.int32)
            m_in = jobs[:nj, 2:4].view(cp.int32)
            mate = cp.flatnonzero(unknown & cp.any(need >= m_in, axis=1)).astype(cp.uint32)
            mate_fixed = True
        rows = cp.unique(cp.concatenate([pending, mate])).astype(cp.uint32)
        if not rows.size:
            break
        hv = heavy[rows]
        st = state_of[rows]
        if int((~hv).sum()):
            serial(rows[~hv])
        again = hv & (st >= 0)  # their leaves are there: commit them again
        for i in cp.unique(st[again]).get().tolist():
            commit(heavy_states[i], rows[again & (st == i)])
        new = hv & (st < 0)
        if int(new.sum()):
            heavy_run(rows[new])
    else:
        raise RuntimeError("stitching did not settle")
    heavy_states.clear()  # (the leaves of the heavy windows, all committed)
    if not compact:
        return jobs, win_job, outs, Slots(buffers, slotptr, idxptr, caps)
    slots = _compact(nj, outs, slotptr, idxptr, tr_bytes)
    buffers.clear()  # (the room for transcripts, now packed)
    return jobs, win_job, outs, slots


def _compact(nj: int, outs, slotptr, idxptr, tr_bytes: int) -> Slots:
    """The transcripts of the jobs packed in their order (the room for the most a window could take given back);
    their order indices become 0, 1, ..."""
    import cupy as cp

    ntr = outs[:nj, 0].astype(cp.int64)
    off = cp.cumsum(ntr) - ntr
    total = int(ntr.sum()) if nj else 0
    tr_part = total * tr_bytes
    buf = cp.empty(max(tr_part + 4 * total, 8), dtype=cp.uint8)
    if total:
        tjob = cp.repeat(cp.arange(nj, dtype=cp.uint32), ntr)
        K.kernel("compact_slots")(_grid(total), (BLOCK,), (np.int64(total), tjob, off.astype(cp.uint64), slotptr,
                                                          idxptr, np.uint64(tr_bytes), buf, np.uint64(tr_part)))
    base = buf.data.ptr
    sp = cp.zeros(max(nj, 1), dtype=cp.uint64)
    ip = cp.zeros(max(nj, 1), dtype=cp.uint64)
    sp[:nj] = cp.uint64(base) + off.astype(cp.uint64) * cp.uint64(tr_bytes)
    ip[:nj] = cp.uint64(base + tr_part) + off.astype(cp.uint64) * cp.uint64(4)
    return Slots([buf], sp, ip, ntr.astype(cp.uint32))


STITCH_CHUNK_BYTES = None  # room for transcripts reserved at once in stitching (then packed); None: from free memory
STITCH_FREE_SHARE = 0.25  # of the GPU's free memory, when STITCH_CHUNK_BYTES is None


class StitchTooBig(MemoryError):
    """The transcripts of a group will not fit in GPU memory once packed (projected from its first chunks)."""


def _gpu_free(release: bool = False) -> int:
    """The free GPU memory, within the pool's limit if any. release: the pool's free blocks are given back first and
    not counted; the pieces of the pool left free between live arrays do not hold a large buffer, so counting them
    overstates what a new buffer can get (without release they count: the buffers are already there, or small)."""
    import cupy as cp

    pool = cp.get_default_memory_pool()
    if release:
        pool.free_all_blocks()
        free, held = cp.cuda.runtime.memGetInfo()[0], pool.total_bytes()
    else:
        free, held = cp.cuda.runtime.memGetInfo()[0] + pool.free_bytes(), pool.used_bytes()
    if pool.get_limit():  # (a pool capped below the GPU)
        free = min(free, pool.get_limit() - held)
    return max(free, 0)


def _stitch_budget(release: bool = False, own: int = 0) -> int:
    """A share of the free GPU memory (_gpu_free), with the own bytes the caller holds and can reuse. No floor: what
    is not there is not there (the chunks and the launches take one read or job at least; past that, the group is
    split)."""
    if STITCH_CHUNK_BYTES is not None:
        return STITCH_CHUNK_BYTES
    return int((_gpu_free(release) + own) * STITCH_FREE_SHARE)


def _room_per_read(reads: Reads, waoff, nW, nW2, WS, opt: StarOptions):
    """On the host, the cumulative bytes of the first room for transcripts (and their order indices) of the reads:
    stitch()'s first capacities of their windows."""
    import cupy as cp

    n = len(reads)
    nwin = int(waoff[-1])
    if not n:
        return np.zeros(0, np.int64)
    ws = WS.view(cp.uint32).reshape(-1, WINSTATE_BYTES // 4)[:nwin]
    read_of_win = cp.repeat(cp.arange(n, dtype=cp.uint32), nW.astype(cp.int64))
    live = (ws[:, 0] > 0) & (nW2[read_of_win] > 0)
    nwa = ws[:, 0].astype(cp.int64)
    cap = cp.where(nwa <= 4, TR_CAPS[0], cp.where(nwa <= 12, TR_CAPS[1], opt.alignTranscriptsPerWindowNmax))
    room = cp.where(live, cp.minimum(cap, opt.alignTranscriptsPerWindowNmax), 0) * (_tr_bytes() + 4)
    per_read = cp.zeros(n, dtype=cp.int64)
    if nwin:
        cp.add.at(per_read, read_of_win.astype(cp.int64), room)
    return cp.cumsum(per_read).get()


def stitch_chunked(reads: Reads, WC, waoff, nW, nW2, WA, WS, wapos, opt: StarOptions):
    """stitch() on chunks of reads (all the windows of a read in one) that each reserve at most the stitching budget of
    room for transcripts (a share of the free GPU memory), their packed transcripts put together: the same result,
    the GPU memory of the room for one chunk only. Each chunk repeats stitching's rounds, so a group that fits is
    one chunk. The chunks' first room is one buffer, allocated once: allocated again for each chunk, it would have to
    fit between the packed transcripts of the chunks before it. The budget is read again before each chunk (the
    packed transcripts take the free memory up): the chunks get smaller, and the buffer too once it is more than
    twice what the budget allows."""
    import cupy as cp

    n = len(reads)
    nwin = int(waoff[-1])
    cum = _room_per_read(reads, waoff, nW, nW2, WS, opt)
    budget = _stitch_budget(release=True)
    if not n or cum[-1] <= budget:  # one chunk: nothing to gain from packing
        return stitch(reads, WC, waoff, nW, nW2, WA, WS, wapos, opt, compact=False)

    def end(a, room):
        z = int(np.searchsorted(cum, (cum[a - 1] if a else 0) + room, side="right"))
        return min(max(z, a + 1), n)

    edges = [0]  # (the chunks at this budget: the buffer for the largest)
    while edges[-1] < n:
        edges.append(end(edges[-1], budget))
    ends = cum[np.array(edges[1:]) - 1]
    arena = cp.empty(max(int(np.max(np.diff(ends, prepend=0))), 1), dtype=cp.uint8)
    jobs_l, outs_l, sp_l, ip_l, caps_l, bufs = [], [], [], [], [], []
    win_job = cp.full(max(nwin, 1), -1, dtype=cp.int32)
    nj = 0
    a = 0
    packed = 0  # bytes of the packed transcripts so far
    while a < n:
        if a and float(cum[-1] - cum[a - 1]) * packed / max(float(cum[a - 1]), 1.0) > \
                (_gpu_free() + arena.nbytes) * (1 - STITCH_FREE_SHARE):
            # the rest's transcripts, packed as the ones so far, would leave too little to stitch them: chunks ever
            # smaller, then out of memory all the same
            raise StitchTooBig
        room = min(arena.nbytes, _stitch_budget(own=arena.nbytes))
        if room < arena.nbytes // 2:  # (its block split: the rest is free for the packed transcripts)
            arena = None
            arena = cp.empty(max(room, 1), dtype=cp.uint8)
        b = end(a, arena.nbytes)
        j, wj, o, sl = stitch(reads, WC, waoff, nW, nW2, WA, WS, wapos, opt, read_range=(a, b), arena=arena)
        a = b
        m = int(cp.count_nonzero(wj >= 0))
        if m:
            win_job = cp.where(wj >= 0, wj + nj, win_job).astype(cp.int32)
            jobs_l.append(j[:m])
            outs_l.append(o[:m])
            sp_l.append(sl.slotptr[:m])
            ip_l.append(sl.idxptr[:m])
            caps_l.append(sl.caps[:m])
            bufs += sl.buffers
            packed += sum(int(x.nbytes) for x in sl.buffers)
            nj += m
        del j, wj, o, sl
    del arena
    if not nj:
        return stitch(reads, WC, waoff, nW, nW2, WA, WS, wapos, opt, read_range=(0, 0))

    cat = cp.concatenate
    return cat(jobs_l), win_job, cat(outs_l), Slots(bufs, cat(sp_l), cat(ip_l), cat(caps_l))


def _sub_slices(na, frame_bytes: int):
    """The launches of stitch_subtrees over jobs whose windows have na aligns, as they come: (start, end) of at most
    SUB_SLICE jobs whose GPU memory (DFS scratch, leaf pool, branches left, the leaves packed) stays within the
    stitching budget.
    A heavy window can make a million jobs, each with the scratch of all its aligns: the memory of a launch does not
    shrink with the group's reads."""
    import cupy as cp

    n = int(na.size)
    per = na.astype(cp.int64) * (WINA_BYTES + frame_bytes) + frame_bytes + 2 * SUB_POOL * 16 + 52 * 16 + 64
    cum = cp.cumsum(per).get()
    a = 0
    while a < n:  # (the budget read again for each launch: the leaves of the ones before stay)
        b = int(np.searchsorted(cum, (cum[a - 1] if a else 0) + _stitch_budget(), side="right"))
        b = min(max(b, a + 1), a + SUB_SLICE, n)
        yield a, b
        a = b


def _children(j, depth, key, nwa):
    """The subtree jobs below (window job j, depth, key): the decisions on up to HEAVY_DEPTH more aligns."""
    import cupy as cp

    if not j.size:
        e = cp.zeros(0, dtype=cp.int64)
        return e, e, cp.zeros(0, dtype=cp.uint64)
    nd = cp.minimum(depth + HEAVY_DEPTH, nwa[j].astype(cp.int64))
    add = nd - depth
    ns = (cp.int64(1) << add)
    total = int(ns.sum())
    off = cp.cumsum(ns) - ns
    who = cp.repeat(cp.arange(j.size, dtype=cp.int64), ns)
    c = (cp.arange(total, dtype=cp.int64) - off[who]).astype(cp.uint64)
    # child c: its decisions on aligns depth .. nd-1 in the bits after the parent's (63-depth downwards)
    shift = (cp.int64(64) - nd[who]).astype(cp.uint64)
    return j[who], nd[who], key[who] | (c << shift)


@dataclass
class Slots:
    """The transcripts of each window job: slotptr[j] (Tr), idxptr[j] (their order), in the buffers kept here."""

    buffers: list
    slotptr: object
    idxptr: object
    caps: object


def _slot_buffers(caps, tr_bytes: int, into=None):
    """One buffer holding cap transcripts and cap order indices per job (into, when it is large enough); the
    addresses of each job's part."""
    import cupy as cp

    off = _scan(caps.astype(cp.uint64))
    total = int(off[-1])
    tr_part = total * tr_bytes
    need = max(tr_part + 4 * total, 1)
    buf = into if into is not None and into.nbytes >= need else cp.empty(need, dtype=cp.uint8)
    base = buf.data.ptr
    slotptr = cp.uint64(base) + off[:-1] * cp.uint64(tr_bytes)
    idxptr = cp.uint64(base + tr_part) + off[:-1] * cp.uint64(4)
    return buf, slotptr.astype(cp.uint64), idxptr.astype(cp.uint64)


TR_DTYPE = np.dtype(
    [
        ("exG", "<u8", 20), ("exR", "<u4", 20), ("exL", "<u4", 20), ("exSjA", "<u4", 20), ("shiftSJ", "<u4", (20, 2)),
        ("canonSJ", "i1", 20), ("sjAnnot", "u1", 20), ("sjStr", "u1", 20), ("exFrag", "u1", 20),
        ("intronMotifs", "<u4", 3), ("nExons", "<u4"),
        ("rStart", "<u8"), ("roStart", "<u8"), ("rLength", "<u8"), ("gStart", "<u8"), ("gLength", "<u8"),
        ("cStart", "<u8"), ("nMatch", "<u8"), ("nMM", "<u8"), ("mappedLength", "<u8"), ("extendL", "<u8"),
        ("nGap", "<u8"), ("lGap", "<u8"), ("nDel", "<u8"), ("nIns", "<u8"), ("lDel", "<u8"), ("lIns", "<u8"),
        ("nUnique", "<u8"), ("nAnchor", "<u8"), ("maxScore", "<i4"), ("iFrag", "<i4"), ("Chr", "<u4"), ("Str", "<u4"),
        ("roStr", "<u4"), ("sjMotifStrand", "u1"), ("primaryFlag", "u1"), ("pad", "u1", 2),
    ]
)  # the Tr struct of kernels/stitch.cu


@cache
def struct_sizes() -> dict:
    import cupy as cp

    names = ["PieceC", "SeedOut", "WinC", "WinA", "WinState", "WinJob", "WinOut", "Tr", "ReadRes", "Frame2", "LIGHT_WA"]
    out = cp.zeros(len(names), dtype=cp.uint64)
    K.kernel("struct_sizes")((1,), (1,), (out,))
    return dict(zip(names, (int(x) for x in out.get()), strict=True))


def _tr_bytes() -> int:
    return struct_sizes()["Tr"]


def select(reads: Reads, seeds, nW2, waoff, win_job, outs, slots: Slots, merged=None):
    """select_reads; merged (per read, u8): the windows are those of the merged mates (--peOverlapNbasesMin)."""
    import cupy as cp

    n = len(reads)
    rb = struct_sizes()["ReadRes"]
    res = cp.empty(n * rb, dtype=cp.uint8)
    K.kernel("select_reads")(
        _grid(n), (BLOCK,),
        (np.int32(n), seeds, nW2, waoff, win_job, outs, slots.slotptr, slots.idxptr, reads.Lread, reads.rlen0,
         reads.rlen1, reads.mm, merged if merged is not None else 0, res),
    )
    return res


def _map(reads: Reads, g: Genome, opt: StarOptions) -> SimpleNamespace:
    """Seeds, windows, stitching and selection (ReadAlign::mapOneRead, stitchPieces, multMapSelect, mappedFilter)."""
    PC, pcoff, seeds = seed(reads, opt)
    WC, waoff, nW, nW2, WA, WS, wapos = windows(reads, PC, pcoff, seeds, g, opt)
    del PC
    jobs, win_job, outs, slots = stitch_chunked(reads, WC, waoff, nW, nW2, WA, WS, wapos, opt)
    del WA
    res = select(reads, seeds, nW2, waoff, win_job, outs, slots)
    return SimpleNamespace(reads=reads, seeds=seeds, nW2=nW2, waoff=waoff, win_job=win_job, outs=outs, slots=slots,
                           jobs=jobs, res=res)


def wasp_types(al: Aligned, g: Genome, opt: StarOptions):
    """ReadAlign::waspMap for a batch: waspType per read (-1 no variant; 1 the same alignment for every other allele
    combination; 2 multimapper; 3 N at a variant; 4/5/6 a combination unmapped / multimapping / elsewhere; 7 more
    than 10 variants). The combinations are mapped as one batch, as mapOneRead, multMapSelect and mappedFilter."""
    import cupy as cp

    reads = al.reads
    n = len(reads)
    wt = cp.zeros(n, dtype=cp.int32)
    nv = cp.zeros(n, dtype=cp.uint32)
    va = cp.zeros(n * 10, dtype=cp.uint32)
    vr = cp.zeros(n * 10, dtype=cp.uint32)
    vi = cp.zeros(n * 10, dtype=cp.uint32)
    K.kernel("wasp_prep")(_grid(n), (BLOCK,), (np.int32(n), al.res, al.slots.slotptr, reads.R0, reads.R2,
                                               reads.roff, wt, nv, va, vr, vi))
    need = cp.flatnonzero(wt == 0)
    if not need.size:
        return wt
    k = nv[need].get().astype(np.int64)
    vah = va.reshape(n, 10)[need].get()
    need_h = need.get()
    # vvA: each variant adds allele 1 then 2, so combination c gives variant i the bit k-1-i of c; the read's own
    # combination is skipped (none when an allele is neither)
    al_ = vah.astype(np.int64)
    valid = np.arange(10)[None, :] < k[:, None]
    neither = ((al_ > 2) & valid).any(axis=1)
    own = np.where(neither, -1, (np.where(valid, al_ - 1, 0) << np.arange(10)[None, :]).sum(axis=1))
    src_l, bits_l, cnt = [], [], np.zeros(len(need_h), dtype=np.int64)
    for kk in range(1, 11):
        rows = np.flatnonzero(k == kk)
        if not rows.size:
            continue
        c = np.arange(1 << kk, dtype=np.int64)
        b = np.zeros_like(c)
        for i in range(kk):
            b |= ((c >> (kk - 1 - i)) & 1) << i
        keep = b[None, :] != own[rows, None]  # (rows x combinations)
        rr, cc = np.nonzero(keep)
        src_l.append(rows[rr])
        bits_l.append(b[cc])
        cnt[rows] = keep.sum(axis=1)
    rows_all = np.concatenate(src_l)  # grouped by k, read order inside a group
    bits_all = np.concatenate(bits_l)
    # back to read order (stable: each read's combinations stay in vvA order)
    o = np.argsort(rows_all, kind="stable")
    rows_all, bits_all = rows_all[o], bits_all[o]
    src = need_h[rows_all]
    bits = bits_all
    first = np.concatenate([[0], np.cumsum(cnt)])
    m = len(src)
    src_h = src.astype(np.uint32)
    bits_h = bits.astype(np.uint32)
    code_h = np.zeros(m, dtype=np.int32)
    chunk = max(1000, n)  # combinations mapped at once: as many as the batch has reads
    for c0 in range(0, m, chunk):
        c1 = min(m, c0 + chunk)
        mc = c1 - c0
        d_src = cp.asarray(src_h[c0:c1])
        L = reads.Lread[d_src].astype(cp.int64)
        roff = _scan(L + 16)
        total = int(roff[-1])
        R0 = cp.empty(total + 64, dtype=cp.uint8)
        R1 = cp.empty(total + 64, dtype=cp.uint8)
        R2 = cp.empty(total + 64, dtype=cp.uint8)
        K.kernel("wasp_reads")(_grid(mc), (BLOCK,), (np.int32(mc), d_src, cp.asarray(bits_h[c0:c1]), al.res,
                                                     al.slots.slotptr, reads.R0, reads.roff, reads.Lread, nv, vr, vi,
                                                     roff, R0, R1, R2))
        wr = Reads(R0, R1, R2, roff, reads.Lread[d_src], reads.rlen0[d_src], reads.rlen1[d_src], reads.mm[d_src])
        mp = _map(wr, g, opt)
        code = cp.zeros(mc, dtype=cp.int32)
        K.kernel("wasp_compare")(_grid(mc), (BLOCK,), (np.int32(mc), d_src, mp.res, mp.slots.slotptr, al.res,
                                                       al.slots.slotptr, code))
        code_h[c0:c1] = code.get()
        del mp, wr, R0, R1, R2
    # the first combination (in order) that is not the same alignment gives waspType, else 1
    out = np.ones(len(need_h), dtype=np.int32)
    nzi = np.flatnonzero(code_h)
    if nzi.size:
        rd = np.searchsorted(first, nzi, side="right") - 1
        firsts = np.unique(rd, return_index=True)
        out[firsts[0]] = code_h[nzi[firsts[1]]]
    wt[need] = cp.asarray(out)
    return wt


def _res_col(res, n: int, col: int):
    """A 4-byte column of the ReadRes records (0 unmapType, 1 nTr, 2 nW, 3 maxScore)."""
    import cupy as cp

    return res.view(cp.int32).reshape(n, -1)[:, col]


def pe_overlap(pe: SimpleNamespace, g: Genome, opt: StarOptions) -> SimpleNamespace | None:
    """ReadAlign::peOverlapMergeMap for a batch of pairs: the mates that overlap by peOverlapNbasesMin are merged
    and mapped as one read; when that read has windows, they replace the pair's, converted back to the pair. Returns
    the merged mapping (before the conversion of its transcripts, ``mrg``), the merged pairs (``pair``, ``mate_start``)
    and the pairs' new windows and selection (``nW2``, ``waoff``, ``win_job``, ``outs``, ``slots``, ``res``,
    ``merged``), or None when no pair merged."""
    import cupy as cp

    reads = pe.reads
    n = len(reads)
    nov = cp.zeros(n, dtype=cp.uint32)
    mstart = cp.zeros(2 * n, dtype=cp.uint32)
    mlen = cp.zeros(n, dtype=cp.uint32)
    first = cp.zeros(n, dtype=cp.uint8)
    k = K.kernel("pe_merge")
    k(_grid(n), (BLOCK,), (np.int32(n), reads.R0, reads.roff, reads.rlen0, reads.rlen1, nov, mstart, mlen, first, 0,
                           0))
    pair = cp.flatnonzero(nov > 0).astype(cp.uint32)
    if not pair.size:
        return None
    off = _scan(mlen.astype(cp.uint64))
    codes = cp.zeros(int(off[-1]) + 1, dtype=cp.uint8)
    k(_grid(n), (BLOCK,), (np.int32(n), reads.R0, reads.roff, reads.rlen0, reads.rlen1, nov, mstart, mlen, first,
                           codes, off))
    mreads = build_reads(codes, off[:-1][pair].astype(cp.int64), mlen[pair].astype(cp.int32), False, noclip=True)
    mreads.mm = reads.mm[pair]  # copyRead: outFilterMismatchNmaxTotal of the pair
    mrg = _map(mreads, g, opt)
    m = int(pair.size)
    has = _res_col(mrg.res, m, 2) > 0  # nW of the merged read
    mrg.pair = pair
    mrg.mate_start = mstart
    mrg.has = has
    return mrg


def pe_replace(pe: SimpleNamespace, mrg: SimpleNamespace) -> SimpleNamespace:
    """peOverlapSEtoPE: the merged windows' transcripts converted back to their pairs (in place), and the pairs'
    windows replaced by them where the merged read had windows; select again."""
    import cupy as cp

    reads = pe.reads
    n = len(reads)
    pair = mrg.pair
    m = int(pair.size)
    K.kernel("pe_convert")(
        _grid(m), (BLOCK,),
        (np.int32(m), pair, mrg.nW2 * mrg.has.astype(cp.uint32), mrg.waoff, mrg.win_job, mrg.outs, mrg.slots.slotptr,
         mrg.slots.idxptr, mrg.mate_start, mrg.reads.Lread, reads.Lread, reads.rlen0, reads.rlen1, reads.R0, reads.R2,
         reads.roff),
    )
    nj = int(pe.outs.shape[0])

    def pad(a, rows):
        return a if int(a.shape[0]) == rows else cp.concatenate([a, cp.zeros(rows - int(a.shape[0]), dtype=a.dtype)])

    slotptr = cp.concatenate([pad(pe.slots.slotptr, nj), pad(mrg.slots.slotptr, int(mrg.outs.shape[0]))])
    idxptr = cp.concatenate([pad(pe.slots.idxptr, nj), pad(mrg.slots.idxptr, int(mrg.outs.shape[0]))])
    outs = cp.concatenate([pe.outs, mrg.outs])
    base = int(pe.win_job.size)
    win_job = cp.concatenate([pe.win_job, cp.where(mrg.win_job >= 0, mrg.win_job + nj, -1).astype(pe.win_job.dtype)])
    sel = pair[mrg.has]
    waoff = pe.waoff.copy()
    nW2 = pe.nW2.copy()
    waoff[sel] = (mrg.waoff[:-1] if int(mrg.waoff.size) > m else mrg.waoff)[mrg.has] + cp.uint64(base)
    nW2[sel] = mrg.nW2[mrg.has]
    merged = cp.zeros(n, dtype=cp.uint8)
    merged[sel] = 1
    slots = Slots(pe.slots.buffers + mrg.slots.buffers, slotptr, idxptr, None)
    res = select(reads, pe.seeds, nW2, waoff, win_job, outs, slots, merged)
    return SimpleNamespace(reads=reads, seeds=pe.seeds, nW2=nW2, waoff=waoff, win_job=win_job, outs=outs,
                           slots=slots, jobs=(pe.jobs, mrg.jobs), res=res, merged=merged)


def chim_bytes() -> int:
    import cupy as cp

    out = cp.zeros(1, dtype=cp.uint64)
    K.kernel("chim_sizes")((1,), (1,), (out,))
    return int(out[0])


CHIM_MULT_BYTES = None  # GPU memory of chimeric_mult's ranges of reads; None: the stitching budget


def chimeric_mult(reads: Reads, res, nW2, waoff, win_job, outs, slots: Slots, skip=None, merged: bool = False):
    """chimericDetectionMult (--chimMultimapNmax > 0) for every read: the chimeric reads, their ChimMRec records
    (chimN per read, one after the other) and the offset of each read's first record. skip: reads not to look at;
    merged: the reads are merged mates (chimericDetectionPEmerged: no gate on their own score). The pairs of
    transcripts are sifted in parallel first (chim_mult_pairs), then each read's scan runs over the pairs left. In
    ranges of reads within the budget (each read's scan is its own): the same records, in the same order."""
    import cupy as cp

    n = len(reads)
    skip = skip if skip is not None else 0
    ntr = cp.zeros(max(n, 1), dtype=cp.uint32)
    mnc = cp.zeros(max(n, 1), dtype=cp.int32)
    K.kernel("chim_mult_ntr")(_grid(n), (BLOCK,), (np.int32(n), res, nW2, waoff, win_job, outs, slots.slotptr,
                                                   reads.rlen0, reads.rlen1, skip, np.int32(merged), ntr, mnc))
    tr_off = _scan(ntr[:n])
    size = _sizeof("chim_mult_sizes")
    # ranges of reads whose flat transcripts (41 bytes each) and pairs through the gates (4 bytes each, at most
    # t(t-1)/2 for a read of t transcripts: thousands of transcripts make millions) fit in the budget
    t = ntr[:n].astype(cp.int64)
    cum = cp.cumsum(41 * t + 2 * t * cp.maximum(t - 1, 0)).get() if n else np.zeros(0, np.int64)
    budget = CHIM_MULT_BYTES if CHIM_MULT_BYTES is not None else _stitch_budget()
    del t
    count = cp.zeros(max(n, 1), dtype=cp.uint32)
    cands, recs_l = [], []
    k = K.kernel("chim_mult")
    pairs = K.kernel("chim_mult_pairs")
    tr_off_h = tr_off.get()
    off = cp.empty_like(tr_off)  # each range's offsets from its first transcript, at its reads' places
    a = 0
    while a < n:
        b = int(np.searchsorted(cum, (cum[a - 1] if a else 0) + budget, side="right"))
        b = min(max(b, a + 1), n)
        lo, hi = int(tr_off_h[a]), int(tr_off_h[b])
        if hi > lo:  # (the kernels only look at the reads a..b-1, and their offsets a..b)
            off[a : b + 1] = tr_off[a : b + 1] - cp.uint64(lo)
            nf = hi - lo
            ftr, fro = cp.empty(nf, cp.uint64), cp.empty(2 * nf, cp.uint64)
            fread, fstr, fsc = cp.empty(nf, cp.uint32), cp.empty(nf, cp.uint32), cp.empty(nf, cp.int32)
            fok = cp.empty(nf, cp.uint8)
            K.kernel("chim_mult_flat")(_grid(b - a), (BLOCK,), (np.int32(b), np.int32(a), off, nW2, waoff, win_job,
                                                                outs, slots.slotptr, slots.idxptr, reads.Lread,
                                                                reads.rlen0, reads.rlen1, ftr, fread, fro, fstr, fsc,
                                                                fok))
            ccount = cp.zeros(nf, dtype=cp.uint32)
            gate = (fro, fstr, fsc, fok, reads.rlen0, reads.rlen1, mnc)
            pairs(_grid(nf * 32), (BLOCK,), (np.int64(nf), off, fread, *gate, ccount, 0, 0))
            coff = _scan(ccount)
            cq = cp.empty(max(int(coff[-1]), 1), dtype=cp.uint32)
            pairs(_grid(nf * 32), (BLOCK,), (np.int64(nf), off, fread, *gate, ccount, coff, cq))
            del ccount, fread, fok
            common = (off, ftr, fro, fstr, fsc, coff, cq, mnc, reads.R0, reads.R2, reads.roff, reads.Lread,
                      reads.rlen0, reads.rlen1, np.int32(merged))
            cnt = cp.zeros(b, dtype=cp.uint32)
            k(_grid(b - a), (BLOCK,), (np.int32(b - a), np.int32(a), 0, *common, cnt, 0, 0))
            count[a:b] = cnt[a:]
            cand = (cp.flatnonzero(cnt[a:]) + a).astype(cp.uint32)
            ro = _scan(cnt[cand].astype(cp.uint64))
            recs = cp.empty(max(int(ro[-1]), 1) * size, dtype=cp.uint8)
            if cand.size:
                k(_grid(int(cand.size)), (BLOCK,), (np.int32(cand.size), np.int32(0), cand, *common, cnt, ro, recs))
                cands.append(cand)
                recs_l.append(recs[: int(ro[-1]) * size])
            del ftr, fro, fstr, fsc, coff, cq, common, cnt, recs
        a = b
    cand = cp.concatenate(cands) if cands else cp.zeros(0, cp.uint32)
    recs = cp.concatenate(recs_l) if recs_l else cp.empty(0, cp.uint8)
    return cand, recs, _scan(count[cand].astype(cp.uint64))


@cache
def _sizeof(kernel: str) -> int:
    import cupy as cp

    out = cp.zeros(1, dtype=cp.uint64)
    K.kernel(kernel)((1,), (1,), (out,))
    return int(out[0])


def chimeric(reads: Reads, res, nW2, waoff, win_job, outs, slots: Slots, skip=None, merged: bool = False):
    """chimericDetectionOld for every read: the chimeric reads and their ChimRec records. skip: reads not to look
    at."""
    import cupy as cp

    n = len(reads)
    flag = cp.zeros(n, dtype=cp.uint32)
    k = K.kernel("chim_detect")
    common = (res, nW2, waoff, win_job, outs, slots.slotptr, slots.idxptr, reads.R0, reads.roff, reads.Lread,
              reads.rlen0, reads.rlen1, skip if skip is not None else 0)
    k(_grid(n), (BLOCK,), (np.int32(n), 0, *common, flag, 0))
    cand = cp.flatnonzero(flag).astype(cp.uint32)
    recs = cp.empty(max(int(cand.size), 1) * chim_bytes(), dtype=cp.uint8)
    if cand.size:
        k(_grid(int(cand.size)), (BLOCK,), (np.int32(cand.size), cand, *common, flag, recs))
    return cand, recs[: int(cand.size) * chim_bytes()]


def _pe_merged_chim(chm, mrg, mp, reads: Reads, pe_score, opt: StarOptions):
    """The chimeric alignments of the merged mates, for their pairs (chimericDetectionPEmerged), and the pairs whose
    alignment came from the merged mates (peOv.yes): chimericDetection does not look at them again."""
    import cupy as cp

    n = len(reads)
    pair = mrg.pair
    best = _res_col(mp.res, n, 3)  # trBest->maxScore after the conversion
    mult = opt.chimMultimapNmax > 0
    cand = chm[0]  # merged indices
    if mult:
        # the merged mates are looked at when the pair's best score dropped enough
        rl = (reads.rlen0 + reads.rlen1).astype(cp.int32)
        keep = best[pair[cand]] <= rl[pair[cand]] - opt.chimNonchimScoreDropMin
        cnt = cp.diff(chm[2]).astype(cp.int64)
        recs = chm[1].reshape(-1, _sizeof("chim_mult_sizes"))
        rk = cp.repeat(keep, cnt)
        recs = recs[rk]
        cand = cand[keep]
        cnt = cnt[keep]
        # the read field: the pair's index
        rr = recs.view(cp.uint32)
        read_col = _chimm_read_col()
        rr[:, read_col] = pair[rr[:, read_col]]
        chm = (pair[cand], recs.reshape(-1), _scan(cnt.astype(cp.uint64)))
    else:
        nrec = int(cand.size)
        if nrec:
            K.kernel("chim_pe_convert")(_grid(nrec), (BLOCK,), (np.int32(nrec), chm[1], pair, mrg.mate_start,
                                                               mrg.reads.Lread, reads.Lread, reads.rlen0, reads.rlen1))
        chm = (pair[cand], chm[1])
    rec = cp.zeros(n, dtype=cp.bool_)
    rec[chm[0]] = True
    yes = cp.zeros(n, dtype=cp.bool_)
    sel = pair[mrg.has]
    yes[sel] = (pe_score[sel] <= best[sel]) | rec[sel]
    return chm, yes.astype(cp.uint8)


@cache
def _chimm_read_col() -> int:
    """The u32 column of ChimMRec.read."""
    tr = struct_sizes()["Tr"]
    return (2 * tr + 16 + 4 + 4 + 4 + 4) // 4


def _merge_chim(ch, chm, mult: bool):
    """The chimeric alignments of the pairs and of their merged mates, in read order."""
    import cupy as cp

    cand = cp.concatenate([ch[0], chm[0]])
    order = cp.argsort(cand, kind="stable")
    if not mult:
        size = chim_bytes()
        recs = cp.concatenate([ch[1].reshape(-1, size), chm[1].reshape(-1, size)])[order]
        return cand[order], recs.reshape(-1)
    size = _sizeof("chim_mult_sizes")
    cnt = cp.concatenate([cp.diff(ch[2]), cp.diff(chm[2])]).astype(cp.int64)
    starts = cp.concatenate([ch[2][:-1], chm[2][:-1] + ch[2][-1]]).astype(cp.int64)
    recs = cp.concatenate([ch[1].reshape(-1, size), chm[1].reshape(-1, size)])
    cnt_o = cnt[order]
    first = _scan(cnt_o.astype(cp.uint64))
    within = cp.arange(int(cnt_o.sum())) - cp.repeat(first[:-1].astype(cp.int64), cnt_o)
    idx = cp.repeat(starts[order], cnt_o) + within
    return cand[order], recs[idx].reshape(-1), first


def align_batch(g: Genome, codes, offsets, lengths, paired: bool, opt: StarOptions, chim: bool = False,
                seqs=None, held: bool = False) -> Aligned:
    """Every stage of STAR's mapping for one batch of reads (mates alternate when paired). chim: detect the
    chimeric reads too (--chimSegmentMin > 0, not in the second stage of BySJout). seqs: the bases as in the files
    (--clipAdapterType CellRanger4). held: the reads BySJout held, in its second stage."""
    import cupy as cp

    from .options import cr4_adapter

    tso = cr4_adapter(opt)
    reads = build_reads(codes, offsets, lengths, paired, cr4_tso=tso, seqs=seqs, cr4_held=held)
    mp = _map(reads, g, opt)
    mult = opt.chimMultimapNmax > 0
    detect = chimeric_mult if mult else chimeric
    mrg = pe_overlap(mp, g, opt) if paired and opt.peOverlapNbasesMin > 0 else None
    chm = None
    if mrg is not None:
        pe_score = _res_col(mp.res, len(reads), 3).copy()  # trBest->maxScore of the pair, before the merge
        if chim:  # chimericDetectionPEmerged on the merged mates that have windows, before their conversion
            skip = (~mrg.has).astype(cp.uint8)
            chm = detect(mrg.reads, mrg.res, mrg.nW2, mrg.waoff, mrg.win_job, mrg.outs, mrg.slots, skip, merged=True)
        mp = pe_replace(mp, mrg)
    nW2, waoff, win_job, outs, slots, jobs, res = mp.nW2, mp.waoff, mp.win_job, mp.outs, mp.slots, mp.jobs, mp.res
    ch = None
    if chim:
        skip = None
        if chm is not None:
            chm, skip = _pe_merged_chim(chm, mrg, mp, reads, pe_score, opt)
        ch = detect(reads, res, nW2, waoff, win_job, outs, slots, skip)
        if chm is not None and chm[0].size:
            ch = _merge_chim(ch, chm, mult)
    if ch is not None and "WithinBAM" in opt.chimOutType and ch[0].size:
        # the chimeric records replace the read's output (ReadAlign::oneRead returns before outputAlignments):
        # unmapType -10 - unmapType, which the outputs skip and read_stats counts apart
        ut = res.view(cp.int32).reshape(len(reads), -1)[:, 0]
        ut[ch[0]] = -10 - ut[ch[0]]
    return Aligned(reads, res, slots, jobs, _tr_bytes(), struct_sizes()["ReadRes"], ch)


def prepare(g: Genome, opt: StarOptions, stage: int = 0, novel=None) -> None:
    """Put the genome and the options in the kernels' constant memory. stage: outFilterBySJoutStage; novel: the
    (start, end) of the novel junctions that passed the filters in stage 1, for stage 2."""
    if opt.outFilterMultimapNmax > 64:
        raise ValueError("outFilterMultimapNmax above 64 is not supported yet")
    if g.gSAsparseD > 16:
        raise ValueError("genomeSAsparseD above 16 is not supported")
    K.set_genome(g, g.window_params(opt), novel)
    K.set_params(opt, stage)
