"""SJ.out.tab: the junctions of the mapped reads, collapsed and filtered as STAR's outputSJ."""

from __future__ import annotations

import numpy as np

from . import _kernels as K
from .align import BLOCK, Aligned, _scan

SJ_DTYPE = np.dtype([("start", "<u8"), ("gap", "<u4"), ("countUnique", "<u4"), ("countMultiple", "<u4"),
                     ("overhang", "<u2"), ("motif", "i1"), ("annot", "u1")])


def read_junctions(al: Aligned):
    """The junctions of each mapped read of a batch (deduplicated within the read), collapsed by (start, gap)."""
    import cupy as cp

    n = len(al.reads)
    cnt = cp.zeros(n, dtype=cp.uint32)
    k = K.kernel("read_junctions")
    k(((n + BLOCK - 1) // BLOCK,), (BLOCK,), (np.int32(n), al.res, al.slots.slotptr, cnt, 0, 0))
    off = _scan(cnt)
    total = int(off[-1])
    if total == 0:
        return np.zeros(0, dtype=SJ_DTYPE)
    out = cp.empty(total * SJ_DTYPE.itemsize, dtype=cp.uint8)
    k(((n + BLOCK - 1) // BLOCK,), (BLOCK,), (np.int32(n), al.res, al.slots.slotptr, cnt, off, out))
    # keep the first cnt[t] junctions of each read
    rid = cp.repeat(cp.arange(n, dtype=cp.int64), (off[1:] - off[:-1]).astype(cp.int64))
    pos = cp.arange(total, dtype=cp.uint64) - off[:-1][rid]
    keep = pos < cnt[rid]
    rows = out.reshape(total, SJ_DTYPE.itemsize)[keep]
    return collapse(rows.get().reshape(-1).view(SJ_DTYPE))


def collapse(sj: np.ndarray) -> np.ndarray:
    """OutSJ::collapseSJ: sort by (start, gap), sum the counts, keep the largest overhang."""
    if sj.size == 0:
        return sj
    order = np.lexsort((sj["gap"], sj["start"]))
    sj = sj[order]
    new = np.ones(sj.size, dtype=bool)
    new[1:] = (sj["start"][1:] != sj["start"][:-1]) | (sj["gap"][1:] != sj["gap"][:-1])
    idx = np.flatnonzero(new)
    out = sj[idx].copy()
    out["countUnique"] = np.add.reduceat(sj["countUnique"], idx)
    out["countMultiple"] = np.add.reduceat(sj["countMultiple"], idx)
    out["overhang"] = np.maximum.reduceat(sj["overhang"], idx)
    return out


def filter_sj(sj: np.ndarray, opt, distance: bool = True) -> np.ndarray:
    """outputSJ: the count, overhang and intron size filters, then (distance) the distance to other donors and
    acceptors."""
    if sj.size == 0:
        return sj
    m = (sj["motif"].astype(np.int64) + 1) // 2
    cu = np.array(opt.outSJfilterCountUniqueMin)[m]
    ct = np.array(opt.outSJfilterCountTotalMin)[m]
    oh = np.array(opt.outSJfilterOverhangMin)[m]
    total = sj["countUnique"].astype(np.int64) + sj["countMultiple"]
    imax = np.array(opt.outSJfilterIntronMaxVsReadN, dtype=np.int64)
    gap_ok = (total > imax.size) | (sj["gap"] <= imax[np.clip(total - 1, 0, imax.size - 1)])
    keep = (sj["annot"] > 0) | (((sj["countUnique"] >= cu) | (total >= ct)) & (sj["overhang"] >= oh) & gap_ok)
    a = sj[keep]
    n = a.size
    if n == 0 or not distance:
        return a
    dmin = np.array(opt.outSJfilterDistToOtherSJmin, dtype=np.uint64)
    start = a["start"].astype(np.uint64)
    x1 = np.concatenate([[np.uint64(0)], start[:-1]])
    x2 = np.concatenate([start[1:], [np.uint64(0xFFFFFFFFFFFFFFFF)]])
    md = np.minimum(start - x1, x2 - start)
    ok = md >= dmin[(a["motif"].astype(np.int64) + 1) // 2]
    # acceptors: (acceptor, index, motif or SJ_MOTIF_SIZE+1 for annotated), qsort on the acceptor alone (compareUint)
    acc = start + a["gap"].astype(np.uint64)
    mot = np.where(a["annot"] == 0, a["motif"].astype(np.int64), 8)
    # qsort is not stable: equal acceptors may come in any order; the distance to them is 0 either way
    order = np.argsort(acc, kind="stable")
    sa, si, sm = acc[order], order, mot[order]
    y1 = np.concatenate([[np.uint64(0)], sa[:-1]])
    y2 = np.concatenate([sa[1:], [np.uint64(0xFFFFFFFFFFFFFFFF)]])
    md2 = np.minimum(sa - y1, y2 - sa)
    dmin_ext = np.concatenate([dmin, np.zeros(8, dtype=np.uint64)])
    ok2 = np.where(sm == 8, True, md2 >= dmin_ext[(sm + 1) // 2])
    final = ok.copy()
    final[si] = np.where(sm == 8, True, ok[si] & ok2)
    return a[final]


def write_sj(path, sj: np.ndarray, g) -> None:
    starts = g.chr_start.astype(np.uint64)
    chrbin = g.chr_bin_host
    with open(path, "w") as f:
        for j in sj:
            s = int(j["start"])
            c = int(chrbin[s >> g.gChrBinNbits])
            cs = int(starts[c])
            motif = int(j["motif"])
            strand = 0 if motif == 0 else (motif + 1) % 2 + 1
            f.write(f"{g.chr_names[c]}\t{s + 1 - cs}\t{s + int(j['gap']) - cs}\t{strand}\t{motif}\t{int(j['annot'])}"
                    f"\t{int(j['countUnique'])}\t{int(j['countMultiple'])}\t{int(j['overhang'])}\n")
