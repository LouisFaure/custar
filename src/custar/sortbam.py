"""Aligned.sortedByCoord.out.bam: the records in STAR's coordinate order (BAMoutput::coordOneAlign,
BAMbinSortByCoordinate).

STAR sorts each record by (refID << 32 | pos), then (iRead << 32 | iTr << 8 | mate of the first exon), then by
the order it wrote them in (the two mates of one alignment); the unmapped records stay in the order of the reads.
The records of each group go to coordinate bins
kept in host memory, with bin starts from the first group as in STAR; at the end each bin is sorted on the GPU.
"""

from __future__ import annotations

import numpy as np

N_BINS = 64


class SortedRecords:
    def __init__(self, n_bins: int = N_BINS):
        self.n_bins = n_bins
        self.starts = None  # first key of bins 1..n-1
        self.bins: list[list] = [[] for _ in range(n_bins)]  # (bytes, k1, k2, k3, lengths) per group
        self.count = 0  # records so far: the third key
        self.mapped = False  # a record with a coordinate was added

    def add(self, data, keys) -> None:
        """data: the records of a group (cupy uint8); keys: (k1, k2, byte offset) per record."""
        import cupy as cp

        from .fastq import _kernel

        n = int(keys.shape[0])
        if n == 0:
            return
        k1 = keys[:, 0]
        self.mapped = self.mapped or bool((k1 != cp.uint64(0xFFFFFFFFFFFFFFFF)).any())
        if self.starts is None:
            q = cp.quantile(k1.astype(cp.float64), cp.linspace(0, 1, self.n_bins + 1)[1:-1])
            self.starts = cp.unique(q.astype(cp.uint64))
        off = keys[:, 2].astype(cp.int64)
        lens = cp.empty(n, dtype=cp.int64)
        lens[:-1] = off[1:] - off[:-1]
        lens[-1] = data.size - off[-1]
        b = cp.searchsorted(self.starts, k1, side="right")
        order = cp.argsort(b, kind="stable")
        bs = b[order]
        k3 = cp.arange(self.count, self.count + n, dtype=cp.uint64)[order]
        self.count += n
        lo = lens[order]
        doff = cp.cumsum(lo) - lo
        out = cp.empty(int(data.size), dtype=cp.uint8)
        _kernel("gather_spans")(((n * 32 + 255) // 256,), (256,),
                                (data, out, off[order], doff, lo.astype(cp.int32), np.int64(n), 0))
        edges = cp.searchsorted(bs, cp.arange(self.n_bins + 1)).get()
        host = out.get()
        # the unmapped records (refID -1) are not sorted: STAR merges its files by read (BAMbinSortUnmapped), so
        # they come by read, then in the order written (a KeepPairs record in their place has the key iRead << 32 ...)
        k2 = keys[:, 1]
        k2 = cp.where(k1 == cp.uint64(0xFFFFFFFFFFFFFFFF), cp.where(k2 >> cp.uint64(32) > 0, k2 >> cp.uint64(32), k2),
                      k2)
        k1h, k2h, k3h = k1[order].get(), k2[order].get(), k3.get()
        lh, dh = lo.get(), doff.get()
        for i in range(self.n_bins):
            a, z = int(edges[i]), int(edges[i + 1])
            if a == z:
                continue
            s0 = int(dh[a])
            s1 = int(dh[z - 1] + lh[z - 1])
            self.bins[i].append((host[s0:s1].copy(), k1h[a:z], k2h[a:z], k3h[a:z], lh[a:z]))

    def write(self, w, cbub=None) -> None:
        """Sort each bin on the GPU and write its records with the BamWriter w. With no record that has a
        coordinate, STAR 2.7.2a writes the header only ("nothing to sort"), without the unmapped records.

        cbub: (iread sorted, cb, ub, cbL, umiL) on the host, to append the CB and UB tags to each record (STAR >=
        2.7.3a's SoloFeature::addBAMtags, which writes the unmapped records with no mapped one too): the read's
        barcode and UMI, 2 bits per base (-1: "-")."""
        import cupy as cp

        from .fastq import _kernel

        if not self.mapped and cbub is None:
            return
        if cbub is not None:  # (the read indices on the GPU once for every bin)
            cbub = (cp.asarray(cbub[0]), *cbub[1:])
        for i in range(self.n_bins):
            parts = self.bins[i]
            if not parts:
                continue
            data = cp.asarray(np.concatenate([p[0] for p in parts]))
            k1 = cp.asarray(np.concatenate([p[1] for p in parts]))
            k2 = cp.asarray(np.concatenate([p[2] for p in parts]))
            k3 = cp.asarray(np.concatenate([p[3] for p in parts]))
            lens = cp.asarray(np.concatenate([p[4] for p in parts]))
            self.bins[i] = []
            off = cp.cumsum(lens) - lens
            order = cp.lexsort(cp.stack([k3, k2, k1]))
            lo = lens[order]
            doff = cp.cumsum(lo) - lo
            out = cp.empty(int(data.size), dtype=cp.uint8)
            n = int(order.size)
            _kernel("gather_spans")(((n * 32 + 255) // 256,), (256,),
                                    (data, out, off[order], doff, lo.astype(cp.int32), np.int64(n), 0))
            if cbub is not None:
                out = _add_cbub(out, doff, lo, k1[order], k2[order], *cbub)
            w.write(out)
            del data, out


def _add_cbub(data, off, lens, k1, k2, t_iread, t_cb, t_ub, cbL: int, umiL: int):
    """The records with "CB:Z:<barcode>" and "UB:Z:<umi>" appended ("-" for none); ReadBarcodes.resolve's arrays,
    t_iread on the GPU, t_cb and t_ub on the host."""
    import cupy as cp

    from . import _kernels as K

    n = int(lens.size)
    iread = cp.where(k1 == cp.uint64(0xFFFFFFFFFFFFFFFF), k2, k2 >> cp.uint64(32))
    if t_iread.size:
        j = cp.minimum(cp.searchsorted(t_iread, iread), t_iread.size - 1)
        found = t_iread[j] == iread
        jh = j.get()
        cb = cp.where(found, cp.asarray(t_cb[jh]), -1)
        ub = cp.where(found, cp.asarray(t_ub[jh]), -1)
    else:
        cb = ub = cp.full(n, -1, dtype=cp.int64)
    extra = cp.where(cb >= 0, cbL, 1) + cp.where(ub >= 0, umiL, 1) + 8
    nl = lens + extra
    noff = cp.cumsum(nl) - nl
    out = cp.empty(int(nl.sum()), dtype=cp.uint8)
    K.kernel("bam_add_cbub")(((n + 255) // 256,), (256,),
                             (np.int64(n), data, off.astype(cp.int64), lens.astype(cp.int32), out,
                              noff.astype(cp.int64), cb.astype(cp.int64), ub.astype(cp.int64), np.int32(cbL),
                              np.int32(umiL)))
    return out
