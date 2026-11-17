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

    def write(self, w) -> None:
        """Sort each bin on the GPU and write its records with the BamWriter w. With no record that has a
        coordinate, STAR writes the header only ("nothing to sort"), without the unmapped records."""
        import cupy as cp

        from .fastq import _kernel

        if not self.mapped:
            return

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
            w.write(out)
            del data, out
