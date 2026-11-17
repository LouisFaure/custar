"""Log.final.out: STAR's mapping statistics (Stats::reportFinal)."""

from __future__ import annotations

import time

import numpy as np

from . import _kernels as K
from .align import BLOCK, Aligned

FIELDS = ["readN", "readBases", "mappedReadsU", "mappedReadsM", "unmappedOther", "unmappedShort", "unmappedMismatch",
          "unmappedMulti", "mappedMismatchesN", "mappedInsN", "mappedDelN", "mappedInsL", "mappedDelL", "mappedBases"]


class Stats:
    def __init__(self):
        self.acc = np.zeros(24, dtype=np.uint64)
        self.chimeric = 0
        self.time_start = time.time()
        self.time_start_map = self.time_start

    def add(self, al: Aligned) -> None:
        import cupy as cp

        n = len(al.reads)
        acc = cp.zeros(24, dtype=cp.uint64)
        K.kernel("read_stats")(((n + BLOCK - 1) // BLOCK,), (BLOCK,),
                               (np.int32(n), al.res, al.slots.slotptr, al.reads.rlen0, al.reads.rlen1, acc))
        self.acc += acc.get()
        if al.chim is not None:
            self.chimeric += int(al.chim[0].size)

    def __getitem__(self, k: str) -> int:
        return int(self.acc[FIELDS.index(k)])

    def report(self) -> str:
        finish = time.time()
        a = self.acc.astype(np.int64)
        s = {f: int(a[i]) for i, f in enumerate(FIELDS)}
        spl = [int(x) for x in a[14:21]]
        sjdb = int(a[21])
        readN = s["readN"]

        def tm(t):
            return time.strftime("%b %d %H:%M:%S", time.localtime(t))

        def pct(x):
            return f"{(x / readN * 100 if readN > 0 else 0):.2f}%"

        def row(label, value):
            return f"{label + ' |' + chr(9):>50}{value}\n"

        def head(label):
            return f"{label + ':' + chr(10):>50}"

        dt = int(finish) - int(self.time_start_map)
        speed = readN / 1e6 / dt * 3600 if dt > 0 else float("inf")
        mb = s["mappedBases"]
        out = row("Started job on", tm(self.time_start))
        out += row("Started mapping on", tm(self.time_start_map))
        out += row("Finished on", tm(finish))
        out += row("Mapping speed, Million of reads per hour", f"{speed:.2f}")
        out += "\n"
        out += row("Number of input reads", readN)
        out += row("Average input read length", s["readBases"] // readN if readN > 0 else 0)
        out += head("UNIQUE READS")
        out += row("Uniquely mapped reads number", s["mappedReadsU"])
        out += row("Uniquely mapped reads %", pct(s["mappedReadsU"]))
        out += row("Average mapped length", f"{(mb / s['mappedReadsU'] if s['mappedReadsU'] > 0 else 0):.2f}")
        out += row("Number of splices: Total", sum(spl))
        out += row("Number of splices: Annotated (sjdb)", sjdb)
        out += row("Number of splices: GT/AG", spl[1] + spl[2])
        out += row("Number of splices: GC/AG", spl[3] + spl[4])
        out += row("Number of splices: AT/AC", spl[5] + spl[6])
        out += row("Number of splices: Non-canonical", spl[0])
        mm = s["mappedMismatchesN"] / mb * 100 if mb > 0 else float("nan")
        out += row("Mismatch rate per base, %", f"{mm:.2f}%")
        out += row("Deletion rate per base", f"{(s['mappedDelL'] / mb * 100 if mb > 0 else 0):.2f}%")
        out += row("Deletion average length",
                   f"{(s['mappedDelL'] / s['mappedDelN'] if s['mappedDelN'] > 0 else 0):.2f}")
        out += row("Insertion rate per base", f"{(s['mappedInsL'] / mb * 100 if mb > 0 else 0):.2f}%")
        out += row("Insertion average length",
                   f"{(s['mappedInsL'] / s['mappedInsN'] if s['mappedInsN'] > 0 else 0):.2f}")
        out += head("MULTI-MAPPING READS")
        out += row("Number of reads mapped to multiple loci", s["mappedReadsM"])
        out += row("% of reads mapped to multiple loci", pct(s["mappedReadsM"]))
        out += row("Number of reads mapped to too many loci", s["unmappedMulti"])
        out += row("% of reads mapped to too many loci", pct(s["unmappedMulti"]))
        out += head("UNMAPPED READS")
        out += row("Number of reads unmapped: too many mismatches", s["unmappedMismatch"])
        out += row("% of reads unmapped: too many mismatches", pct(s["unmappedMismatch"]))
        out += row("Number of reads unmapped: too short", s["unmappedShort"])
        out += row("% of reads unmapped: too short", pct(s["unmappedShort"]))
        out += row("Number of reads unmapped: other", s["unmappedOther"])
        out += row("% of reads unmapped: other", pct(s["unmappedOther"]))
        out += head("CHIMERIC READS")
        out += row("Number of chimeric reads", self.chimeric)
        out += row("% of chimeric reads", pct(self.chimeric))
        return out
