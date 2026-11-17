"""Time each GPU stage of custar on one group of reads (after loading the index and compiling the kernels).

Usage: python benchmarks/bench_stages.py GENOME_DIR READS.fq[.gz] [GROUP_BASES]
"""

from __future__ import annotations

import sys
import time

import cupy as cp
import numpy as np


def main(gdir, fq, group_bases=100_000_000):
    from custar import align as A
    from custar.fastq import read_groups
    from custar.genome import Genome
    from custar.options import StarOptions
    from custar.output import bam_records

    opt = StarOptions()
    g = Genome.load(gdir)
    A.prepare(g, opt)
    batches = read_groups(fq, None, chunk_size=group_bases, group_bases=group_bases)
    for gi, b in enumerate(batches):
        for rep in range(2 if gi == 0 else 1):  # first run compiles
            cp.cuda.Device().synchronize()
            T = {}

            def tick(name, t0):
                cp.cuda.Device().synchronize()
                T[name] = time.perf_counter() - t0
                return time.perf_counter()

            t = time.perf_counter()
            reads = A.build_reads(b.codes, b.offsets, b.lengths, False)
            t = tick("reads", t)
            PC, pcoff, seeds = A.seed(reads, opt)
            t = tick("seed", t)
            WC, waoff, nW, nW2, WA, WS, wapos = A.windows(reads, PC, pcoff, seeds, g, opt)
            t = tick("windows", t)
            jobs, win_job, outs, slots = A.stitch_chunked(reads, WC, waoff, nW, nW2, WA, WS, wapos, opt)
            t = tick("stitch", t)
            res = A.select(reads, seeds, nW2, waoff, win_job, outs, slots)
            t = tick("select", t)
            al = A.Aligned(reads, res, slots, jobs, A._tr_bytes(), A.struct_sizes()["ReadRes"])
            recs = bam_records(al, b, False)
            t = tick("bam", t)
            n = len(reads)
            nwin = int(waoff[-1])
            nj = int((win_job >= 0).sum())
            pool = cp.get_default_memory_pool()
            print(f"group {gi} rep {rep}: {n} reads, {nwin} windows ({nwin / n:.1f}/read), {nj} stitched, "
                  f"pool {pool.total_bytes() / 2**30:.1f} GiB, BAM {recs.size / 2**20:.0f} MiB")
            print("  " + "  ".join(f"{k} {v:.3f}" for k, v in T.items()) + f"  total {sum(T.values()):.3f} s")
            del reads, PC, pcoff, seeds, WC, waoff, nW, nW2, WA, WS, wapos, jobs, win_job, outs, slots
            del res, al, recs
            pool.free_all_blocks()
        if gi >= 1:
            break


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]) if len(a) > 2 else 100_000_000)
    _ = np
