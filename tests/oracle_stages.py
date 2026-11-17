"""Compare custar's seeds and windows with the oracle dumps, read by read.

Usage: python tests/oracle_stages.py GENOME_DIR READS.fq ORACLE_DIR N
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PIECE = np.dtype([("SAstart", "<u8"), ("SAend", "<u8"), ("rStart", "<u4"), ("Length", "<u4"), ("Nrep", "<u4"),
                  ("Dir", "u1"), ("iFrag", "u1"), ("pad", "u1", 2)])
WINC = np.dtype([("gStart", "<u8"), ("gEnd", "<u8"), ("Chr", "<u4"), ("Str", "<u4")])
WINA = np.dtype([("gStart", "<u8"), ("rStart", "<u4"), ("Length", "<u4"), ("Nrep", "<u4"), ("sjA", "<u4"),
                 ("Anchor", "u1"), ("iFrag", "u1"), ("pad", "u1", 2), ("pad2", "<u4")])
WINS = np.dtype([("nWA", "<u4"), ("WALrec", "<u4"), ("WlastAnchor", "<i4"), ("pad", "<u4")])


def load(path: Path, n: int):
    out = defaultdict(list)
    with open(path) as f:
        for line in f:
            v = line.rstrip("\n").split("\t")
            rid = int(v[1]) - 1
            if rid >= n:
                break
            out[rid].append(v)
    return out


def main(gdir, fq, odir, n):
    from custar import align as A
    from custar.fastq import read_batches
    from custar.genome import Genome
    from custar.options import StarOptions

    opt = StarOptions()
    g = Genome.load(gdir)
    A.prepare(g, opt)
    b = next(read_batches(fq, None, chunk_size=1 << 40))
    reads = A.build_reads(b.codes, b.offsets[:n], b.lengths[:n], False)
    PC, pcoff, seeds = A.seed(reads, opt)
    pcs = PC.get().view(PIECE)
    pco = pcoff.get()
    so = seeds.get().view(np.uint32).reshape(n, -1)
    seeds_o = load(Path(odir) / "seeds.tsv", n)
    bad_seed = []
    for i in range(n):
        mine = [f"{p['rStart']}\t{p['Length']}\t{p['Dir']}\t{p['Nrep']}\t{p['SAstart']}\t{p['SAend']}\t{p['iFrag']}"
                for p in pcs[pco[i] : pco[i] + so[i, 8]]]
        theirs = ["\t".join(v[3:]) for v in seeds_o[i] if v[0] == "P"]
        if mine != theirs:
            bad_seed.append(i)
            if len(bad_seed) <= 3:
                print("seed diff read", i)
                for a, c in zip(mine, theirs, strict=False):
                    print("  ", a, "|", c, "" if a == c else "  <<<")
                print("   n", len(mine), len(theirs))
    print(f"seeds: {n - len(bad_seed)}/{n} identical")
    WC, waoff, nW, nW2, WA, WS, wapos = A.windows(reads, PC, pcoff, seeds, g, opt)
    wc = WC.get().view(WINC)
    wa = WA.get().view(WINA)
    ws = WS.get().view(WINS)
    wao = waoff.get()
    wap = wapos.get()
    nw = nW.get()
    win_o = load(Path(odir) / "windows.tsv", n)
    bad_win = []
    for i in range(n):
        if i in bad_seed:
            continue
        mine = []
        for w in range(nw[i]):
            k = wao[i] + w
            c = wc[k]
            s = ws[k]
            mine.append(f"W\t{w}\t{c['Str']}\t{c['Chr']}\t{c['gStart']}\t{c['gEnd']}\t{s['nWA']}\t{s['WlastAnchor']}")
            for a in range(s["nWA"]):
                x = wa[wap[k] + a]
                mine.append(f"A\t{w}\t{a}\t{x['rStart']}\t{x['Length']}\t{x['gStart']}\t{x['Nrep']}\t{x['Anchor']}"
                            f"\t{x['iFrag']}\t{int(np.int32(x['sjA']))}")
        theirs = [v[0] + "\t" + "\t".join(v[2:]) for v in win_o[i] if v[0] in "WA"]
        if mine != theirs:
            bad_win.append(i)
            if len(bad_win) <= 3:
                print("window diff read", i)
                for a, c in zip(mine, theirs, strict=False):
                    if a != c:
                        print("  ", a, "|", c)
                print("   n", len(mine), len(theirs))
    print(f"windows: {n - len(bad_seed) - len(bad_win)}/{n - len(bad_seed)} identical")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], int(a[3]))
