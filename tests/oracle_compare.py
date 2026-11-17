"""Compare custar's per-read results with the dumps of the STAR oracle (tests/oracle).

Usage: python tests/oracle_compare.py GENOME_DIR READS.fq ORACLE_DIR [N] [READS2.fq]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from custar.align import TR_DTYPE

RES_DTYPE = np.dtype(
    [
        ("unmapType", "<i4"), ("nTr", "<u4"), ("nW", "<u4"), ("maxScore", "<i4"), ("best", "<u4", 2),
        ("mult", "<u4", (64, 2)), ("primary", "<u4"), ("mapMarker", "<u4"), ("nbest", "<u4"),
    ]
)


def tr_line(t, primary: bool) -> str:
    """The oracle's custar_dump_tr fields of a transcript."""
    f = [t["Chr"], t["Str"], t["roStr"], t["maxScore"], t["nMatch"], t["nMM"], t["rStart"], t["rLength"], t["gStart"],
         t["gLength"], t["nGap"], t["nExons"], int(primary)]
    out = "\t".join(str(int(x)) for x in f)
    out += "\t" + ",".join(str(int(t[k])) for k in ["lGap", "nDel", "lDel", "nIns", "lIns", "nUnique", "nAnchor"])
    out += f"\t{int(t['iFrag'])}\t{int(t['mappedLength'])}\t{int(t['sjMotifStrand'])}"
    for i in range(int(t["nExons"])):
        sja = int(np.int32(t["exSjA"][i]))
        out += f"\t{t['exR'][i]}:{t['exG'][i]}:{t['exL'][i]}:{t['exFrag'][i]}:{sja}"
        if i + 1 < int(t["nExons"]):
            out += (f":{int(t['canonSJ'][i])}:{t['sjAnnot'][i]}:{t['sjStr'][i]}:{t['shiftSJ'][i][0]}"
                    f":{t['shiftSJ'][i][1]}")
    return out


def norm(line: str) -> str:
    """Drop shiftSJ of the gaps that are not junctions: STAR leaves them unset (insertions, mate gaps)."""
    v = line.split("\t")
    for i in range(16, len(v)):
        e = v[i].split(":")
        if len(e) == 10 and int(e[5]) < 0:
            v[i] = ":".join(e[:8])
    return "\t".join(v)


def oracle_final(path: Path, n: int) -> dict:
    out: dict = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t", 3)
            rid = int(p[1]) - 1
            if rid >= n:
                break
            if p[0] == "R":
                v = line.rstrip("\n").split("\t")
                out[rid] = {"unmapType": int(v[2]), "nTr": int(v[3]), "nW": int(v[4]), "M": []}
            elif p[0] == "M":
                rest = line.rstrip("\n").split("\t", 3)[3]
                out[rid]["M"].append(norm(rest))
    return out


def run(gdir, fq, odir, n=None, fq2=None, verbose=10):
    import cupy as cp

    from custar.align import align_batch, prepare
    from custar.fastq import read_batches
    from custar.genome import Genome
    from custar.options import StarOptions

    opt = StarOptions()
    g = Genome.load(gdir)
    prepare(g, opt)
    batch = next(read_batches(fq, fq2, chunk_size=1 << 40))
    paired = fq2 is not None
    k = 2 if paired else 1
    nreads = len(batch) // k
    n = nreads if n is None else min(n, nreads)
    codes, offsets, lengths = batch.codes, batch.offsets[: n * k], batch.lengths[: n * k]
    cp.cuda.Device().synchronize()
    import time

    t0 = time.perf_counter()
    al = align_batch(g, codes, offsets, lengths, paired, opt)
    cp.cuda.Device().synchronize()
    dt = time.perf_counter() - t0
    res = al.res.get().view(RES_DTYPE)
    # only the transcripts of the mult lists
    ptr = al.slots.slotptr.get()
    want = sorted({int(ptr[j]) + int(s) * TR_DTYPE.itemsize for r in res for (j, s) in r["mult"][: min(int(r["nTr"]), 64)]})
    host = np.empty(len(want) * TR_DTYPE.itemsize, dtype=np.uint8)
    for i, a in enumerate(want):  # one small copy per transcript
        cp.cuda.runtime.memcpy(host[i * TR_DTYPE.itemsize :].ctypes.data, a, TR_DTYPE.itemsize, 2)
    rows = host.view(TR_DTYPE)
    pos = {k: i for i, k in enumerate(want)}
    ora = oracle_final(Path(odir) / "final.tsv", n)
    bad = 0
    for i in range(n):
        r = res[i]
        o = ora[i]
        mine = {"unmapType": int(r["unmapType"]), "nTr": int(r["nTr"])}
        ok = mine["unmapType"] == o["unmapType"] and mine["nTr"] == o["nTr"]
        lines = []
        if ok and o["M"]:
            for m in range(int(r["nTr"])):
                j, s = r["mult"][m]
                t = rows[pos[int(ptr[j]) + int(s) * TR_DTYPE.itemsize]]
                lines.append(norm(tr_line(t, m == int(r["primary"]))))
            ok = lines == o["M"]
        if not ok:
            bad += 1
            if bad <= verbose:
                print(f"read {i}: custar {mine} oracle unmapType={o['unmapType']} nTr={o['nTr']}")
                for a, b in zip(lines, o["M"], strict=False):
                    if a != b:
                        print("  custar:", a)
                        print("  oracle:", b)
    print(f"{n} reads, {n - bad} identical, {bad} different; GPU {dt:.3f} s")
    return bad


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else None, a[4] if len(a) > 4 else None)
