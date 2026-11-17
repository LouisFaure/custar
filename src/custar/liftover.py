"""--runMode liftOver: STAR 2.7.2a's arithmetic lift-over of a GTF file (--sjdbGTFfile) with a chain file
(--genomeChainFiles; STAR stops after the first one): GTFliftOver_1.gtf and its .unlifted lines."""

from __future__ import annotations

import bisect
from pathlib import Path


def load_chain(path) -> dict:
    """Chain::chainLoad: per old chromosome, the new name and the blocks (start in each assembly, length). All the
    chains of a chromosome go into one block list (STAR's assumption: one chain per chromosome)."""
    chains: dict = {}
    chr1 = None
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if not f:
            continue
        if len(f) == 1:  # end of a chain: the last block's length
            c = chains[chr1]
            c["len"].append(int(f[0]))
            c["n"] = len(c["len"])
        elif len(f) < 4:  # a block: its length, then the gaps to the next one
            c = chains[chr1]
            c["len"].append(int(f[0]))
            c["s1"].append(c["s1"][-1] + c["len"][-1] + int(f[1]))
            c["s2"].append(c["s2"][-1] + c["len"][-1] + int(f[2]))
        else:  # header: chain score tName tSize tStrand tStart tEnd qName qSize qStrand qStart qEnd id
            chr1 = f[2]
            c = chains.setdefault(chr1, {"s1": [], "s2": [], "len": [], "n": 0})
            c["chr2"] = f[7]
            c["s1"].append(int(f[5]))
            c["s2"].append(int(f[10]))
    return chains


def lift_gtf(gtf, chain_path, out_prefix: str) -> None:
    chains = load_chain(chain_path)
    out = f"{out_prefix}GTFliftOver_1.gtf"
    with open(gtf) as fh, open(out, "w") as fo, open(out + ".unlifted", "w") as fu:
        for line in fh:
            line = line.rstrip("\n")
            f = line.split(None, 1)
            if not f or f[0].startswith("#"):
                continue
            chr1 = f[0]
            if chr1 not in chains:
                raise ValueError(f"GTF contains chromosome {chr1} not present in the chain file {chain_path}")
            c = chains[chr1]
            # the fields 2 to 5, then the rest of the line as it is
            rest = line[len(chr1):]
            toks = []
            p = 0
            for _ in range(4):
                while p < len(rest) and rest[p].isspace():
                    p += 1
                q = p
                while q < len(rest) and not rest[q].isspace():
                    q += 1
                toks.append(rest[p:q])
                p = q
            tail = rest[p:]
            s1, ln, s2, n = c["s1"], c["len"], c["s2"], c["n"]
            c2 = [None, None]
            for ii in range(2):
                c1 = int(toks[2 + ii])
                i1 = bisect.bisect_right(s1[:n], c1) - 1  # binarySearch1a: the last block start <= c1
                if i1 >= 0 and c1 < s1[i1] + ln[i1]:
                    c2[ii] = s2[i1] + c1 - s1[i1]
                elif ii == 0 and i1 < n - 1:
                    c2[ii] = s2[i1 + 1]
                elif ii == 1 and i1 >= 0:
                    c2[ii] = s2[i1] + ln[i1] - 1
            if c2[0] is not None and c2[1] is not None and c2[1] >= c2[0]:
                fo.write(f"{c['chr2']}\t{toks[0]}\t{toks[1]}\t{c2[0]}\t{c2[1]}{tail}\n")
            else:
                fu.write(line + "\n")
