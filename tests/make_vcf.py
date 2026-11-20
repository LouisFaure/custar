"""A VCF of SNVs at chr19 positions covered by the test reads (for --varVCFfile / WASP tests).

Usage: python tests/make_vcf.py chr19.fa ALIGNED.bam OUT.vcf [N] [SEED] [GAP] [CLUSTERS]

GAP: at least that many bases between sites (sites drawn from read starts cluster in the most covered genes, where a
read then holds up to 10 variants and WASP remaps 2^10 combinations of it); CLUSTERS: then that many 200-base
stretches with a site every 7 bases, for the reads with many variants (more than 10: waspType 7).
"""

import subprocess
import sys

import numpy as np


def main(fa, bam, out, n=3000, seed=3, gap=0, clusters=0):
    rng = np.random.default_rng(seed)
    seq = "".join(line.strip() for line in open(fa) if not line.startswith(">")).upper()
    pos = []
    for line in subprocess.run(["samtools", "view", "-F", "4", bam], capture_output=True, text=True).stdout.splitlines():
        f = line.split("\t", 6)
        pos.append(int(f[3]) + int(rng.integers(0, 60)))
    cand = np.array(pos)
    pos = sorted(set(rng.choice(cand, size=min(n, len(cand)), replace=False).tolist()))
    if gap > 0:
        keep = pos[:1]
        for x in pos[1:]:
            if x - keep[-1] >= gap:
                keep.append(x)
        pos = keep
    if clusters > 0:
        for c in rng.choice(cand, size=clusters, replace=False).tolist():
            pos.extend(range(int(c), int(c) + 200, 7))
        pos = sorted(set(pos))
    with open(out, "w") as fh:
        fh.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n")
        for p in pos:
            ref = seq[p - 1]
            if ref not in "ACGT":
                continue
            others = [b for b in "ACGT" if b != ref]
            kind = rng.random()
            if kind < 0.05:  # an indel: skipped by STAR
                fh.write(f"chr19\t{p}\t.\t{ref}\t{ref}{others[0]}\t50\tPASS\t.\tGT\t0/1\n")
                continue
            alt = others[int(rng.integers(3))]
            if kind < 0.15:  # two alternative alleles
                alt2 = [b for b in others if b != alt][0]
                fh.write(f"chr19\t{p}\t.\t{ref}\t{alt},{alt2}\t50\tPASS\t.\tGT\t1|2\n")
            elif kind < 0.25:
                fh.write(f"chr19\t{p}\t.\t{ref}\t{alt}\t50\tPASS\t.\tGT\t1/1\n")
            elif kind < 0.28:
                fh.write(f"chr19\t{p}\t.\t{ref}\t{alt}\t50\tPASS\t.\tGT\t0/0\n")
            else:
                fh.write(f"chr19\t{p}\t.\t{ref}\t{alt}\t50\tPASS\t.\tGT:DP\t{'0|1' if rng.random() < 0.5 else '1|0'}:12\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 3000, int(a[4]) if len(a) > 4 else 3,
         int(a[5]) if len(a) > 5 else 0, int(a[6]) if len(a) > 6 else 0)
