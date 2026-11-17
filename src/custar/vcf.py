"""--varVCFfile: the SNVs of the first sample's genotype (Variation::loadVCF of STAR 2.7.2a): their genome
coordinates, sorted, and their reference and two alleles as nucleotide codes."""

from __future__ import annotations

import gzip

import numpy as np

NT = {ord(c): i for i, c in enumerate("ACGT")} | {ord(c): i for i, c in enumerate("acgt")}


def _atoi(s: str) -> int:
    """atoi: the leading digits (0 when none)."""
    i = 0
    while i < len(s) and s[i].isdigit():
        i += 1
    return int(s[:i]) if i else 0


def load_vcf(path, chr_names: list[str], chr_start) -> tuple[np.ndarray, np.ndarray]:
    """(loci, nt): loci (uint64, sorted, ties in file order), nt (n x 3: reference, allele 1, allele 2)."""
    index = {n: i for i, n in enumerate(chr_names)}
    loci, nts = [], []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            f = line.split()
            if not f or f[0].startswith("#") or len(f) < 10:
                continue
            chr1, pos, ref, alt, sample = f[0], int(f[1]), f[3], f[4], f[9]
            alts = alt.split(",")
            if len(ref) != 1 or max(len(a) for a in alts) != 1:  # SNVs only
                continue
            alleles = [ref] + alts
            if chr1 not in index or len(sample) < 3:
                continue
            if len(sample) > 3 and sample[3] != ":":  # more than 2 alleles
                continue
            if sample[0] == "0" and sample[2] == "0":
                continue
            a1, a2 = alleles[_atoi(sample[0:])], alleles[_atoi(sample[2:])]
            if a1[0] == ref[0] and a2[0] == ref[0]:
                continue
            nt = [NT.get(ord(ref[0]), 4), NT.get(ord(a1[0]), 4), NT.get(ord(a2[0]), 4)]
            if max(nt) < 4:
                loci.append(pos - 1 + int(chr_start[index[chr1]]))
                nts.append(nt)
    if not loci:
        raise ValueError(f"--varVCFfile {path}: no SNPs found")
    loci = np.array(loci, dtype=np.uint64)
    nts = np.array(nts, dtype=np.uint8)
    order = np.argsort(loci, kind="stable")  # qsort on the locus (glibc's mergesort: stable)
    return loci[order], nts[order]
