"""Simulate paired RNA-seq reads from the transcripts of a GTF: spliced fragments, plus intronic and random ones.

Usage: python tests/simulate_pe.py GENOME.fa GENES.gtf N_PAIRS OUT_PREFIX [READ_LEN] [SEED] [CHIM_FRACTION]
Writes OUT_PREFIX_1.fq and OUT_PREFIX_2.fq (mate 2 is the reverse complement of the fragment end). CHIM_FRACTION:
the fraction of the fragments made of two transcripts (fusions; the junction in a mate or between the mates).
"""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def read_fasta(path):
    seqs, name, buf = {}, None, []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(buf).upper()
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf).upper()
    return seqs


def transcripts(gtf):
    ex = defaultdict(list)
    strand = {}
    with open(gtf) as f:
        for line in f:
            if line.startswith("#"):
                continue
            v = line.rstrip("\n").split("\t")
            if len(v) < 9 or v[2] != "exon":
                continue
            tid = v[8].split('transcript_id "')[1].split('"')[0]
            ex[tid].append((v[0], int(v[3]) - 1, int(v[4])))
            strand[tid] = v[6]
    return ex, strand


def mutate(s, rng, rate):
    s = list(s)
    for i in np.flatnonzero(rng.random(len(s)) < rate):
        r = rng.random()
        if r < 0.9:
            s[i] = "ACGT"[(("ACGT".find(s[i]) + 1 + int(rng.integers(3))) % 4)]
        elif r < 0.95:
            s[i] = "N"
        else:
            s[i] = s[i] + "ACGT"[int(rng.integers(4))]  # insertion
    return "".join(s)


def _tr_seq(genome, ex, strand, t):
    exs = sorted(ex[t], key=lambda e: e[1])
    seq = "".join(genome[c][s:e] for c, s, e in exs)
    return seq.translate(COMP)[::-1] if strand[t] == "-" else seq


def main(fa, gtf, n, out, rl=100, seed=1, chim=0.0):
    rng = np.random.default_rng(seed)
    genome = read_fasta(fa)
    ex, strand = transcripts(gtf)
    tids = [t for t in ex if sum(e - s for _, s, e in ex[t]) >= 300]
    f1 = open(f"{out}_1.fq", "w")
    f2 = open(f"{out}_2.fq", "w")
    chroms = [c for c in genome if len(genome[c]) > 100000]
    for i in range(n):
        kind = rng.random()
        if chim > 0 and rng.random() < chim:  # fusion: the end of a transcript, then the start of another
            a = _tr_seq(genome, ex, strand, tids[int(rng.integers(len(tids)))])
            b = _tr_seq(genome, ex, strand, tids[int(rng.integers(len(tids)))])
            la, lb = int(rng.integers(40, 260)), int(rng.integers(40, 260))
            pa = int(rng.integers(0, len(a) - la + 1))
            pb = int(rng.integers(0, len(b) - lb + 1))
            seq = a[pa : pa + la] + b[pb : pb + lb]
        elif kind < 0.8:  # spliced transcript fragment
            t = tids[int(rng.integers(len(tids)))]
            exs = sorted(ex[t], key=lambda e: e[1])
            seq = "".join(genome[c][s:e] for c, s, e in exs)
            if strand[t] == "-":
                seq = seq.translate(COMP)[::-1]
        elif kind < 0.9:  # genomic (intronic) fragment
            c = chroms[int(rng.integers(len(chroms)))]
            p = int(rng.integers(len(genome[c]) - 2000))
            seq = genome[c][p : p + 2000]
        else:  # random sequence
            seq = "".join(rng.choice(list("ACGT"), 600))
        flen = int(np.clip(rng.normal(250, 60), rl + 10, len(seq)))
        st = int(rng.integers(0, len(seq) - flen + 1))
        frag = seq[st : st + flen]
        if rng.random() < 0.5:
            frag = frag.translate(COMP)[::-1]
        r1 = mutate(frag[:rl], rng, 0.004)[:rl]
        r2 = mutate(frag[-rl:].translate(COMP)[::-1], rng, 0.006)[:rl]
        # a few short or trimmed reads
        if rng.random() < 0.05:
            r1 = r1[: int(rng.integers(30, rl))]
        if rng.random() < 0.05:
            r2 = r2[: int(rng.integers(30, rl))]
        q1 = "".join(chr(33 + int(q)) for q in rng.integers(20, 41, len(r1)))
        q2 = "".join(chr(33 + int(q)) for q in rng.integers(20, 41, len(r2)))
        f1.write(f"@sim{i}/1\n{r1}\n+\n{q1}\n")
        f2.write(f"@sim{i}/2\n{r2}\n+\n{q2}\n")
    f1.close()
    f2.close()


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]), a[3], int(a[4]) if len(a) > 4 else 100, int(a[5]) if len(a) > 5 else 1,
         float(a[6]) if len(a) > 6 else 0.0)
