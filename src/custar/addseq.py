"""--genomeFastaFiles at the mapping step: extra sequences added to a loaded genome (Genome::insertSequences and
insertSeqSA of STAR 2.7.2a). The new chromosomes go after the old ones (before the junction insert); their suffixes
are inserted into the SA, and the SAindex is computed anew."""

from __future__ import annotations

import math

import numpy as np

from . import _kernels as K
from .align import BLOCK
from .genome import PAD, SPACING_CHAR

SA_CHUNK = 1 << 28  # SA entries per step of the SAindex


def _grid(n: int) -> tuple:
    return ((n + BLOCK - 1) // BLOCK,)


def _suffix_ranks(T):
    """The rank of each suffix of T (cupy uint8) in lexicographic order (memcmp; a suffix that ends first is
    smaller), by prefix doubling."""
    import cupy as cp

    n = int(T.size)
    rank = T.astype(cp.int64) + 1
    k = 1
    while True:
        r2 = cp.zeros(n, dtype=cp.int64)
        if k < n:
            r2[: n - k] = rank[k:]
        order = cp.lexsort(cp.stack([r2, rank]))
        a, b = rank[order], r2[order]
        diff = cp.ones(n, dtype=cp.int64)
        diff[1:] = ((a[1:] != a[:-1]) | (b[1:] != b[:-1])).astype(cp.int64)
        ranks_sorted = cp.cumsum(diff)
        rank = cp.empty(n, dtype=cp.int64)
        rank[order] = ranks_sorted
        if int(ranks_sorted[-1]) == n or k >= n:
            return rank
        k *= 2


def insert_sequences(g, fasta: list, opt, suffix_max: int = -1) -> None:
    """Add the sequences of the FASTA files to g (on the GPU), as STAR does when it loads a genome with
    --genomeFastaFiles."""
    import cupy as cp

    from .genomegen import _sai_chunk, sai_pack, scan_fasta

    names, starts, lengths, G1h = scan_fasta(fasta, g.gChrBinNbits)
    n_real = g.nChrReal
    nG = int(g.chr_start[n_real])  # the end of the old chromosomes
    nG1 = int(G1h.size)
    nG2 = g.nGenome - nG  # the junction insert
    gsb1 = max(32, int(math.floor(math.log(nG + nG1) / math.log(2))) + 1)
    if gsb1 + 1 != g.GstrandBit + 1:
        raise ValueError("cannot insert sequence on the fly because of strand GstrandBit problem")
    wl = g.GstrandBit + 1
    n_genome = nG + nG1 + nG2
    # the genome: the old chromosomes, the new ones, the junction insert
    G1 = cp.asarray(G1h)
    Gn = cp.full(PAD + n_genome + PAD, SPACING_CHAR, dtype=cp.uint8)
    Gn[PAD : PAD + nG] = g.G[PAD : PAD + nG]
    Gn[PAD + nG : PAD + nG + nG1] = G1
    Gn[PAD + nG + nG1 : PAD + n_genome] = g.G[PAD + nG : PAD + g.nGenome]
    # the old SA values moved
    n_sa = g.nSA
    K.kernel("seq_sa_shift")(_grid(n_sa), (BLOCK,), (g.SA, np.uint64(n_sa), np.uint64(wl), np.uint64(nG),
                                                     np.uint64(nG1), np.uint64(nG2)))
    # seq1[0]: the sequences then their reverse complement, between spacers; seq1[1]: its complement
    fill = 16
    B = cp.full(4 * nG1 + 3 * fill, SPACING_CHAR, dtype=cp.uint8)
    B[fill : fill + nG1] = G1
    B[fill + nG1 : fill + 2 * nG1] = cp.where(G1 < 4, 3 - G1, G1)[::-1]
    s0 = B[fill : fill + 2 * nG1]
    B[2 * fill + 2 * nG1 : 2 * fill + 4 * nG1] = cp.where(s0 < 4, 3 - s0, s0)
    s0 = B[fill:]
    s1 = B[2 * fill + 2 * nG1 :]
    # the insertion index of each suffix that starts with a base, the old SA searched in the new genome
    g.set_genome_bytes(Gn, n_genome)
    K.set_genome(g, g.window_params(opt))
    cand = cp.flatnonzero(s0[: 2 * nG1] <= 3).astype(cp.uint64)
    n_ind = int(cand.size)
    ins = cp.empty(max(n_ind, 1), dtype=cp.uint64)[:n_ind]
    if n_ind:
        K.kernel("seq_search")(_grid(n_ind), (BLOCK,), (s0, s1, cand, np.uint64(n_ind), np.uint64(nG1),
                                                        np.uint64(nG), ins))
    # sorted as funCompareUintAndSuffixesMemcmp: the insertion index, the bytes from the suffix on, its position
    lb = (suffix_max // 8) if suffix_max >= 0 else None
    T = B[fill:]
    if lb is None or lb >= int(T.size):
        rank = _suffix_ranks(T)
        order = cp.lexsort(cp.stack([rank[cand.astype(cp.int64)], ins])) if n_ind else cand
    else:
        th, ih, ch = T.get().tobytes(), ins.get(), cand.get()
        order = cp.asarray(np.array(sorted(range(n_ind), key=lambda j: (int(ih[j]), th[ch[j] : ch[j] + lb], ch[j])),
                                    dtype=np.int64))
    ins, pos = ins[order], cand[order]
    # the new SA
    n_sa2 = n_sa + n_ind
    sa_bytes = (n_sa2 - 1) * wl // 8 + 8
    SA2 = cp.zeros(sa_bytes + 16, dtype=cp.uint8)
    K.kernel("seq_sa_old")(_grid(n_sa), (BLOCK,), (g.SA, np.uint64(n_sa), np.uint64(wl), ins, np.uint64(n_ind), SA2))
    if n_ind:
        K.kernel("seq_sa_new")(_grid(n_ind), (BLOCK,), (ins, pos, np.uint64(n_ind), np.uint64(wl), np.uint64(nG),
                                                        np.uint64(nG1), np.uint64(nG2), np.uint64(n_sa), SA2))
    del B, T, ins, pos, cand, order
    g.SA = None
    cp.get_default_memory_pool().free_all_blocks()
    # the SAindex of the new SA (genomeSAindex), from the doubled genome
    nb = g.gSAindexNbases
    sai_start = [int(x) for x in g.SAiStart.get()]
    G2 = cp.full(2 * n_genome + 4096, SPACING_CHAR, dtype=cp.uint8)
    G2[:n_genome] = Gn[PAD : PAD + n_genome]
    fw = G2[:n_genome]
    G2[n_genome : 2 * n_genome] = cp.where(fw < 4, 3 - fw, fw)[::-1]
    del fw
    rec_pref = [[] for _ in range(nb)]
    rec_isa = [[] for _ in range(nb)]
    nmark = [[] for _ in range(nb)]
    last_valid = [None] * nb
    live = [None] * nb
    for i0 in range(0, n_sa2, SA_CHUNK):
        m = min(SA_CHUNK, n_sa2 - i0)
        p = cp.empty(m, dtype=cp.uint64)
        K.kernel("sa_unpack_g2")(_grid(m), (BLOCK,), (SA2, np.uint64(i0), np.uint64(m), np.uint64(wl),
                                                      np.uint64(n_genome), p))
        _sai_chunk(G2, p, i0, nb, rec_pref, rec_isa, nmark, last_valid, live)
        del p
    del G2
    cp.get_default_memory_pool().free_all_blocks()
    d_sai, _ = sai_pack(rec_pref, rec_isa, nmark, nb, g.GstrandBit, sai_start)
    # the genome with its new chromosomes
    g.SA, g.SAi, g.nSA = SA2, d_sai, n_sa2
    g.insert_chr_first = n_real
    g.chr_names = list(g.chr_names) + list(names)
    g.chr_start = np.concatenate([g.chr_start[:n_real], np.asarray(starts, dtype=np.uint64) + np.uint64(nG)])
    g.chr_length = np.concatenate([g.chr_length[:n_real], np.asarray(lengths, dtype=np.uint64)])
    g.d_chr_start = cp.asarray(g.chr_start)
    g.d_chr_length = cp.asarray(g.chr_length)
    g._chr_bin()
    g._load_sjdb()
