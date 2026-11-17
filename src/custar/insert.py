"""Junctions inserted into the genome on the fly, for --twopassMode Basic: STAR's sjdbInsertJunctions, sjdbPrepare
and sjdbBuildIndex. The new genome replaces the arrays of a loaded Genome on the GPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import _kernels as K
from .genome import PAD, SPACING_CHAR, Genome

BLOCK = 256
SAI_CHUNK = 1 << 14  # SAi indices per thread in the SAi update


def load_junctions(path: Path, priority: int) -> dict:
    """sjdbLoadFromStream: chr, start, end, strand ('+', '-' or '.') of each line, and a priority."""
    chrs, starts, ends, strs = [], [], [], []
    for line in Path(path).read_text().splitlines():
        v = line.split()
        if not v:
            continue
        chrs.append(v[0])
        starts.append(int(v[1]))
        ends.append(int(v[2]))
        c = v[3][0] if len(v) > 3 and v[3] else "."
        strs.append("+" if c in "1+" else "-" if c in "2-" else ".")
    return {"chr": chrs, "start": starts, "end": ends, "str": strs, "priority": [priority] * len(chrs)}


def _concat(a: dict, b: dict) -> dict:
    return {k: a[k] + b[k] for k in a}


def _genome_at(g: Genome, pos) -> np.ndarray:
    """G[pos] (host positions array) from the GPU genome."""
    import cupy as cp

    return g.G[cp.asarray(np.asarray(pos, dtype=np.int64) + PAD)].get()


def sjdb_prepare(loci: dict, g: Genome) -> dict:
    """sjdbPrepare: the junctions in genome coordinates, their motifs and repeat shifts, sorted and deduplicated as
    STAR does (glibc's qsort on these sizes is a stable merge sort)."""
    import cupy as cp

    n_real = g.nChrReal
    n_genome_real = int(g.chr_start[n_real])
    chr_index = {c: i for i, c in enumerate(g.chr_names)}
    n = len(loci["chr"])
    ichr = np.array([chr_index[c] for c in loci["chr"]], dtype=np.int64)
    cs = g.chr_start.astype(np.int64)[ichr]
    S = np.array(loci["start"], dtype=np.int64) + cs - 1
    E = np.array(loci["end"], dtype=np.int64) + cs - 1
    s0, s1, e0, e1 = (_genome_at(g, x) for x in (S, S + 1, E - 1, E))
    motif = np.zeros(n, dtype=np.int64)
    for code, (a, b, c, d) in enumerate([(2, 3, 0, 2), (1, 3, 0, 1), (2, 1, 0, 2), (1, 3, 2, 1), (0, 3, 0, 1),
                                         (2, 3, 0, 3)], start=1):
        hit = (motif == 0) & (s0 == a) & (s1 == b) & (e0 == c) & (e1 == d)
        motif[hit] = code
    # repeats around the junction: shift left, then right
    Gd = g.G
    dS, dE = cp.asarray(S), cp.asarray(E)
    jjL = cp.zeros(n, dtype=cp.int64)
    live = cp.ones(n, dtype=cp.bool_)
    for _ in range(255):
        ok = live & (jjL <= dS - 1)
        a = Gd[cp.where(ok, dS - 1 - jjL + PAD, 0)]
        b = Gd[cp.where(ok, dE - jjL + PAD, 0)]
        ok &= (a == b) & (a < 4)
        jjL += ok
        live = ok
        if not bool(live.any()):
            break
    jjR = cp.zeros(n, dtype=cp.int64)
    live = cp.ones(n, dtype=cp.bool_)
    for _ in range(255):
        ok = live & (dS + jjR < n_genome_real)
        a = Gd[cp.where(ok, dS + jjR + PAD, 0)]
        b = Gd[cp.where(ok, dE + 1 + jjR + PAD, 0)]
        ok &= (a == b) & (a < 4)
        jjR += ok
        live = ok
        if not bool(live.any()):
            break
    shL = jjL.get()
    shR = jjR.get()
    S = S - shL
    E = E - shL
    strs = loci["str"]
    prio = np.array(loci["priority"], dtype=np.int64)
    shift1 = np.array([0 if c == "+" else n_genome_real if c == "-" else 2 * n_genome_real for c in strs], np.int64)
    order = np.lexsort((E + shift1, S + shift1))  # stable: equal keys keep their order
    kept = []
    for isj in order.tolist():
        if kept:
            isj0 = kept[-1]
        if not kept or S[isj] != S[isj0] or E[isj] != E[isj0]:
            kept.append(isj)
        elif prio[isj] < prio[isj0]:
            pass
        elif (prio[isj] > prio[isj0] or (motif[isj] > 0 and motif[isj0] == 0)
              or ((motif[isj] > 0) == (motif[isj0] > 0) and shL[isj] < shL[isj0])):
            kept[-1] = isj
    kept = np.array(kept, dtype=np.int64)
    k0 = S[kept] + np.where(motif[kept] == 0, 0, shL[kept])
    k1 = E[kept] + np.where(motif[kept] == 0, 0, shL[kept])
    o2 = np.lexsort((k1, k0))
    out_s, out_e, out_m, out_l, out_r, out_str = [], [], [], [], [], []
    o2 = o2.tolist()
    for n2, ii in enumerate(o2):
        isj = int(kept[ii])
        a, b = int(k0[ii]), int(k1[ii])
        if out_s and out_s[-1] == a and out_e[-1] == b:  # same loci on opposite strands
            isj0 = int(kept[o2[n2 - 1]])  # the junction sorted just before, kept or not
            if prio[isj] < prio[isj0]:
                continue
            elif prio[isj] > prio[isj0]:
                for lst in (out_s, out_e, out_m, out_l, out_r, out_str):
                    lst.pop()
            elif out_str[-1] > 0 and strs[isj] == ".":
                continue
            elif out_str[-1] == 0 and strs[isj] != ".":
                for lst in (out_s, out_e, out_m, out_l, out_r, out_str):
                    lst.pop()
            elif out_m[-1] == 0 and motif[isj] == 0:
                out_str[-1] = 0
                continue
            elif (out_m[-1] > 0 and motif[isj] == 0) or (out_m[-1] % 2 == (2 - out_str[-1])):
                continue
            else:
                for lst in (out_s, out_e, out_m, out_l, out_r, out_str):
                    lst.pop()
        m = int(motif[isj])
        st = 1 if strs[isj] == "+" else 2 if strs[isj] == "-" else (0 if m == 0 else 2 - m % 2)
        out_s.append(a)
        out_e.append(b)
        out_m.append(m)
        out_l.append(int(shL[isj]))
        out_r.append(int(shR[isj]))
        out_str.append(st)
    return {
        "start": np.array(out_s, dtype=np.uint64), "end": np.array(out_e, dtype=np.uint64),
        "motif": np.array(out_m, dtype=np.uint8), "shiftL": np.array(out_l, dtype=np.uint8),
        "shiftR": np.array(out_r, dtype=np.uint8), "strand": np.array(out_str, dtype=np.uint8),
    }


def write_sjdb_files(out_dir: Path, sj: dict, g: Genome, overhang: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    strand_char = ".+-"
    with open(out_dir / "sjdbInfo.txt", "w") as f, open(out_dir / "sjdbList.out.tab", "w") as fl:
        f.write(f"{len(sj['start'])}\t{overhang}\n")
        for i in range(len(sj["start"])):
            s, e = int(sj["start"][i]), int(sj["end"][i])
            m, sl, sr, st = int(sj["motif"][i]), int(sj["shiftL"][i]), int(sj["shiftR"][i]), int(sj["strand"][i])
            f.write(f"{s}\t{e}\t{m}\t{sl}\t{sr}\t{st}\n")
            c = int(g.chr_bin_host[s >> g.gChrBinNbits])
            cs = int(g.chr_start[c])
            add = 0 if m > 0 else sl
            fl.write(f"{g.chr_names[c]}\t{s - cs + 1 + add}\t{e - cs + 1 + add}\t{strand_char[st]}\n")


def insert_junctions(g: Genome, loci: dict, overhang: int, out_dir: Path | None = None, save_all: bool = False) -> int:
    """Insert the junctions (with the genome's own) into g, as sjdbInsertJunctions; returns the new junctions."""
    import cupy as cp

    n_real = g.nChrReal
    sjGstart = int(g.chr_start[n_real])
    old = {k: v.copy() for k, v in g.sjdb.items()} if g.sjdbN > 0 else None
    sj = sjdb_prepare(loci, g)
    N = len(sj["start"])
    L = 2 * overhang + 1
    if out_dir is not None:
        write_sjdb_files(out_dir, sj, g, overhang)
    D = sj["start"] - np.uint64(overhang)
    A = sj["end"] + np.uint64(1)
    nonc = sj["motif"] == 0
    D[nonc] += sj["shiftL"][nonc].astype(np.uint64)
    A[nonc] += sj["shiftL"][nonc].astype(np.uint64)
    # the junction sequences: donor, acceptor, spacer; then their reverse complement
    nGsj = L * N
    idx = np.empty((N, L - 1), dtype=np.int64)
    idx[:, :overhang] = D.astype(np.int64)[:, None] + np.arange(overhang)
    idx[:, overhang:] = A.astype(np.int64)[:, None] + np.arange(overhang)
    Gsj = cp.full(2 * nGsj + 1, SPACING_CHAR, dtype=cp.uint8)
    blocks = g.G[cp.asarray(idx + PAD)]
    Gsj[:nGsj].reshape(N, L)[:, : L - 1] = blocks
    fwd = Gsj[:nGsj]
    Gsj[nGsj : 2 * nGsj] = cp.where(fwd < 4, 3 - fwd, fwd)[::-1]
    G1c = cp.where(Gsj < 4, 3 - Gsj, Gsj).astype(cp.uint8)
    # junctions already in the genome, and the new index of each old one
    if old is not None:
        key_old = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(old["start"], old["end"], strict=True))}
    else:
        key_old = {}
    old_of_new = np.array([key_old.get((int(a), int(b)), -1) for a, b in zip(sj["start"], sj["end"], strict=True)],
                          dtype=np.int64)
    n_old = 0 if old is None else len(old["start"])
    oldSJind = np.zeros(max(n_old, 1), dtype=np.uint32)
    for new_i, o in enumerate(old_of_new.tolist()):
        if o >= 0:
            oldSJind[o] = new_i
    sj_new = int((old_of_new < 0).sum())
    # the suffixes to insert: of the new junctions, both strands, not starting with N
    isj = np.arange(2 * N, dtype=np.int64)
    isj1 = np.where(isj < N, isj, 2 * N - 1 - isj)
    newj = old_of_new[isj1] < 0
    cand = (isj[newj][:, None] * L + np.arange(L)[None, :]).reshape(-1)
    cand_d = cp.asarray(cand.astype(np.uint64))
    cand_d = cand_d[Gsj[cand_d] <= 3]
    nc = int(cand_d.size)
    ins = cp.empty(nc, dtype=cp.uint64)
    if nc:
        K.kernel("sjdb_search")(((nc + BLOCK - 1) // BLOCK,), (BLOCK,),
                                (Gsj, G1c, cand_d, np.uint64(nc), np.uint64(L), ins))
    # sort by insertion index, then the suffix (up to its spacer), then the position (funCompareUintAndSuffixes)
    pos = cand_d
    if nc:
        nw = (L + 20) // 21  # 21 bases of 3 bits per word
        words = cp.empty((nw, nc), dtype=cp.uint64)
        K.kernel("sjdb_keys")(((nc + BLOCK - 1) // BLOCK,), (BLOCK,),
                              (Gsj, pos, np.uint64(nc), np.uint64(L), np.uint64(nw), words))
        keys = [pos] + [words[w] for w in range(nw - 1, -1, -1)] + [ins]
        order = cp.lexsort(cp.stack(keys))
        ins, pos = ins[order], pos[order]
        del words, keys
    n_genome_old = g.nGenome
    n_genome_new = sjGstart + nGsj
    n_sa_old = g.nSA
    n_sa_new = n_sa_old + nc
    gsb1 = max(32, int(np.floor(np.log(n_genome_new) / np.log(2))) + 1)
    if gsb1 > g.GstrandBit:
        raise RuntimeError("cannot insert junctions on the fly because of strand GstrandBit problem")
    wl = g.GstrandBit + 1
    sa_bytes = (n_sa_new - 1) * wl // 8 + 8
    SA2 = cp.zeros(sa_bytes + 16, dtype=cp.uint8)
    old_ind_d = cp.asarray(oldSJind)
    old_sjGstart = int(g.chr_start[n_real])  # the old sjdb insert starts there too
    K.kernel("sjdb_sa_old")(((n_sa_old + BLOCK - 1) // BLOCK,), (BLOCK,),
                            (g.SA, np.uint64(n_sa_old), np.uint64(wl), ins, np.uint64(nc), old_ind_d,
                             np.uint64(n_genome_old), np.uint64(n_genome_new), np.uint64(old_sjGstart), np.uint64(L),
                             np.uint64(sj_new * L), SA2))
    if nc:
        K.kernel("sjdb_sa_new")(((nc + BLOCK - 1) // BLOCK,), (BLOCK,),
                                (ins, pos, np.uint64(nc), np.uint64(wl), np.uint64(nGsj), np.uint64(sjGstart),
                                 np.uint64(n_sa_old), SA2))
    # SAi: STAR's update, on a copy (the constants still describe the old genome: nSA, GstrandBit, SAiStart)
    SAi2 = g.SAi.copy()
    if nc:
        # chunks of each level, STAR's loop run on each from a sync point (kernels/insert.cu)
        starts = g.SAiStart.get().astype(np.int64)
        lev, first = [], []
        for iL in range(g.gSAindexNbases):
            f = np.arange(starts[iL], starts[iL + 1], SAI_CHUNK, dtype=np.int64)
            lev.append(np.full(f.size, iL, dtype=np.int64))
            first.append(f)
        lev_d = cp.asarray(np.concatenate(lev).astype(np.uint64))
        first_d = cp.asarray(np.concatenate(first).astype(np.uint64))
        nch = int(lev_d.size)
        sync = cp.empty(nch, dtype=cp.uint64)
        grid = ((nch + BLOCK - 1) // BLOCK,)
        K.kernel("sjdb_sai_sync")(grid, (BLOCK,), (g.SAi, np.uint64(SAI_CHUNK), lev_d, first_d, np.uint64(nch), sync))
        K.kernel("sjdb_sai_chunks")(grid, (BLOCK,), (g.SAi, SAi2, lev_d, first_d, sync, np.uint64(nch), ins, pos,
                                                    np.uint64(nc), Gsj))
        K.kernel("sjdb_sai_n")(((nc + BLOCK - 1) // BLOCK,), (BLOCK,), (SAi2, pos, np.uint64(nc), Gsj))
    # the new genome: the chromosomes, then all the junction sequences
    G2 = cp.full(PAD + n_genome_new + PAD, SPACING_CHAR, dtype=cp.uint8)
    G2[: PAD + sjGstart] = g.G[: PAD + sjGstart]
    G2[PAD + sjGstart : PAD + n_genome_new] = Gsj[:nGsj]
    cp.cuda.Device().synchronize()
    g.set_genome_bytes(G2, n_genome_new)
    g.SA, g.SAi = SA2, SAi2
    g.nSA = n_sa_new
    g.sjdbN = N
    g.sjdbOverhang = overhang
    g.sjGstart = sjGstart
    g.sjdb = {**sj, "D": D, "A": A}
    g.d_sjdb = {k: cp.asarray(v) for k, v in g.sjdb.items()}
    if save_all and out_dir is not None:
        (out_dir / "Genome").write_bytes(G2[PAD : PAD + n_genome_new].get().tobytes())
        (out_dir / "SA").write_bytes(SA2[:sa_bytes].get().tobytes())
        with open(out_dir / "SAindex", "wb") as f:
            f.write(np.uint64(g.gSAindexNbases).tobytes())
            f.write(g.SAiStart.get().astype(np.uint64).tobytes())
            f.write(SAi2[: int(SAi2.size) - 16].get().tobytes())
    return sj_new
