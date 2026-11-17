// Junctions inserted into the genome on the fly (--twopassMode Basic): sjdbBuildIndex of STAR 2.7.2a.
// Ported from STAR 2.7.2a: sjdbBuildIndex.cpp, SuffixArrayFuns.cpp (suffixArraySearch1, compareSeqToGenome1,
// compareRefEnds, funCalcSAi).

// compareRefEnds
__device__ __forceinline__ int compareRefEnds(u64 SAstr, u64 gInsert, bool strG, bool strR) {
    if (strG) {
        return strR ? (SAstr < gInsert ? 1 : -1) : 1;
    } else {
        return strR ? -1 : (gInsert == (u64)-1 ? -1 : (SAstr < gen.nGenome - gInsert ? 1 : -1));
    }
}

// compareSeqToGenome1: s2[0] the sequence, s2[1] its complement; the spacer (5) ends the comparison
__device__ u64 compareSeqToGenome1(const u8* s0, const u8* s1, u64 S, u64 N, u64 L, u64 iSA, bool dirR, u64 gInsert,
                                   int& compRes) {
    i64 ii;
    u64 SAstr = SA_at(iSA);
    bool dirG = (SAstr >> gen.GstrandBit) == 0;
    SAstr &= gen.GstrandMask;
    GenomeRef g = genome();
    if (dirG) {
        const u8* s = s0 + S + L;
        g += SAstr + L;
        for (ii = 0; (u64)ii < N - L; ii++) {
            if (s[ii] != g[ii]) {
                compRes = s[ii] > g[ii] ? 1 : -1;
                return ii + L;
            } else if (s[ii] == GENOME_spacingChar) {
                compRes = compareRefEnds(SAstr, gInsert, dirG, dirR);
                return ii + L;
            }
        }
        return N;
    } else {
        const u8* s = s1 + S + L;
        g += gen.nGenome - 1 - SAstr - L;
        for (ii = 0; (u64)ii < N - L; ii++) {
            if (s[ii] != g[-ii]) {
                int c1 = s[ii], g1 = g[-ii];
                if (c1 < 4) c1 = 3 - c1;
                if (g1 < 4) g1 = 3 - g1;
                compRes = c1 > g1 ? 1 : -1;
                return ii + L;
            } else if (s[ii] == GENOME_spacingChar) {
                compRes = compareRefEnds(SAstr, gInsert, dirG, dirR);
                return ii + L;
            }
        }
        return N;
    }
}

// suffixArraySearch1: the first SA index above the sequence
__device__ u64 suffixArraySearch1(const u8* s0, const u8* s1, u64 S, u64 N, u64 gInsert, bool strR, u64 i1, u64 i2,
                                  u64 L) {
    int compRes;
    u64 L1 = compareSeqToGenome1(s0, s1, S, N, L, i1, strR, gInsert, compRes);
    if (compRes < 0) return 0;
    u64 L2 = compareSeqToGenome1(s0, s1, S, N, L, i2, strR, gInsert, compRes);
    if (compRes > 0) return (u64)-2;
    L = min_(L1, L2);
    u64 i3 = i1, L3 = L1;
    while (i1 + 1 < i2) {
        i3 = medianUint2(i1, i2);
        L3 = compareSeqToGenome1(s0, s1, S, N, L, i3, strR, gInsert, compRes);
        if (L3 == N) return i3;
        if (compRes > 0) {
            i1 = i3;
            L1 = L3;
        } else if (compRes < 0) {
            i2 = i3;
            L2 = L3;
        }
        L = min_(L1, L2);
    }
    return i2;
}

// The insertion index of each new junction suffix: cand[k] = position in Gsj (block isj * sjdbLength + istart)
extern "C" __global__ void sjdb_search(const u8* Gsj, const u8* G1c, const u64* cand, u64 n, u64 sjdbLength,
                                       u64* ind) {
    u64 k = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    u64 p = cand[k];
    u64 isj = p / sjdbLength, istart = p % sjdbLength;
    const u8* s0 = Gsj + isj * sjdbLength;
    const u8* s1 = G1c + isj * sjdbLength;
    ind[k] = suffixArraySearch1(s0, s1, istart, 10000, (u64)-1, true, 0, gen.nSA - 1, 0);
}

__device__ __forceinline__ void packed_or(u8* a, u64 ii, u64 wordLength, u64 x) {
    // writePacked into a zeroed array: OR the bits in, the words are shared with the neighbours
    u64 b = ii * wordLength;
    u64 B = b >> 3;
    u64 v = x << (b & 7);  // below 2^48 for the SA (33..40 bits)
    unsigned long long* w = (unsigned long long*)(a + (B & ~7ULL));
    u64 sh = (B & 7) * 8;
    atomicOr(w, (unsigned long long)(v << sh));
    if (sh) atomicOr(w + 1, (unsigned long long)(v >> (64 - sh)));
}

// The new SA: each old entry at its new place (after the junction suffixes inserted before it), its value moved as
// sjdbBuildIndex moves it. ins: the insertion indices of the new suffixes, sorted (nInd of them).
extern "C" __global__ void sjdb_sa_old(const u8* SAold, u64 nSAold, u64 wordLength, const u64* ins, u64 nInd,
                                       const u32* oldSJind, u64 nGenomeOld, u64 nGenomeNew, u64 sjGstart,
                                       u64 sjdbLength, u64 nGsjNew, u8* SAnew) {
    u64 isa = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (isa >= nSAold) return;
    // the inserted suffixes before this one: those with insertion index <= isa
    u64 lo = 0, hi = nInd;
    while (lo < hi) {
        u64 mid = (lo + hi) >> 1;
        if (ins[mid] <= isa) lo = mid + 1;
        else hi = mid;
    }
    u64 isa2 = isa + lo;
    u64 N2bit = 1ULL << gen.GstrandBit;
    u64 strandMask = ~N2bit;
    u64 ind1 = packed_at(SAold, isa, wordLength);
    if ((ind1 & N2bit) > 0) {
        u64 ind1s = nGenomeOld - (ind1 & strandMask);
        if (ind1s > sjGstart) {
            u64 sj1 = (ind1s - sjGstart) / sjdbLength;
            ind1s += ((u64)oldSJind[sj1] - sj1) * sjdbLength;
            ind1 = (nGenomeNew - ind1s) | N2bit;
        } else {
            ind1 += nGsjNew;
        }
    } else {
        if (ind1 > sjGstart) {
            u64 sj1 = (ind1 - sjGstart) / sjdbLength;
            ind1 += ((u64)oldSJind[sj1] - sj1) * sjdbLength;
        }
    }
    packed_or(SAnew, isa2, wordLength, ind1);
}

// The inserted suffixes, sorted: entry k goes to ins[k] + k
extern "C" __global__ void sjdb_sa_new(const u64* ins, const u64* pos, u64 nInd, u64 wordLength, u64 nGsj,
                                       u64 sjGstart, u64 nSAold, u8* SAnew) {
    u64 k = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nInd) return;
    u64 ind1 = pos[k];
    if (ind1 < nGsj) ind1 += sjGstart;
    else ind1 = (ind1 - nGsj) | (1ULL << gen.GstrandBit);
    packed_or(SAnew, min_(ins[k], nSAold) + k, wordLength, ind1);  // past the last old index: at the end
}

// funCalcSAi: the prefix index of the first iL+1 bases, minus itself when a base is N or the spacer
__device__ __forceinline__ i64 funCalcSAi(const u8* G, u64 iL) {
    i64 ind1 = 0;
    for (u64 iL1 = 0; iL1 <= iL; iL1++) {
        u64 g = G[iL1];
        if (g > 3) return -ind1;
        ind1 <<= 2;
        ind1 += g;
    }
    return ind1;
}

__device__ __forceinline__ void cas_bits(u64* w, u64 mask, u64 v) {
    unsigned long long* p = (unsigned long long*)w;
    unsigned long long old = *p, assumed;
    do {
        assumed = old;
        old = atomicCAS(p, assumed, (assumed & ~mask) | (v & mask));
    } while (old != assumed);
}

__device__ __forceinline__ void packed_write(u8* a, u64 ii, u64 wordLength, u64 x) {
    // writePacked: replace the bits of entry ii; the words at the ends of a level may be shared with another thread
    u64 b = ii * wordLength;
    u64 B = b >> 3;
    u64 S = b & 7;
    u64 mask = ((1ULL << wordLength) - 1) << S;
    u64 v = (x << S) & mask;
    u64* w = (u64*)(a + (B & ~7ULL));
    u64 sh = (B & 7) * 8;
    cas_bits(w, mask << sh, v << sh);
    if (sh && (mask >> (64 - sh))) cas_bits(w + 1, mask >> (64 - sh), v >> (64 - sh));
}

// The SAi update of sjdbBuildIndex, one thread per prefix length (STAR's loop as it is). ins/pos: the sorted inserted
// suffixes (insertion index, position in Gsj).
extern "C" __global__ void sjdb_sai(u8* SAi, const u64* ins, const u64* pos, u64 nInd, const u8* Gsj) {
    u64 iL = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (iL >= gen.gSAindexNbases) return;
    u64 wl = gen.saiWordLength;
    u64 iSJ = 0;
    u64 start = gen.SAiStart[iL];
    u64 ind0 = start - 1;
    for (u64 ii = start; ii < gen.SAiStart[iL + 1]; ii++) {
        u64 iSA1 = packed_at(SAi, ii, wl);
        u64 iSA2 = iSA1 & gen.SAiMarkNmask & gen.SAiMarkAbsentMask;
        if (iSJ < nInd && (iSA1 & gen.SAiMarkAbsentMaskC) > 0) {
            u64 iSJ1 = iSJ;
            i64 ind1 = funCalcSAi(Gsj + pos[iSJ], iL);
            while (ind1 < (i64)(ii - start) && ins[iSJ] - 1 < iSA2) {
                ++iSJ;
                ind1 = funCalcSAi(Gsj + pos[iSJ], iL);
            }
            if (ind1 == (i64)(ii - start)) {
                packed_write(SAi, ii, wl, ins[iSJ] - 1 + iSJ + 1);
                for (u64 ii0 = ind0 + 1; ii0 < ii; ii0++)
                    packed_write(SAi, ii0, wl, (ins[iSJ] - 1 + iSJ + 1) | gen.SAiMarkAbsentMaskC);
                ++iSJ;
                ind0 = ii;
            } else {
                iSJ = iSJ1;
            }
        } else {
            while (iSJ < nInd && ins[iSJ] - 1 + 1 < iSA2) ++iSJ;
            while (iSJ < nInd && ins[iSJ] - 1 + 1 == iSA2) {
                if (funCalcSAi(Gsj + pos[iSJ], iL) >= (i64)(ii - start)) break;
                ++iSJ;
            }
            packed_write(SAi, ii, wl, iSA1 + iSJ);
            for (u64 ii0 = ind0 + 1; ii0 < ii; ii0++) packed_write(SAi, ii0, wl, (iSA2 + iSJ) | gen.SAiMarkAbsentMaskC);
            ind0 = ii;
        }
    }
}

// The N marks: for each inserted suffix with N (or the spacer) in its first gSAindexNbases bases, the prefixes that
// end there get SAiMarkN on the last present index before them (sjdbBuildIndex, after the SAi update)
extern "C" __global__ void sjdb_sai_n(u8* SAi, const u64* pos, u64 nInd, const u8* Gsj) {
    u64 isj = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (isj >= nInd) return;
    u64 wl = gen.saiWordLength;
    i64 ind1 = 0;
    for (u64 iL = 0; iL < gen.gSAindexNbases; iL++) {
        u64 g = Gsj[pos[isj] + iL];
        ind1 <<= 2;
        if (g > 3) {
            for (u64 iL1 = iL; iL1 < gen.gSAindexNbases; iL1++) {
                ind1 += 3;
                i64 ind2 = (i64)gen.SAiStart[iL1] + ind1;
                for (; ind2 >= 0; ind2--)
                    if ((packed_at(SAi, (u64)ind2, wl) & gen.SAiMarkAbsentMaskC) == 0) break;
                // OR the mark bit in (several suffixes may mark the same index)
                u64 b = (u64)ind2 * wl + (gen.GstrandBit + 1);
                atomicOr((unsigned int*)(SAi + ((b >> 3) & ~3ULL)), 1u << (((b >> 3) & 3) * 8 + (b & 7)));
                ind1 <<= 2;
            }
            break;
        } else {
            ind1 += g;
        }
    }
}

// Sort keys of the inserted suffixes (funCompareUintAndSuffixes): their bases up to the first spacer, 3 bits each, 21
// per word, most significant first; nothing after the spacer counts
extern "C" __global__ void sjdb_keys(const u8* Gsj, const u64* pos, u64 n, u64 L, u64 nw, u64* words) {
    u64 k = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const u8* s = Gsj + pos[k];
    bool ended = false;
    for (u64 w = 0; w < nw; w++) {
        u64 v = 0;
        for (u64 c = 0; c < 21; c++) {
            u64 i = w * 21 + c;
            u64 ch = 0;
            if (!ended && i < L) {
                ch = s[i];
                if (ch == GENOME_spacingChar) ended = true;
            }
            v = (v << 3) | ch;
        }
        words[w * n + k] = v;
    }
}

// The SAi update in parallel. After STAR's loop handles an index present in the old SAi, its state is a function of
// that index alone: ind0 = ii, and iSJ = the first inserted suffix with insertion index iSA2 whose prefix code is not
// below ii - start (or the end of those) - every suffix the loop passed before has a smaller code. So each level is cut
// into chunks: a chunk starts after its first present index (its sync point) with that state, and runs STAR's loop up
// to the sync point of the next chunk, included. SAold is read, SAnew written (a copy).
extern "C" __global__ void sjdb_sai_sync(const u8* SAold, u64 chunk, const u64* chunk_level, const u64* chunk_first,
                                         u64 nchunks, u64* sync) {
    u64 c = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nchunks) return;
    u64 iL = chunk_level[c];
    u64 end = gen.SAiStart[iL + 1];
    u64 ii = chunk_first[c];
    while (ii < end && (packed_at(SAold, ii, gen.saiWordLength) & gen.SAiMarkAbsentMaskC) != 0) ii++;
    sync[c] = ii;  // end: no present index from the chunk on
}

__device__ void sai_step(const u8* SAold, u8* SAi, u64 iL, u64 start, u64 ii, u64& iSJ, u64& ind0, const u64* ins,
                         const u64* pos, u64 nInd, const u8* Gsj) {
    u64 wl = gen.saiWordLength;
    u64 iSA1 = packed_at(SAold, ii, wl);
    u64 iSA2 = iSA1 & gen.SAiMarkNmask & gen.SAiMarkAbsentMask;
    if (iSJ < nInd && (iSA1 & gen.SAiMarkAbsentMaskC) > 0) {
        u64 iSJ1 = iSJ;
        i64 ind1 = funCalcSAi(Gsj + pos[iSJ], iL);
        while (ind1 < (i64)(ii - start) && ins[iSJ] - 1 < iSA2) {
            ++iSJ;
            ind1 = funCalcSAi(Gsj + pos[iSJ], iL);
        }
        if (ind1 == (i64)(ii - start)) {
            packed_write(SAi, ii, wl, ins[iSJ] - 1 + iSJ + 1);
            for (u64 ii0 = ind0 + 1; ii0 < ii; ii0++)
                packed_write(SAi, ii0, wl, (ins[iSJ] - 1 + iSJ + 1) | gen.SAiMarkAbsentMaskC);
            ++iSJ;
            ind0 = ii;
        } else {
            iSJ = iSJ1;
        }
    } else {
        while (iSJ < nInd && ins[iSJ] - 1 + 1 < iSA2) ++iSJ;
        while (iSJ < nInd && ins[iSJ] - 1 + 1 == iSA2) {
            if (funCalcSAi(Gsj + pos[iSJ], iL) >= (i64)(ii - start)) break;
            ++iSJ;
        }
        packed_write(SAi, ii, wl, iSA1 + iSJ);
        for (u64 ii0 = ind0 + 1; ii0 < ii; ii0++) packed_write(SAi, ii0, wl, (iSA2 + iSJ) | gen.SAiMarkAbsentMaskC);
        ind0 = ii;
    }
}

extern "C" __global__ void sjdb_sai_chunks(const u8* SAold, u8* SAi, const u64* chunk_level, const u64* chunk_first,
                                           const u64* sync, u64 nchunks, const u64* ins, const u64* pos, u64 nInd,
                                           const u8* Gsj) {
    u64 c = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nchunks) return;
    u64 iL = chunk_level[c];
    u64 start = gen.SAiStart[iL];
    u64 end = gen.SAiStart[iL + 1];
    bool first = chunk_first[c] == start;
    if (!first && (sync[c] >= end || sync[c] == sync[c - 1])) return;  // no sync point of its own
    u64 iSJ, ind0, ii;
    if (first) {
        iSJ = 0;
        ind0 = start - 1;
        ii = start;
    } else {
        // the state after the sync point
        u64 p = sync[c];
        u64 iSA2 = packed_at(SAold, p, gen.saiWordLength) & gen.SAiMarkNmask & gen.SAiMarkAbsentMask;
        u64 lo = 0, hi = nInd;
        while (lo < hi) {  // first insertion index >= iSA2
            u64 mid = (lo + hi) >> 1;
            if (ins[mid] < iSA2) lo = mid + 1;
            else hi = mid;
        }
        iSJ = lo;
        while (iSJ < nInd && ins[iSJ] == iSA2 && funCalcSAi(Gsj + pos[iSJ], iL) < (i64)(p - start)) ++iSJ;
        ind0 = p;
        ii = p + 1;
    }
    // up to the next chunk's sync point (included), or the end of the level
    u64 last = end - 1;
    for (u64 d = c + 1; d < nchunks && chunk_level[d] == iL; d++) {
        if (sync[d] < end && sync[d] != sync[c]) {
            last = sync[d];
            break;
        }
    }
    for (; ii <= last; ii++) sai_step(SAold, SAi, iL, start, ii, iSJ, ind0, ins, pos, nInd, Gsj);
}

// --genomeFastaFiles at the mapping step: Genome::insertSequences / insertSeqSA of STAR 2.7.2a. The nG1 bases of
// the new sequences go after the chromosomes (at nG), before the nG2 bases of the junction insert.

// The SA values moved for the inserted bases, in place
extern "C" __global__ void seq_sa_shift(u8* SA, u64 nSA, u64 wl, u64 nG, u64 nG1, u64 nG2) {
    u64 isa = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (isa >= nSA) return;
    u64 N2bit = 1ULL << (wl - 1);
    u64 v = packed_at(SA, isa, wl);
    bool mv = (v & N2bit) ? ((v & ~N2bit) >= nG2) : (v >= nG);
    if (mv) packed_write(SA, isa, wl, v + nG1);
}

// The insertion index of each suffix of the new sequences: s0 the sequences then their reverse complement, s1 the
// complement of s0; cand: the starts (bases only)
extern "C" __global__ void seq_search(const u8* s0, const u8* s1, const u64* cand, u64 n, u64 nG1, u64 nG,
                                      u64* ind) {
    u64 k = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    u64 ii = cand[k];
    ind[k] = suffixArraySearch1(s0, s1, ii, 10000, nG, ii < nG1, 0, gen.nSA - 1, 0);
}

// The new SA: each old entry after the inserted suffixes with an insertion index <= its own
extern "C" __global__ void seq_sa_old(const u8* SAold, u64 nSAold, u64 wl, const u64* ins, u64 nInd, u8* SAnew) {
    u64 isa = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (isa >= nSAold) return;
    u64 lo = 0, hi = nInd;
    while (lo < hi) {
        u64 mid = (lo + hi) >> 1;
        if (ins[mid] <= isa) lo = mid + 1;
        else hi = mid;
    }
    packed_or(SAnew, isa + lo, wl, packed_at(SAold, isa, wl));
}

// The inserted suffixes, sorted: entry k at ins[k] + k (past the last old index: at the end)
extern "C" __global__ void seq_sa_new(const u64* ins, const u64* pos, u64 nInd, u64 wl, u64 nG, u64 nG1, u64 nG2,
                                      u64 nSAold, u8* SAnew) {
    u64 k = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nInd) return;
    u64 p = pos[k];
    u64 v = p < nG1 ? p + nG : ((p - nG1 + nG2) | (1ULL << (wl - 1)));
    packed_or(SAnew, min_(ins[k], nSAold) + k, wl, v);
}

// SA entries [i0, i0 + m) as positions in the doubled genome (the reverse strand after the nGenome bases)
extern "C" __global__ void sa_unpack_g2(const u8* SA, u64 i0, u64 m, u64 wl, u64 nGenome, u64* out) {
    u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    u64 N2bit = 1ULL << (wl - 1);
    u64 v = packed_at(SA, i0 + j, wl);
    out[j] = (v & N2bit) ? nGenome + (v & ~N2bit) : v;
}
