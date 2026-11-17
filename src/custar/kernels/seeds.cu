// Seeding: ReadAlign::mapOneRead up to stitchPieces (qualitySplit, maxMappableLength2strands, storeAligns),
// one thread per read. Ported from STAR 2.7.2a: ReadAlign_mapOneRead.cpp, ReadAlign_maxMappableLength2strands.cpp,
// SuffixArrayFuns.cpp, ReadAlign_storeAligns.cpp, SequenceFuns.cpp (qualitySplit).

struct PieceC {  // one row of PC
    u64 SAstart, SAend;
    u32 rStart, Length, Nrep;
    u8 Dir, iFrag, pad0, pad1;
};

struct SeedOut {  // per read, what the later stages and the statistics need
    u64 nA;
    u64 multNmin, multNminL, uniqLmax;
    u32 nP, Nsplit;
    u32 mapMarker;  // 0, or the MARKER_ of a read that does not reach stitchPieces
    u32 overflow;   // more pieces than the capacity of this pass
    u64 anchorLoci; // sum of Nrep over the anchor pieces: an upper bound of the windows (x2 inside the sjdb insert)
};

// compareSeqToGenome: identity length of the read from S (direction dirR) with the suffix SA[iSA], from L on
__device__ u64 compareSeqToGenome(const u8* s0, const u8* s1, u64 S, u64 N, u64 L, u64 iSA, bool dirR, bool& compRes) {
    u64 SAstr = SA_at(iSA);
    bool dirG = (SAstr >> gen.GstrandBit) == 0;
    SAstr &= gen.GstrandMask;
    GenomeRef g = genome();
    i64 ii;
    if (dirR && dirG) {
        const u8* s = s0 + S + L;
        g += SAstr + L;
        for (ii = 0; (u64)ii < N - L; ii++) {
            if (s[ii] != g[ii]) {
                compRes = s[ii] > g[ii];
                return ii + L;
            }
        }
        return N;
    } else if (dirR && !dirG) {
        const u8* s = s1 + S + L;
        g += gen.nGenome - 1 - SAstr - L;
        for (ii = 0; (u64)ii < N - L; ii++) {
            if (s[ii] != g[-ii]) {
                compRes = !(s[ii] > g[-ii] || g[-ii] > 3);
                return ii + L;
            }
        }
        return N;
    } else if (!dirR && dirG) {
        const u8* s = s1 + S - L;
        g += SAstr + L;
        for (ii = 0; (u64)ii < N - L; ii++) {
            if (s[-ii] != g[ii]) {
                compRes = s[-ii] > g[ii];
                return ii + L;
            }
        }
        return N;
    } else {
        const u8* s = s0 + S - L;
        g += gen.nGenome - 1 - SAstr - L;
        for (ii = 0; (u64)ii < N - L; ii++) {
            if (s[-ii] != g[-ii]) {
                compRes = !(s[-ii] > g[-ii] || g[-ii] > 3);
                return ii + L;
            }
        }
        return N;
    }
}

__device__ __forceinline__ u64 medianUint2(u64 a, u64 b) { return a / 2 + b / 2 + (a % 2 + b % 2) / 2; }

__device__ u64 findMultRange(const u8* s0, const u8* s1, u64 i3, u64 L3, u64 i1, u64 L1, u64 i1a, u64 L1a, u64 i1b,
                             u64 L1b, bool dirR, u64 S) {
    bool compRes;
    if (L1 < L3) {
        L1b = L1;
        i1b = i1;
        i1a = i3;
    } else {
        if (L1a < L1) {
            L1b = L1a;
            i1b = i1a;
            i1a = i1;
        }
    }
    while ((i1b + 1 < i1a) | (i1b > i1a + 1)) {
        u64 i1c = medianUint2(i1a, i1b);
        u64 L1c = compareSeqToGenome(s0, s1, S, L3, L1b, i1c, dirR, compRes);
        if (L1c == L3) {
            i1a = i1c;
        } else {
            i1b = i1c;
            L1b = L1c;
        }
    }
    return i1a;
}

__device__ u64 maxMappableLength(const u8* s0, const u8* s1, u64 S, u64 N, u64 i1, u64 i2, bool dirR, u64& L,
                                 u64* indStartEnd) {
    bool compRes;
    u64 L1, L2, i3, L3, L1a, L1b, L2a, L2b, i1a, i1b, i2a, i2b;
    L1 = compareSeqToGenome(s0, s1, S, N, L, i1, dirR, compRes);
    L2 = compareSeqToGenome(s0, s1, S, N, L, i2, dirR, compRes);
    L = min_(L1, L2);
    L1a = L1; L1b = L1; i1a = i1; i1b = i1;
    L2a = L2; L2b = L2; i2a = i2; i2b = i2;
    i3 = i1; L3 = L1;
    while (i1 + 1 < i2) {
        i3 = medianUint2(i1, i2);
        L3 = compareSeqToGenome(s0, s1, S, N, L, i3, dirR, compRes);
        if (L3 == N) break;
        if (compRes) {
            if (L3 > L1) {
                L1b = L1a; L1a = L1; i1b = i1a; i1a = i1;
            }
            i1 = i3; L1 = L3;
        } else {
            if (L3 > L2) {
                L2b = L2a; L2a = L2; i2b = i2a; i2a = i2;
            }
            i2 = i3; L2 = L3;
        }
        L = min_(L1, L2);
    }
    if (L3 < N) {
        if (L1 > L2) {
            i3 = i1; L3 = L1;
        } else {
            i3 = i2; L3 = L2;
        }
    }
    i1 = findMultRange(s0, s1, i3, L3, i1, L1, i1a, L1a, i1b, L1b, dirR, S);
    i2 = findMultRange(s0, s1, i3, L3, i2, L2, i2a, L2a, i2b, L2b, dirR, S);
    L = L3;
    indStartEnd[0] = i1;
    indStartEnd[1] = i2;
    return i2 - i1 + 1;
}

struct SeedState {
    PieceC* PC;
    u64 cap;
    u64 nP, nA;
    u64 multNmin, multNminL, uniqLmax, uniqLmaxInd, multLmax, multLmaxN, multNmax, multNmaxL, storedLmin;
    u64 anchorLoci;
    bool overflow;
};

__device__ void storeAligns(SeedState& st, u64 iDir, u64 Shift, u64 Nrep, u64 L, const u64* indStartEnd, u64 iFrag) {
    if (Nrep > par.seedMultimapNmax) {
        if (Nrep < st.multNmin || st.multNmin == 0) {
            st.multNmin = Nrep;
            st.multNminL = L;
        }
        return;
    }
    st.nA += Nrep;
    u64 rStart = iDir == 0 ? Shift : Shift + 1 - L;
    int iP;
    for (iP = (int)st.nP - 1; iP >= 0; iP--) {
        if (st.PC[iP].rStart <= rStart) {
            if ((st.PC[iP].rStart == rStart) && st.PC[iP].Length < L) continue;
            if ((st.PC[iP].rStart == rStart) && st.PC[iP].Length == L) return;
            break;
        }
    }
    iP = iP + 1;
    if (st.nP + 1 > st.cap) {  // custar: no room in this pass, the read goes to the next one
        st.overflow = true;
        return;
    }
    for (int ii = (int)st.nP - 1; ii >= iP; ii--) st.PC[ii + 1] = st.PC[ii];
    st.nP++;
    PieceC p;
    p.rStart = (u32)rStart;
    p.Length = (u32)L;
    p.Dir = (u8)iDir;
    p.Nrep = (u32)Nrep;
    p.SAstart = indStartEnd[0];
    p.SAend = indStartEnd[1];
    p.iFrag = (u8)iFrag;
    p.pad0 = 0;
    p.pad1 = 0;
    st.PC[iP] = p;
    if (Nrep <= par.winAnchorMultimapNmax) st.anchorLoci += Nrep;
    if (L < st.storedLmin) L = st.storedLmin;
    if (Nrep == 1) {
        if (L > st.uniqLmax) {
            st.uniqLmax = L;
            st.uniqLmaxInd = st.nP - 1;
        }
    } else {
        if (Nrep < st.multNmin || st.multNmin == 0) {
            st.multNmin = Nrep;
            st.multNminL = L;
        }
        if (L > st.multLmax) {
            st.multLmax = L;
            st.multLmaxN = Nrep;
        }
        if (Nrep > st.multNmax) {
            st.multNmax = Nrep;
            st.multNmaxL = L;
        }
    }
}

__device__ u64 maxMappableLength2strands(SeedState& st, const u8* s0, const u8* s1, u64 pieceStartIn,
                                         u64 pieceLengthIn, u64 iDir, u64& maxLbest, u64 iFrag) {
    u64 Nrep = 0, indStartEnd[2], maxL;
    u64 NrepAll[MAX_SPARSE_D], indStartEndAll[MAX_SPARSE_D][2], maxLall[MAX_SPARSE_D];
    maxLbest = 0;
    bool dirR = iDir == 0;
    u64 nDist = min_(pieceLengthIn, gen.gSAsparseD);
    for (u64 iDist = 0; iDist < nDist; iDist++) {
        u64 pieceStart;
        u64 pieceLength = pieceLengthIn - iDist;
        u64 Lmax = min_(gen.gSAindexNbases, pieceLength);
        u64 ind1 = 0;
        if (dirR) {
            pieceStart = pieceStartIn + iDist;
            for (u64 ii = 0; ii < Lmax; ii++) {
                ind1 <<= 2ULL;
                ind1 += (u64)s0[pieceStart + ii];
            }
        } else {
            pieceStart = pieceStartIn - iDist;
            for (u64 ii = 0; ii < Lmax; ii++) {
                ind1 <<= 2ULL;
                ind1 += (u64)(3 - s0[pieceStart - ii]);
            }
        }
        u64 iSA1 = 0, iSA2;
        u64 Lind = Lmax;
        while (Lind > 0) {
            iSA1 = SAi_at(gen.SAiStart[Lind - 1] + ind1);
            if ((iSA1 & gen.SAiMarkAbsentMaskC) == 0) break;
            --Lind;
            ind1 = ind1 >> 2;
        }
        if (gen.SAiStart[Lind - 1] + ind1 + 1 < gen.SAiStart[Lind]) {
            iSA2 = ((SAi_at(gen.SAiStart[Lind - 1] + ind1 + 1) & gen.SAiMarkNmask) & gen.SAiMarkAbsentMask) - 1;
        } else {
            iSA2 = gen.nSA - 1;
        }
        if (Lind < gen.gSAindexNbases && (iSA1 & gen.SAiMarkNmaskC) == 0) {
            indStartEnd[0] = iSA1;
            indStartEnd[1] = iSA2;
            Nrep = indStartEnd[1] - indStartEnd[0] + 1;
            maxL = Lind;
        } else if (iSA1 == iSA2) {
            indStartEnd[0] = indStartEnd[1] = iSA1;
            Nrep = 1;
            bool comparRes;
            maxL = compareSeqToGenome(s0, s1, pieceStart, pieceLength, Lind, iSA1, dirR, comparRes);
        } else {
            if ((iSA1 & gen.SAiMarkNmaskC) == 0) {
                maxL = Lind;
            } else {
                maxL = 0;
            }
            Nrep = maxMappableLength(s0, s1, pieceStart, pieceLength, iSA1 & gen.SAiMarkNmask, iSA2, dirR, maxL,
                                     indStartEnd);
        }
        if (maxL + iDist > maxLbest) maxLbest = maxL + iDist;
        NrepAll[iDist] = Nrep;
        indStartEndAll[iDist][0] = indStartEnd[0];
        indStartEndAll[iDist][1] = indStartEnd[1];
        maxLall[iDist] = maxL;
    }
    for (u64 iDist = 0; iDist < nDist; iDist++) {
        if ((maxLall[iDist] + iDist) == maxLbest) {
            storeAligns(st, iDir, (dirR ? pieceStartIn + iDist : pieceStartIn - iDist), NrepAll[iDist], maxLall[iDist],
                        indStartEndAll[iDist], iFrag);
        }
    }
    return Nrep;
}

// qualitySplit with STAR's qualities: 1 for ACGT, 0 otherwise, and Qsplit 0, so the good regions are the runs of ACGT
__device__ u64 qualitySplit(const u8* r, u64 L, u64 maxNsplit, u64 minLsplit, u64 (*splitR)[3]) {
    u64 iR = 0, iS = 0, iR1, LgoodMin = 0, iFrag = 0;
    while ((iR < L) & (iS < maxNsplit)) {
        while ((iR < L) && (r[iR] > 3)) {
            if (r[iR] == MARK_FRAG_SPACER_BASE) iFrag++;
            iR++;
        }
        if (iR == L) break;
        iR1 = iR;
        while (iR < L && r[iR] <= 3) iR++;
        if ((iR - iR1) > LgoodMin) LgoodMin = iR - iR1;
        if ((iR - iR1) < minLsplit) continue;
        splitR[iS][0] = iR1;
        splitR[iS][1] = iR - iR1;
        splitR[iS][2] = iFrag;
        iS++;
    }
    if (iS == 0) splitR[0][1] = LgoodMin;
    return iS;
}

// R0: Read1[0] of every read (mate 1, spacer, reverse complement of mate 2), R1: Read1[1] (its complement)
// rows: the reads to seed (all when null); PC of read t at PCall + pcoff[t], room for pcoff[t+1] - pcoff[t]
extern "C" __global__ void seed_reads(const u8* R0, const u8* R1, const u64* roff, const u32* Lreads,
                                      const u32* rows, int n, PieceC* PCall, const u64* pcoff, SeedOut* out) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    u32 t = rows ? rows[k] : (u32)k;
    const u8* s0 = R0 + roff[t];
    const u8* s1 = R1 + roff[t];
    u64 Lread = Lreads[t];
    SeedState st;
    st.PC = PCall + pcoff[t];
    st.cap = pcoff[t + 1] - pcoff[t];
    st.nP = 0; st.nA = 0;
    st.multNmin = 0; st.multNminL = 0; st.uniqLmax = 0; st.uniqLmaxInd = 0; st.multLmax = 0; st.multLmaxN = 0;
    st.multNmax = 0; st.multNmaxL = 0; st.storedLmin = 0; st.anchorLoci = 0;
    st.overflow = false;

    u64 splitR[16][3];
    u64 Nsplit = Lread > 0 ? qualitySplit(s0, Lread, par.maxNsplit, par.seedSplitMin, splitR) : 0;
    u64 seedSearchStartLmax = min_(par.seedSearchStartLmax, (u64)(par.seedSearchStartLmaxOverLread * (double)(Lread - 1)));
    for (u64 ip = 0; ip < Nsplit && !st.overflow; ip++) {
        u64 Nstart = par.seedSearchStartLmax > 0 && seedSearchStartLmax < splitR[ip][1]
                         ? splitR[ip][1] / seedSearchStartLmax + 1 : 1;
        u64 Lstart = splitR[ip][1] / Nstart;
        bool flagDirMap = true;
        for (u64 iDir = 0; iDir < 2; iDir++) {
            u64 Lmapped, L;
            for (u64 istart = 0; istart < Nstart; istart++) {
                if (flagDirMap || istart > 0) {
                    Lmapped = 0;
                    while (istart * Lstart + Lmapped + par.minLmap < splitR[ip][1]) {
                        u64 Shift = iDir == 0 ? (splitR[ip][0] + istart * Lstart + Lmapped)
                                              : (splitR[ip][0] + splitR[ip][1] - istart * Lstart - 1 - Lmapped);
                        u64 seedLength = splitR[ip][1] - Lmapped - istart * Lstart;
                        maxMappableLength2strands(st, s0, s1, Shift, seedLength, iDir, L, splitR[ip][2]);
                        if (iDir == 0 && istart == 0 && Lmapped == 0 && Shift + L == splitR[ip][1]) flagDirMap = false;
                        Lmapped += L;
                    }
                }
                if (par.seedSearchLmax > 0) {
                    u64 Shift = iDir == 0 ? (splitR[ip][0] + istart * Lstart)
                                          : (splitR[ip][0] + splitR[ip][1] - istart * Lstart - 1);
                    u64 seedLength = min_(par.seedSearchLmax,
                                          iDir == 0 ? (splitR[ip][0] + splitR[ip][1] - Shift) : (Shift + 1));
                    maxMappableLength2strands(st, s0, s1, Shift, seedLength, iDir, L, splitR[ip][2]);
                }
            }
        }
    }
    SeedOut o;
    o.nA = st.nA;
    o.multNmin = st.multNmin;
    o.multNminL = st.multNminL;
    o.uniqLmax = st.uniqLmax;
    o.nP = (u32)st.nP;
    o.Nsplit = (u32)Nsplit;
    o.overflow = st.overflow ? 1 : 0;
    o.anchorLoci = st.anchorLoci;
    u32 marker = 0;
    if (Lread < par.outFilterMatchNmin) marker = MARKER_READ_TOO_SHORT;
    else if (Nsplit == 0) marker = MARKER_NO_GOOD_PIECES;
    else if (st.nA == 0) marker = MARKER_ALL_PIECES_EXCEED_seedMultimapNmax;
    o.mapMarker = marker;
    out[t] = o;
}
