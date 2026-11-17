// Stitching: the transcripts of each window (the second part of ReadAlign::stitchPieces), one thread per window.
// Ported from STAR 2.7.2a: stitchWindowAligns.cpp, stitchAlignToTranscript.cpp, extendAlign.cpp, blocksOverlap.cpp,
// binarySearch2.cpp, Transcript.cpp.
//
// stitchWindowAligns is a recursion over the aligns of the window, each included or not, and it copies the
// transcript at each level. Here the recursion is a loop over an explicit stack, and each level keeps only the
// fields of the transcript that including an align may change, to put them back before the branch without it.

#define EX_R 0
#define EX_G 1
#define EX_L 2
#define EX_iFrag 3
#define EX_sjA 4

struct Tr {
    u64 exG[MAX_N_EXONS];
    u32 exR[MAX_N_EXONS], exL[MAX_N_EXONS], exSjA[MAX_N_EXONS];
    u32 shiftSJ[MAX_N_EXONS][2];
    signed char canonSJ[MAX_N_EXONS];
    u8 sjAnnot[MAX_N_EXONS], sjStr[MAX_N_EXONS], exFrag[MAX_N_EXONS];
    u32 intronMotifs[3];
    u32 nExons;
    u64 rStart, roStart, rLength, gStart, gLength, cStart;
    u64 nMatch, nMM, mappedLength, extendL;
    u64 nGap, lGap, nDel, nIns, lDel, lIns, nUnique, nAnchor;
    int maxScore, iFrag;
    u32 Chr, Str, roStr;
    u8 sjMotifStrand, primaryFlag, pad0, pad1;
};

// alignEndsType.ext[imate][end]
__device__ __forceinline__ bool ext_end(u64 imate, int end) { return (par.alignEndsExt >> (imate * 2 + end)) & 1; }

__device__ __forceinline__ void tr_reset(Tr& t) {
    t.extendL = 0;
    t.primaryFlag = 0;
    t.rStart = 0; t.roStart = 0; t.rLength = 0; t.gStart = 0; t.gLength = 0;
    t.maxScore = 0;
    t.nMatch = 0;
    t.nMM = 0;
    t.nGap = 0; t.lGap = 0; t.lDel = 0; t.lIns = 0; t.nDel = 0; t.nIns = 0;
    t.nUnique = t.nAnchor = 0;
}

// Transcript::add with a transcript that only has extendL, maxScore, nMatch, nMM (extendAlign's output)
struct Ext {
    u64 extendL, nMatch, nMM;
    int maxScore;
};

__device__ __forceinline__ void tr_add(Tr& t, const Ext& e) {
    t.maxScore += e.maxScore;
    t.nMatch += e.nMatch;
    t.nMM += e.nMM;
}

// extendAlign: R and G are moved to rStart and gStart; Local (extendToEnd false) or EndToEnd
__device__ bool extendAlign(const u8* R, GenomeRef G, u64 rStart, u64 gStart, int dR, int dG, u64 L, u64 Lprev,
                            u64 nMMprev, u64 nMMmax, double pMMmax, bool extendToEnd, Ext& trA) {
    int iS, iG;
    int Score = 0, nMatch = 0, nMM = 0;
    trA.maxScore = 0;
    R = R + rStart;
    G = G + gStart;
    if (extendToEnd) {
        int iExt;
        for (iExt = 0; iExt < (int)L; iExt++) {
            iS = dR * iExt;
            iG = dG * iExt;
            if ((gStart + iG) == (u64)(-1) || G[iG] == 5) {
                trA.extendL = 0;
                trA.maxScore = -999999999;
                trA.nMatch = 0;
                trA.nMM = nMMmax + 1;
                return true;
            }
            if (R[iS] == MARK_FRAG_SPACER_BASE) break;
            if (R[iS] > 3 || G[iG] > 3) continue;
            if (G[iG] == R[iS]) {
                nMatch++;
                Score += scoreMatch;
            } else {
                nMM++;
                Score -= scoreMatch;
            }
        }
        if (iExt > 0) {
            trA.extendL = iExt;
            trA.maxScore = Score;
            trA.nMatch = nMatch;
            trA.nMM = nMM;
            return true;
        }
        return false;
    }
    for (int i = 0; i < (int)L; i++) {
        iS = dR * i;
        iG = dG * i;
        if ((gStart + iG) == (u64)(-1) || G[iG] == 5 || R[iS] == MARK_FRAG_SPACER_BASE) break;
        if (R[iS] > 3 || G[iG] > 3) continue;
        if (G[iG] == R[iS]) {
            nMatch++;
            Score += scoreMatch;
            if (Score > trA.maxScore) {
                if (nMM + nMMprev <= min_(pMMmax * double(Lprev + i + 1), double(nMMmax))) {
                    trA.extendL = i + 1;
                    trA.maxScore = Score;
                    trA.nMatch = nMatch;
                    trA.nMM = nMM;
                }
            }
        } else {
            if (nMM + nMMprev >= min_(pMMmax * double(Lprev + L), double(nMMmax))) break;
            nMM++;
            Score -= scoreMatch;
        }
    }
    return trA.extendL > 0;
}

__device__ int binarySearch2(u64 x, u64 y, const u64* X, const u64* Y, int N) {
    if (N == 0 || x > X[N - 1] || x < X[0]) return -1;
    int i1 = 0, i2 = N - 1, i3 = N / 2;
    while (i2 > i1 + 1) {
        i3 = (i1 + i2) / 2;
        if (X[i3] > x) i2 = i3;
        else i1 = i3;
    }
    if (x == X[i1]) i3 = i1;
    else if (x == X[i2]) i3 = i2;
    else return -1;
    for (int jj = i3; jj >= 0; jj--) {
        if (x != X[jj]) break;
        else if (y == Y[jj]) return jj;
    }
    for (int jj = i3; jj < N; jj++) {
        if (x != X[jj]) return -1;
        else if (y == Y[jj]) return jj;
    }
    return -2;
}

struct ReadCtx {
    const u8* R;  // Read1[0] or Read1[2] (roStr)
    u64 Lread;
    u64 readLength[2];
    u64 outFilterMismatchNmaxTotal;
};

// stitchAlignToTranscript
__device__ int stitchAlignToTranscript(u64 rAend, u64 gAend, u64 rBstart, u64 gBstart, u64 L, u64 iFragB, u64 sjAB,
                                       const ReadCtx& rc, Tr* trA) {
    const u64 outFilterMismatchNmaxTotal = rc.outFilterMismatchNmaxTotal;
    if (trA->nExons >= MAX_N_EXONS) return -1000010;
    GenomeRef G = genome();
    const u8* R = rc.R;
    int Score = 0;
    u32 last = trA->nExons - 1;
    if (sjAB != ((u64)-1) && (u64)(i64)(int)trA->exSjA[last] == sjAB && trA->exFrag[last] == iFragB &&
        rBstart == rAend + 1 && gAend + 1 < gBstart) {
        if (gen.sjdbMotif[sjAB] == 0 && (L <= gen.sjdbShiftRight[sjAB] || trA->exL[last] <= gen.sjdbShiftLeft[sjAB]))
            return -1000006;
        u32 ne = trA->nExons;
        trA->exL[ne] = (u32)L;
        trA->exR[ne] = (u32)rBstart;
        trA->exG[ne] = gBstart;
        trA->canonSJ[last] = (signed char)gen.sjdbMotif[sjAB];
        trA->shiftSJ[last][0] = gen.sjdbShiftLeft[sjAB];
        trA->shiftSJ[last][1] = gen.sjdbShiftRight[sjAB];
        trA->sjAnnot[last] = 1;
        trA->sjStr[last] = gen.sjdbStrand[sjAB];
        trA->nExons++;
        trA->nMatch += L;
        for (u64 ii = rBstart; ii < rBstart + L; ii++) Score += scoreMatch;
        Score += par.sjdbScore;
    } else {
        trA->sjAnnot[last] = 0;
        trA->sjStr[last] = 0;
        if (trA->exFrag[last] == iFragB) {
            u64 gBend = gBstart + L - 1;
            u64 rBend = rBstart + L - 1;
            if (rBend <= rAend) return -1000001;
            if (gBend <= gAend && trA->exFrag[last] == iFragB) return -1000002;
            if (rBstart <= rAend) {
                gBstart += rAend - rBstart + 1;
                rBstart = rAend + 1;
                L = rBend - rBstart + 1;
            }
            for (u64 ii = rBstart; ii <= rBend; ii++) Score += scoreMatch;
            int gGap = (int)(gBstart - gAend - 1);
            int rGap = (int)(rBstart - rAend - 1);
            u64 nMatch = L;
            u64 nMM = 0;
            u64 Del = 0, Ins = 0;
            u64 nIns = 0, nDel = 0;
            int jR = 0;
            int jCan = 999;
            u64 gBstart1 = gBstart - rGap - 1;
            if (gGap == 0 && rGap == 0) {
            } else if (gGap > 0 && rGap > 0 && rGap == gGap) {
                for (int ii = 1; ii <= rGap; ii++) {
                    if (G[gAend + ii] < 4 && R[rAend + ii] < 4) {
                        if (R[rAend + ii] == G[gAend + ii]) {
                            Score += scoreMatch;
                            nMatch++;
                        } else {
                            Score -= scoreMatch;
                            nMM++;
                        }
                    }
                }
            } else if (gGap > rGap) {
                nDel = 1;
                Del = gGap - rGap;
                if (Del > par.alignIntronMax && par.alignIntronMax > 0) return -1000003;
                int Score1 = 0;
                int jR1 = 1;
                do {
                    jR1--;
                    if (R[rAend + jR1] != G[gBstart1 + jR1] && G[gBstart1 + jR1] < 4 && R[rAend + jR1] == G[gAend + jR1])
                        Score1 -= scoreMatch;
                } while (Score1 + par.scoreStitchSJshift >= 0 && int(trA->exL[last]) + jR1 > 1);
                int maxScore2 = -999999;
                Score1 = 0;
                int jPen = 0;
                do {
                    if (R[rAend + jR1] == G[gAend + jR1] && R[rAend + jR1] != G[gBstart1 + jR1]) Score1 += scoreMatch;
                    if (R[rAend + jR1] != G[gAend + jR1] && R[rAend + jR1] == G[gBstart1 + jR1]) Score1 -= scoreMatch;
                    int jCan1 = -1;
                    int jPen1 = 0;
                    int Score2 = Score1;
                    if (Del >= par.alignIntronMin) {
                        u8 d1 = G[gAend + jR1 + 1], d2 = G[gAend + jR1 + 2], a1 = G[gBstart1 + jR1 - 1],
                           a2 = G[gBstart1 + jR1];
                        if (d1 == 2 && d2 == 3 && a1 == 0 && a2 == 2) {
                            jCan1 = 1;
                        } else if (d1 == 1 && d2 == 3 && a1 == 0 && a2 == 1) {
                            jCan1 = 2;
                        } else if (d1 == 2 && d2 == 1 && a1 == 0 && a2 == 2) {
                            jCan1 = 3;
                            jPen1 = par.scoreGapGCAG;
                        } else if (d1 == 1 && d2 == 3 && a1 == 2 && a2 == 1) {
                            jCan1 = 4;
                            jPen1 = par.scoreGapGCAG;
                        } else if (d1 == 0 && d2 == 3 && a1 == 0 && a2 == 1) {
                            jCan1 = 5;
                            jPen1 = par.scoreGapATAC;
                        } else if (d1 == 2 && d2 == 3 && a1 == 0 && a2 == 3) {
                            jCan1 = 6;
                            jPen1 = par.scoreGapATAC;
                        } else {
                            jCan1 = 0;
                            jPen1 = par.scoreGapNoncan;
                        }
                        Score2 += jPen1;
                    }
                    if (maxScore2 < Score2) {
                        maxScore2 = Score2;
                        jR = jR1;
                        jCan = jCan1;
                        jPen = jPen1;
                    }
                    jR1++;
                } while (jR1 < int(rBend) - int(rAend));
                u64 jjL = 0, jjR = 0;
                while (gAend + jR >= jjL && G[gAend - jjL + jR] == G[gBstart1 - jjL + jR] && G[gAend - jjL + jR] < 4 &&
                       jjL <= MAX_SJ_REPEAT_SEARCH)
                    jjL++;
                while (gAend + jjR + jR + 1 < gen.nGenome && G[gAend + jjR + jR + 1] == G[gBstart1 + jjR + jR + 1] &&
                       G[gAend + jjR + jR + 1] < 4 && jjR <= MAX_SJ_REPEAT_SEARCH)
                    jjR++;
                if (jCan <= 0) {
                    jR -= jjL;
                    if (int(trA->exL[last]) + jR < 1) return -1000005;
                    jjR += jjL;
                    jjL = 0;
                }
                for (int ii = min_(1, jR + 1); ii <= max_(rGap, jR); ii++) {
                    u64 g1 = (ii <= jR) ? (gAend + ii) : (gBstart1 + ii);
                    if (G[g1] < 4 && R[rAend + ii] < 4) {
                        if (R[rAend + ii] == G[g1]) {
                            if (ii >= 1 && ii <= rGap) {
                                Score += scoreMatch;
                                nMatch++;
                            }
                        } else {
                            Score -= scoreMatch;
                            nMM++;
                            if (ii < 1 || ii > rGap) {
                                Score -= scoreMatch;
                                nMatch--;
                            }
                        }
                    }
                }
                if (gen.sjdbN > 0) {
                    u64 jS = gAend + jR + 1, jE = gBstart1 + jR;
                    int sjdbInd = binarySearch2(jS, jE, gen.sjdbStart, gen.sjdbEnd, (int)gen.sjdbN);
                    if (sjdbInd < 0) {
                        if (Del >= par.alignIntronMin) {
                            Score += par.scoreGap + jPen;
                        } else {
                            Score += Del * par.scoreDelBase + par.scoreDelOpen;
                            jCan = -1;
                            trA->sjAnnot[last] = 0;
                        }
                    } else {
                        jCan = gen.sjdbMotif[sjdbInd];
                        if (gen.sjdbMotif[sjdbInd] == 0) {
                            if (L <= gen.sjdbShiftLeft[sjdbInd] || trA->exL[last] <= gen.sjdbShiftLeft[sjdbInd])
                                return -1000006;
                            jR += (int)gen.sjdbShiftLeft[sjdbInd];
                            jjL = gen.sjdbShiftLeft[sjdbInd];
                            jjR = gen.sjdbShiftRight[sjdbInd];
                        }
                        trA->sjAnnot[last] = 1;
                        trA->sjStr[last] = gen.sjdbStrand[sjdbInd];
                        Score += par.sjdbScore;
                    }
                } else {
                    if (Del >= par.alignIntronMin) {
                        Score += par.scoreGap + jPen;
                    } else {
                        Score += Del * par.scoreDelBase + par.scoreDelOpen;
                        jCan = -1;
                        trA->sjAnnot[last] = 0;
                    }
                }
                trA->shiftSJ[last][0] = (u32)jjL;
                trA->shiftSJ[last][1] = (u32)jjR;
                trA->canonSJ[last] = (signed char)jCan;
                if (trA->sjAnnot[last] == 0) {
                    if (jCan > 0) trA->sjStr[last] = 2 - jCan % 2;
                    else trA->sjStr[last] = 0;
                }
            } else if (rGap > gGap) {
                Ins = rGap - gGap;
                nIns = 1;
                if (gGap == 0) {
                    jR = 0;
                } else if (gGap < 0) {
                    jR = 0;
                    for (int ii = 0; ii < -gGap; ii++) Score -= scoreMatch;
                } else {
                    int Score1 = 0;
                    int maxScore1 = 0;
                    for (int jR1 = 1; jR1 <= gGap; jR1++) {
                        if (G[gAend + jR1] < 4) {
                            Score1 += (R[rAend + jR1] == G[gAend + jR1]) ? scoreMatch : -scoreMatch;
                            Score1 += (R[rAend + Ins + jR1] == G[gAend + jR1]) ? -scoreMatch : +scoreMatch;
                        }
                        if (Score1 > maxScore1 || (Score1 == maxScore1 && par.alignInsertionFlushRight)) {
                            maxScore1 = Score1;
                            jR = jR1;
                        }
                    }
                    for (int ii = 1; ii <= gGap; ii++) {
                        u64 r1 = rAend + ii + (ii <= jR ? 0 : Ins);
                        if (G[gAend + ii] < 4 && R[r1] < 4) {
                            if (R[r1] == G[gAend + ii]) {
                                Score += scoreMatch;
                                nMatch++;
                            } else {
                                Score -= scoreMatch;
                                nMM++;
                            }
                        }
                    }
                }
                if (par.alignInsertionFlushRight) {
                    for (; jR < (int)rBend - (int)rAend - (int)Ins; jR++) {
                        if (R[rAend + jR + 1] != G[gAend + jR + 1] || G[gAend + jR + 1] == 4) break;
                    }
                    if (jR == (int)rBend - (int)rAend - (int)Ins) return -1000009;
                }
                Score += Ins * par.scoreInsBase + par.scoreInsOpen;
                jCan = -2;
            }
            if ((trA->nMM + nMM) <= outFilterMismatchNmaxTotal &&
                (jCan < 0 || (jCan < 7 && nMM <= par.alignSJstitchMismatchNmax[(jCan + 1) / 2]))) {
                trA->nMM += nMM;
                trA->nMatch += nMatch;
                if (Del >= par.alignIntronMin) {
                    trA->nGap += nDel;
                    trA->lGap += Del;
                } else {
                    trA->nDel += nDel;
                    trA->lDel += Del;
                }
                u32 ne = trA->nExons;
                if (Del == 0 && Ins == 0) {
                    trA->exL[last] += (u32)(rBend - rAend);
                } else if (Del > 0) {
                    trA->exL[last] += jR;
                    trA->exL[ne] = (u32)(rBend - rAend - jR);
                    trA->exR[ne] = (u32)(rAend + jR + 1);
                    trA->exG[ne] = gBstart1 + jR + 1;
                    trA->nExons++;
                } else if (Ins > 0) {
                    trA->nIns += nIns;
                    trA->lIns += Ins;
                    trA->exL[last] += jR;
                    trA->exL[ne] = (u32)(rBend - rAend - jR - Ins);
                    trA->exR[ne] = (u32)(rAend + jR + Ins + 1);
                    trA->exG[ne] = gAend + 1 + jR;
                    trA->canonSJ[last] = -2;
                    trA->sjAnnot[last] = 0;
                    trA->nExons++;
                }
            } else {
                return -1000007;
            }
        } else if (gBstart + trA->exR[0] + par.alignEndsProtrude >= trA->exG[0] || trA->exG[0] < trA->exR[0]) {
            if (par.alignMatesGapMax > 0 && gBstart > trA->exG[last] + trA->exL[last] + par.alignMatesGapMax)
                return -1000004;
            for (u64 ii = rBstart; ii < rBstart + L; ii++) Score += scoreMatch;
            Ext trExtend;
            trExtend.extendL = 0; trExtend.nMatch = 0; trExtend.nMM = 0; trExtend.maxScore = 0;
            if (extendAlign(R, G, rAend + 1, gAend + 1, 1, 1, DEF_readSeqLengthMax, trA->nMatch, trA->nMM,
                            outFilterMismatchNmaxTotal, par.outFilterMismatchNoverLmax, ext_end(trA->exFrag[last], 1),
                            trExtend)) {
                tr_add(*trA, trExtend);
                Score += trExtend.maxScore;
                trA->exL[last] += (u32)trExtend.extendL;
            }
            u32 ne = trA->nExons;
            trA->exR[ne] = (u32)rBstart;
            trA->exG[ne] = gBstart;
            trA->exL[ne] = (u32)L;
            trA->nMatch += L;
            trExtend.extendL = 0; trExtend.nMatch = 0; trExtend.nMM = 0; trExtend.maxScore = 0;
            u64 extlen = ext_end(iFragB, 1) ? DEF_readSeqLengthMax : gBstart - trA->exG[0] + trA->exR[0];
            if (extendAlign(R, G, rBstart - 1, gBstart - 1, -1, -1, extlen, trA->nMatch, trA->nMM,
                            outFilterMismatchNmaxTotal, par.outFilterMismatchNoverLmax, ext_end(iFragB, 1),
                            trExtend)) {
                tr_add(*trA, trExtend);
                Score += trExtend.maxScore;
                trA->exR[ne] -= (u32)trExtend.extendL;
                trA->exG[ne] -= trExtend.extendL;
                trA->exL[ne] += (u32)trExtend.extendL;
            }
            trA->canonSJ[last] = -3;
            trA->sjAnnot[last] = 0;
            trA->nExons++;
        } else {
            return -1000008;
        }
    }
    trA->exFrag[trA->nExons - 1] = (u8)iFragB;
    trA->exSjA[trA->nExons - 1] = (u32)sjAB;
    return Score;
}

__device__ u64 blocksOverlap(const Tr& t1, const Tr& t2) {
    u32 i1 = 0, i2 = 0;
    u64 nOverlap = 0;
    while (i1 < t1.nExons && i2 < t2.nExons) {
        u64 rs1 = t1.exR[i1];
        u64 rs2 = t2.exR[i2];
        u64 re1 = t1.exR[i1] + t1.exL[i1];
        u64 re2 = t2.exR[i2] + t2.exL[i2];
        u64 gs1 = t1.exG[i1];
        u64 gs2 = t2.exG[i2];
        if (rs1 >= re2) {
            i2++;
        } else if (rs2 >= re1) {
            i1++;
        } else if (gs1 - rs1 != gs2 - rs2) {
            if (re1 >= re2) i2++;
            if (re2 >= re1) i1++;
        } else {
            nOverlap += min_(re1, re2) - max_(rs1, rs2);
            if (re1 >= re2) i2++;
            if (re2 >= re1) i1++;
        }
    }
    return nOverlap;
}

// One window's job and its results
#define MATE_UNKNOWN 0x7FFFFFFF

struct WinJob {
    u32 read;      // index of the read in the batch
    u32 win;       // global window index (into WA, WinState, WinC)
    int mateIn[2]; // RA->maxScoreMate before this window, or MATE_UNKNOWN
};

// maxScoreMate (pairs): STAR keeps it per read across the windows, so a window's transcripts depend on the windows
// before it. With mateIn unknown, the window runs as if it were infinite and keeps, per mate, the largest
// Score + outFilterMultimapScoreRange of the single-mate transcripts it did not record but would have recorded
// with a low enough maxScoreMate (need): the result is exact unless need >= the true mateIn.
struct WinOut {
    u32 nWinTr;
    u32 flags;     // 1: more transcripts than the capacity
    int leafMax[2];// max Score of the window's single-mate transcripts that reached maxScoreMate, per mate, from 0
    int need[2];
};

struct MateState {
    int in[2];
    int local[2];
    int need[2];
};

// The window transcript list: slot indices (STAR's wTr pointers), and the transcripts
struct WinList {
    Tr* slots;     // cap transcripts
    u32* idx;      // cap slot indices
    u32 cap;
    u32 n;
    bool overflow;
};

// the end of stitchWindowAligns, once every align was included or not: extension, filters and the final score.
// Returns false when a filter drops the transcript; else trA.maxScore and trA.iFrag are set.
__device__ bool finalizeLeaf(Tr& trA, int Score, u64 tR2, u64 tG2, const ReadCtx& rc) {
    const u64 Lread = rc.Lread;
    const u8* R = rc.R;
    int vOrder[2];
    if (trA.roStr == 0) {
        vOrder[0] = 0; vOrder[1] = 1;
    } else {
        vOrder[0] = 1; vOrder[1] = 0;
    }
    for (int iOrd = 0; iOrd < 2; iOrd++) {
        if (vOrder[iOrd] == 0) {
            if (trA.rStart > 0) {
                Ext e;
                e.extendL = 0; e.nMatch = 0; e.nMM = 0; e.maxScore = 0;
                u64 imate = trA.exFrag[0];
                if (extendAlign(R, genome(), trA.rStart - 1, trA.gStart - 1, -1, -1, trA.rStart, tR2 - trA.rStart + 1,
                                trA.nMM, rc.outFilterMismatchNmaxTotal, par.outFilterMismatchNoverLmax,
                                ext_end(imate, (int)(trA.Str != imate)), e)) {
                    tr_add(trA, e);
                    Score += e.maxScore;
                    trA.exR[0] = (u32)(trA.rStart = trA.rStart - e.extendL);
                    trA.exG[0] = trA.gStart = trA.gStart - e.extendL;
                    trA.exL[0] += (u32)e.extendL;
                }
            }
        } else {
            if (tR2 < Lread) {
                Ext e;
                e.extendL = 0; e.nMatch = 0; e.nMM = 0; e.maxScore = 0;
                u64 imate = trA.exFrag[trA.nExons - 1];
                if (extendAlign(R, genome(), tR2 + 1, tG2 + 1, +1, +1, Lread - tR2 - 1, tR2 - trA.rStart + 1, trA.nMM,
                                rc.outFilterMismatchNmaxTotal, par.outFilterMismatchNoverLmax,
                                ext_end(imate, (int)(imate == trA.Str)), e)) {
                    tr_add(trA, e);
                    Score += e.maxScore;
                    tR2 += e.extendL;
                    tG2 += e.extendL;
                    trA.exL[trA.nExons - 1] += (u32)e.extendL;
                }
            }
        }
    }
    if (!par.alignSoftClipAtReferenceEnds &&
        ((trA.exG[trA.nExons - 1] + Lread - trA.exR[trA.nExons - 1]) > (gen.chrStart[trA.Chr] + gen.chrLength[trA.Chr]) ||
         trA.exG[0] < (gen.chrStart[trA.Chr] + trA.exR[0])))
        return false;
    trA.rLength = 0;
    for (u32 isj = 0; isj < trA.nExons; isj++) trA.rLength += trA.exL[isj];
    trA.gLength = tG2 + 1 - trA.gStart;
    for (u32 isj = 0; isj + 1 < trA.nExons; isj++) {
        if (trA.canonSJ[isj] >= 0) {
            if (trA.sjAnnot[isj] == 1) {
                if ((trA.exL[isj] < par.alignSJDBoverhangMin &&
                     (isj == 0 || trA.canonSJ[isj - 1] == -3 || (trA.sjAnnot[isj - 1] == 0 && trA.canonSJ[isj - 1] >= 0))) ||
                    (trA.exL[isj + 1] < par.alignSJDBoverhangMin &&
                     (isj == trA.nExons - 2 || trA.canonSJ[isj + 1] == -3 ||
                      (trA.sjAnnot[isj + 1] == 0 && trA.canonSJ[isj + 1] >= 0))))
                    return false;
            } else {
                if (trA.exL[isj] < par.alignSJoverhangMin + trA.shiftSJ[isj][0] ||
                    trA.exL[isj + 1] < par.alignSJoverhangMin + trA.shiftSJ[isj][1])
                    return false;
            }
        }
    }
    if (trA.nExons > 1 && trA.sjAnnot[trA.nExons - 2] == 1 && trA.exL[trA.nExons - 1] < par.alignSJDBoverhangMin) return false;
    u64 sjN = 0;
    trA.intronMotifs[0] = 0; trA.intronMotifs[1] = 0; trA.intronMotifs[2] = 0;
    for (u32 iex = 0; iex + 1 < trA.nExons; iex++) {
        if (trA.canonSJ[iex] >= 0) {
            sjN++;
            trA.intronMotifs[trA.sjStr[iex]]++;
        }
    }
    if (trA.intronMotifs[1] > 0 && trA.intronMotifs[2] == 0) trA.sjMotifStrand = 1;
    else if (trA.intronMotifs[1] == 0 && trA.intronMotifs[2] > 0) trA.sjMotifStrand = 2;
    else trA.sjMotifStrand = 0;
    if (trA.intronMotifs[1] > 0 && trA.intronMotifs[2] > 0 && par.outFilterIntronStrandsType == 1) return false;
    if (sjN > 0 && trA.sjMotifStrand == 0 && par.outSAMstrandFieldType == 1) return false;
    if (par.outFilterIntronMotifsType == 1) {
        for (u32 iex = 0; iex + 1 < trA.nExons; iex++)
            if (trA.canonSJ[iex] == 0) return false;
    } else if (par.outFilterIntronMotifsType == 2) {
        for (u32 iex = 0; iex + 1 < trA.nExons; iex++)
            if (trA.canonSJ[iex] == 0 && trA.sjAnnot[iex] == 0) return false;
    }
    {
        u64 nsj = 0, exl = 0;
        for (u32 iex = 0; iex < trA.nExons; iex++) {
            exl += trA.exL[iex];
            if (iex == trA.nExons - 1 || trA.canonSJ[iex] == -3) {
                if (nsj > 0 && (exl < par.alignSplicedMateMapLmin ||
                                exl < (u64)(par.alignSplicedMateMapLminOverLmate * rc.readLength[trA.exFrag[iex]])))
                    return false;
                exl = 0;
                nsj = 0;
            } else if (trA.canonSJ[iex] >= 0) {
                nsj++;
            }
        }
    }
    if (par.outFilterBySJoutStage == 2) {  // the unannotated junctions must be among the filtered ones of stage 1
        for (u32 iex = 0; iex + 1 < trA.nExons; iex++) {
            if (trA.canonSJ[iex] >= 0 && trA.sjAnnot[iex] == 0) {
                u64 jS = trA.exG[iex] + trA.exL[iex];
                u64 jE = trA.exG[iex + 1] - 1;
                if (binarySearch2(jS, jE, gen.sjNovelStart, gen.sjNovelEnd, (int)gen.sjNovelN) < 0) return false;
            }
        }
    }
    if (trA.exFrag[0] != trA.exFrag[trA.nExons - 1]) {
        u32 ne = trA.nExons;
        if (trA.exG[ne - 1] + trA.exL[ne - 1] <= trA.exG[0]) return false;
        u32 iexM2 = ne;
        for (u32 iex = 0; iex + 1 < ne; iex++) {
            if (trA.canonSJ[iex] == -3) {
                iexM2 = iex + 1;
                break;
            }
        }
        if (trA.exG[iexM2 - 1] + trA.exL[iexM2 - 1] > trA.exG[iexM2]) {
            if (trA.exG[0] > trA.exG[iexM2] + trA.exR[0] + par.alignEndsProtrude) return false;
            if (trA.exG[iexM2 - 1] + trA.exL[iexM2 - 1] > trA.exG[ne - 1] + Lread - trA.exR[ne - 1] + par.alignEndsProtrude)
                return false;
            u32 iex1 = 1, iex2 = iexM2 + 1;
            for (; iex1 < iexM2; iex1++) {
                if (trA.exG[iex1] >= trA.exG[iex2 - 1] + trA.exL[iex2 - 1]) break;
            }
            while (iex1 < iexM2 && iex2 < ne) {
                if (trA.canonSJ[iex1 - 1] < 0) {
                    iex1++;
                    continue;
                }
                if (trA.canonSJ[iex2 - 1] < 0) {
                    iex2++;
                    continue;
                }
                if ((trA.exG[iex1] != trA.exG[iex2]) ||
                    ((trA.exG[iex1 - 1] + trA.exL[iex1 - 1]) != (trA.exG[iex2 - 1] + trA.exL[iex2 - 1])))
                    return false;
                iex1++;
                iex2++;
            }
        }
    }
    if (par.scoreGenomicLengthLog2scale != 0) {
        // CUDA's log2 is not exact at powers of two, where glibc's is; elsewhere the value is far from the
        // integers that ceil would separate
        u64 gl = trA.exG[trA.nExons - 1] + trA.exL[trA.nExons - 1] - trA.exG[0];
        double l2 = (gl & (gl - 1)) == 0 ? (double)(63 - __clzll((long long)gl)) : log2((double)gl);
        Score += int(ceil(l2 * par.scoreGenomicLengthLog2scale - 0.5));
        Score = max_(0, Score);
    }
    trA.roStart = (trA.roStr == 0) ? trA.rStart : Lread - trA.rStart - trA.rLength;
    trA.maxScore = Score;
    trA.iFrag = trA.exFrag[0] == trA.exFrag[trA.nExons - 1] ? (int)trA.exFrag[0] : -1;
    trA.pad0 = 0;  // (1: converted back from merged mates, which carry no variants)
    trA.maxScore = Score;
    return true;
}

// The recording of stitchWindowAligns: maxScoreMate, then the window's transcript list
__device__ void recordTranscript(Tr& trA, WinList& wl, MateState& ms) {
    int Score = trA.maxScore;
    if (trA.iFrag >= 0) ms.local[trA.iFrag] = max_(ms.local[trA.iFrag], Score);  // RA->maxScoreMate = max(in, local)
    int best0 = wl.n > 0 ? wl.slots[wl.idx[0]].maxScore : 0;
    int range = (int)par.outFilterMultimapScoreRange;
    // every transcript when chimeric detection is on (--chimSegmentMin > 0)
    bool cond1 = Score + range >= best0 || par.chimSegmentMin > 0;
    bool cond2 = false;
    if (trA.iFrag >= 0) {
        int f = trA.iFrag;
        if (ms.in[f] == MATE_UNKNOWN) {
            if (!cond1 && Score + range >= ms.local[f]) ms.need[f] = max_(ms.need[f], Score + range);
        } else {
            cond2 = Score + range >= max_(ms.in[f], ms.local[f]);
        }
    }
    if (cond1 || cond2) {
        u32 iTr = 0;
        trA.mappedLength = 0;
        for (u32 iex = 0; iex < trA.nExons; iex++) trA.mappedLength += trA.exL[iex];
        while (iTr < wl.n) {
            const Tr& o = wl.slots[wl.idx[iTr]];
            u64 nOverlap = blocksOverlap(trA, o);
            u64 uNew = trA.mappedLength - nOverlap;
            u64 uOld = o.mappedLength - nOverlap;
            if (uNew == 0 && Score < o.maxScore) {
                break;
            } else if (uOld == 0) {
                u32 p = wl.idx[iTr];
                for (u32 ii = iTr + 1; ii < wl.n; ii++) wl.idx[ii - 1] = wl.idx[ii];
                wl.n--;
                wl.idx[wl.n] = p;
            } else if (uOld > 0 && (uNew > 0 || Score >= o.maxScore)) {
                iTr++;
            }
        }
        if (iTr == wl.n) {
            for (iTr = 0; iTr < wl.n; iTr++) {
                const Tr& o = wl.slots[wl.idx[iTr]];
                if (Score > o.maxScore || (Score == o.maxScore && trA.gLength < o.gLength)) break;
            }
            if (wl.n == wl.cap && wl.cap < par.alignTranscriptsPerWindowNmax) {
                wl.overflow = true;  // custar: rerun this window with room for alignTranscriptsPerWindowNmax
                return;
            }
            if (wl.n < wl.cap) {
                u32 p = wl.idx[wl.n];
                for (int ii = (int)wl.n; ii > int(iTr); ii--) wl.idx[ii] = wl.idx[ii - 1];
                wl.idx[iTr] = p;
                wl.slots[p] = trA;
                wl.n++;
            } else if (iTr < wl.n) {
                // a full list (alignTranscriptsPerWindowNmax): the last transcript falls off, its slot takes trA
                u32 p = wl.idx[wl.n - 1];
                for (int ii = (int)wl.n - 1; ii > int(iTr); ii--) wl.idx[ii] = wl.idx[ii - 1];
                wl.idx[iTr] = p;
                wl.slots[p] = trA;
            }
        }
    }
}

// The fields of a transcript that including one align may change (stitchAlignToTranscript and the first align)
struct Snap {
    u64 exG, rStart, gStart;
    u64 nMatch, nMM, nGap, lGap, nDel, nIns, lDel, lIns, nUnique, nAnchor;
    u32 exR, exL, exSjA, shiftSJ0, shiftSJ1, nExons;
    int maxScore;
    signed char canonSJ;
    u8 sjAnnot, sjStr, exFrag;
};

__device__ __forceinline__ void snap_take(const Tr& t, Snap& s) {
    s.nExons = t.nExons;
    s.rStart = t.rStart; s.gStart = t.gStart;
    s.nMatch = t.nMatch; s.nMM = t.nMM; s.nGap = t.nGap; s.lGap = t.lGap; s.nDel = t.nDel; s.nIns = t.nIns;
    s.lDel = t.lDel; s.lIns = t.lIns; s.nUnique = t.nUnique; s.nAnchor = t.nAnchor; s.maxScore = t.maxScore;
    if (t.nExons > 0) {
        u32 l = t.nExons - 1;
        s.exG = t.exG[l]; s.exR = t.exR[l]; s.exL = t.exL[l]; s.exSjA = t.exSjA[l]; s.exFrag = t.exFrag[l];
        s.shiftSJ0 = t.shiftSJ[l][0]; s.shiftSJ1 = t.shiftSJ[l][1];
        s.canonSJ = t.canonSJ[l]; s.sjAnnot = t.sjAnnot[l]; s.sjStr = t.sjStr[l];
    }
}

__device__ __forceinline__ void snap_put(Tr& t, const Snap& s) {
    t.nExons = s.nExons;
    t.rStart = s.rStart; t.gStart = s.gStart;
    t.nMatch = s.nMatch; t.nMM = s.nMM; t.nGap = s.nGap; t.lGap = s.lGap; t.nDel = s.nDel; t.nIns = s.nIns;
    t.lDel = s.lDel; t.lIns = s.lIns; t.nUnique = s.nUnique; t.nAnchor = s.nAnchor; t.maxScore = s.maxScore;
    if (s.nExons > 0) {
        u32 l = s.nExons - 1;
        t.exG[l] = s.exG; t.exR[l] = s.exR; t.exL[l] = s.exL; t.exSjA[l] = s.exSjA; t.exFrag[l] = s.exFrag;
        t.shiftSJ[l][0] = s.shiftSJ0; t.shiftSJ[l][1] = s.shiftSJ1;
        t.canonSJ[l] = s.canonSJ; t.sjAnnot[l] = s.sjAnnot; t.sjStr[l] = s.sjStr;
    }
}


#define MAX_WA 51

struct Frame2 {
    Snap snap;
    u64 tR2, tG2, mask;
    int Score;
    u32 nAnchorBefore;
    u32 phase;
};

__device__ __forceinline__ void tr_init(Tr& trA, const WinC& wc) {
    tr_reset(trA);
    trA.nExons = 0;
    trA.Chr = wc.Chr;
    trA.Str = wc.Str;
    trA.roStr = wc.Str;
    trA.maxScore = 0;
    trA.iFrag = 0;
    trA.sjMotifStrand = 0;
    trA.cStart = 0;
    trA.mappedLength = 0;
}

// Includes align a in trA (the first align, or stitchAlignToTranscript): dScore, <= -1000000 when it fails
__device__ __forceinline__ int include_align(Tr& trA, const WinA& a, u64 tR2, u64 tG2, const ReadCtx& rc) {
    int dScore = 0;
    if (trA.nExons > 0) {
        dScore = stitchAlignToTranscript(tR2, tG2, a.rStart, a.gStart, a.Length, a.iFrag, (u64)(i64)(int)a.sjA, rc,
                                         &trA);
    } else {
        trA.exR[0] = a.rStart;
        trA.rStart = a.rStart;
        trA.exG[0] = trA.gStart = a.gStart;
        trA.exL[0] = a.Length;
        trA.exFrag[0] = a.iFrag;
        trA.exSjA[0] = a.sjA;
        trA.nExons = 1;
        for (u32 ii = 0; ii < a.Length; ii++) dScore += scoreMatch;
        trA.nMatch = a.Length;
    }
    if (dScore > -1000000) {
        if (a.Nrep == 1) trA.nUnique++;
        if (a.Anchor > 0) trA.nAnchor++;
    }
    return dScore;
}

// stitchWindowAligns from depth d0 (aligns d0.. of the window) with trA as the transcript so far, in STAR's order
// (each align included first, then left out). leaf(trA, Score, tR2, tG2, mask) gets each complete transcript;
// it returns false to stop. budget: the steps allowed (0: no limit); returns false when the budget ran out.
template <class Leaf>
__device__ bool dfs(Tr& trA, Frame2* st, int d0, int Score0, u64 tR20, u64 tG20, u64 mask0, u32 nA, const WinA* WA,
                    const ReadCtx& rc, Leaf& leaf, u64 budget, u64& steps, int* dstop = 0) {
    int d = d0;
    st[d].Score = Score0; st[d].tR2 = tR20; st[d].tG2 = tG20; st[d].mask = mask0; st[d].phase = 0;
    while (d >= d0) {
        Frame2& F = st[d];
        if (budget && ++steps > budget) {
            if (dstop) *dstop = d;
            return false;
        }
        if (F.phase == 0) {
            if ((u32)d >= nA) {
                if (F.tR2 != 0 && !leaf(trA, F.Score, F.tR2, F.tG2, F.mask)) {
                    // the leaf could not be taken: stop here, this leaf first in what is left
                    if (dstop) *dstop = d;
                    return false;
                }
                d--;
                continue;
            }
            const WinA& a = WA[d];
            F.nAnchorBefore = (u32)trA.nAnchor;
            snap_take(trA, F.snap);
            int dScore = include_align(trA, a, F.tR2, F.tG2, rc);
            F.phase = 1;
            if (dScore > -1000000) {
                Frame2& C = st[d + 1];
                C.Score = F.Score + dScore;
                C.tR2 = (u64)a.rStart + a.Length - 1;
                C.tG2 = a.gStart + a.Length - 1;
                C.mask = F.mask | (1ULL << d);
                C.phase = 0;
                d++;
                continue;
            }
        }
        if (F.phase == 1) {
            snap_put(trA, F.snap);
            F.phase = 2;
            if (WA[d].Anchor != 2 || F.nAnchorBefore > 0) {
                Frame2& C = st[d + 1];
                C.Score = F.Score;
                C.tR2 = F.tR2;
                C.tG2 = F.tG2;
                C.mask = F.mask;
                C.phase = 0;
                d++;
                continue;
            }
        }
        d--;
    }
    return true;
}

// Rebuilds the transcript of a leaf from the aligns it includes (all of them stitched when the DFS reached it)
__device__ void replay(Tr& trA, const WinC& wc, u64 mask, u32 nA, const WinA* WA, const ReadCtx& rc, int& Score,
                       u64& tR2, u64& tG2) {
    tr_init(trA, wc);
    Score = 0;
    tR2 = 0;
    tG2 = 0;
    for (u32 i = 0; i < nA; i++) {
        if (!((mask >> i) & 1)) continue;
        const WinA& a = WA[i];
        Score += include_align(trA, a, tR2, tG2, rc);
        tR2 = (u64)a.rStart + a.Length - 1;
        tG2 = a.gStart + a.Length - 1;
    }
}

struct JobCtx {
    WinC wc;
    WinJob job;
    u32 nA;
    ReadCtx rc;
};

__device__ __forceinline__ void job_ctx(JobCtx& c, u32 j, const WinJob* jobs, const WinC* WCall, const WinState* WSall,
                                        const u8* R0, const u8* R2, const u64* roff, const u32* Lreads,
                                        const u32* rlen0, const u32* rlen1, const u32* mmlen) {
    c.job = jobs[j];
    c.wc = WCall[c.job.win];
    c.nA = WSall[c.job.win].nWA;
    u32 iread = c.job.read;
    c.rc.Lread = Lreads[iread];
    c.rc.R = (c.wc.Str == 0 ? R0 : R2) + roff[iread];
    c.rc.readLength[0] = rlen0[iread];
    c.rc.readLength[1] = rlen1[iread];
    // readLength[0] + readLength[1], except for the merged mates of --peOverlapNbasesMin (those of the pair)
    c.rc.outFilterMismatchNmaxTotal = min_(par.outFilterMismatchNmax,
        (u64)(par.outFilterMismatchNoverReadLmax * (double)mmlen[iread]));
}

__device__ __forceinline__ void load_WA(WinA* WA, const JobCtx& c, const WinA* WAall, const WinState* WSall,
                                        const u64* wapos, int lane, int nlanes) {
    const WinA* WAg = WAall + wapos[c.job.win];
    for (u32 i = lane; i < c.nA; i += nlanes) WA[i] = WAg[i];
    int la = WSall[c.job.win].WlastAnchor;
    if (lane == 0 && (u32)la < c.nA) WA[la].Anchor = 2;
}

__device__ __forceinline__ void list_init(WinList& wl, u32 j, const u64* slotptr, const u64* idxptr,
                                          const u32* slotcap) {
    wl.cap = slotcap[j];
    wl.slots = (Tr*)slotptr[j];
    wl.idx = (u32*)idxptr[j];
    wl.n = 0;
    wl.overflow = false;
    for (u32 i = 0; i < wl.cap; i++) wl.idx[i] = i;
}

__device__ __forceinline__ void mate_init(MateState& ms, const WinJob& job) {
    ms.in[0] = job.mateIn[0];
    ms.in[1] = job.mateIn[1];
    ms.local[0] = ms.local[1] = 0;
    ms.need[0] = ms.need[1] = -0x7FFFFFFF;
}

__device__ __forceinline__ void write_out(WinOut* outs, u32 j, const WinList& wl, const MateState& ms, u32 flags) {
    WinOut o;
    o.nWinTr = wl.n;
    o.flags = flags | (wl.overflow ? 1u : 0u);
    o.leafMax[0] = ms.local[0];
    o.leafMax[1] = ms.local[1];
    o.need[0] = ms.need[0];
    o.need[1] = ms.need[1];
    outs[j] = o;
}

#define FLAG_HEAVY 4  // the window ran out of its step budget: its subtrees go to stitch_subtrees

struct SerialLeaf {
    const ReadCtx* rc;
    WinList* wl;
    MateState* ms;
    Tr leaf;
    __device__ bool operator()(const Tr& trA, int Score, u64 tR2, u64 tG2, u64) {
        leaf = trA;
        if (finalizeLeaf(leaf, Score, tR2, tG2, *rc)) recordTranscript(leaf, *wl, *ms);
        return !wl->overflow;
    }
};

// Stitches the aligns of each window into transcripts (stitchWindowAligns from iA=0), one thread per window.
// rows: the jobs to run (all when null, padding rows are -1); the transcripts of job j go to slotptr[j] (room for
// slotcap[j]), their order to idxptr[j]; the aligns of window w are at WAall + wapos[w]. A window that takes more than
// budget steps stops and is flagged FLAG_HEAVY. WA and st: room for the window's aligns and its DFS stack (nA + 1).
__device__ __forceinline__ void stitch_job(u32 j, const WinJob* jobs, const WinC* WCall, const WinA* WAall,
                                           const WinState* WSall, const u8* R0, const u8* R2, const u64* roff,
                                           const u32* Lreads, const u32* rlen0, const u32* rlen1, const u32* mmlen,
                                           const u64* slotptr, const u64* idxptr, const u32* slotcap, WinOut* outs,
                                           const u64* wapos, u64* nodes, u64 budget, WinA* WA, Frame2* st) {
    JobCtx c;
    job_ctx(c, j, jobs, WCall, WSall, R0, R2, roff, Lreads, rlen0, rlen1, mmlen);
    load_WA(WA, c, WAall, WSall, wapos, 0, 1);
    WinList wl;
    list_init(wl, j, slotptr, idxptr, slotcap);
    MateState ms;
    mate_init(ms, c.job);
    Tr trA;
    tr_init(trA, c.wc);
    SerialLeaf sl;
    sl.rc = &c.rc;
    sl.wl = &wl;
    sl.ms = &ms;
    u64 steps = 0;
    bool done = dfs(trA, st, 0, 0, 0, 0, 0, c.nA, WA, c.rc, sl, budget, steps);
    write_out(outs, j, wl, ms, done ? 0u : (u32)FLAG_HEAVY);
    if (nodes) nodes[j] = steps;
}

// The windows of at most LIGHT_WA aligns: their aligns and stack in local memory (sized for those only, since CUDA
// reserves the local memory of a kernel for every thread the GPU can hold)
#define LIGHT_WA 8
extern "C" __global__ void stitch_windows(const WinJob* jobs, const u32* rows, int n, const WinC* WCall,
                                          const WinA* WAall, const WinState* WSall, const u8* R0, const u8* R2,
                                          const u64* roff, const u32* Lreads, const u32* rlen0, const u32* rlen1, const u32* mmlen,
                                          const u64* slotptr, const u64* idxptr, const u32* slotcap, WinOut* outs,
                                          const u64* wapos, u64* nodes, u64 budget) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    u32 j = rows ? rows[k] : (u32)k;
    if (j == 0xFFFFFFFFu) return;  // padding
    WinA WA[LIGHT_WA];
    Frame2 st[LIGHT_WA + 1];
    stitch_job(j, jobs, WCall, WAall, WSall, R0, R2, roff, Lreads, rlen0, rlen1, mmlen, slotptr, idxptr, slotcap,
               outs, wapos, nodes, budget, WA, st);
}

// The window's aligns and DFS stack in global memory: scr + scroff[k] (wa_room(nA) bytes)
__device__ __forceinline__ WinA* scratch_WA(u8* scr, const u64* scroff, int k) { return (WinA*)(scr + scroff[k]); }
__device__ __forceinline__ Frame2* scratch_st(u8* scr, const u64* scroff, int k, u32 nA) {
    return (Frame2*)(scr + scroff[k] + (u64)nA * sizeof(WinA));
}

// The other windows: their aligns and stack in global memory, as much as each needs
extern "C" __global__ void stitch_windows_deep(const WinJob* jobs, const u32* rows, int n, const WinC* WCall,
                                               const WinA* WAall, const WinState* WSall, const u8* R0, const u8* R2,
                                               const u64* roff, const u32* Lreads, const u32* rlen0, const u32* rlen1,
                                               const u32* mmlen, const u64* slotptr, const u64* idxptr,
                                               const u32* slotcap, WinOut* outs, const u64* wapos, u64* nodes,
                                               u64 budget, u8* scr, const u64* scroff) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    u32 j = rows ? rows[k] : (u32)k;
    if (j == 0xFFFFFFFFu) return;  // padding
    u32 nA = WSall[jobs[j].win].nWA;
    stitch_job(j, jobs, WCall, WAall, WSall, R0, R2, roff, Lreads, rlen0, rlen1, mmlen, slotptr, idxptr, slotcap,
               outs, wapos, nodes, budget, scratch_WA(scr, scroff, k), scratch_st(scr, scroff, k, nA));
}

struct LeafRec {
    u64 mask;
    int score;
    int frag;
};

struct PoolLeaf {
    const ReadCtx* rc;
    LeafRec* pool;
    u64 cap, n;
    bool full;
    Tr leaf;
    __device__ bool operator()(const Tr& trA, int Score, u64 tR2, u64 tG2, u64 mask) {
        leaf = trA;
        if (!finalizeLeaf(leaf, Score, tR2, tG2, *rc)) return true;
        if (n >= cap) {
            full = true;
            return false;
        }
        LeafRec r;
        r.mask = mask;
        r.score = leaf.maxScore;
        r.frag = leaf.iFrag;
        pool[n++] = r;
        return true;
    }
};

// Windows over the step budget: their DFS tree is cut into subtrees, each an independent job of one thread
// (stitch_subtrees) that keeps its complete transcripts that pass the filters as leaves (include mask, final score,
// mate). A subtree job is (window job, depth d, key): the decisions on the first d aligns, decision i in bit 63-i of
// key (1: align i left out), so that sorting the keys gives STAR's DFS order. A job that runs out of its step budget
// is split into the subtrees of the next decisions (on the host). Then commit_heavy, one thread per window, records
// the leaves in STAR's order, rebuilding a transcript from its mask when it may enter the list.

struct SubJob {
    u32 j, depth;
    u64 key;
};

// pool: pool_cap leaves per job; leafcount: its leaves. A job that runs out of budget, or of room for its leaves, keeps
// its leaves (they come first in the DFS order of its subtree) and writes the branches it
// did not explore yet as new jobs, at most MAX_WA + 1 at frontier + k * (MAX_WA + 1): nfront[k] of them, flag 2.
extern "C" __global__ void stitch_subtrees(const WinJob* jobs, const u32* rows, int n, const SubJob* sub,
                                           const WinC* WCall, const WinA* WAall, const WinState* WSall, const u8* R0,
                                           const u8* R2, const u64* roff, const u32* Lreads, const u32* rlen0,
                                           const u32* rlen1, const u32* mmlen, const u64* wapos, LeafRec* pool, u64 budget,
                                           u64 pool_cap, u32* leafcount, u32* subflags, SubJob* frontier,
                                           u32* nfront, u8* scr, const u64* scroff) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    u32 s = rows[k];
    if (s == 0xFFFFFFFFu) return;
    SubJob sb = sub[s];
    u32 j = sb.j;
    int depth = (int)sb.depth;
    JobCtx c;
    job_ctx(c, j, jobs, WCall, WSall, R0, R2, roff, Lreads, rlen0, rlen1, mmlen);
    WinA* WA = scratch_WA(scr, scroff, k);
    load_WA(WA, c, WAall, WSall, wapos, 0, 1);
    PoolLeaf pl;
    pl.rc = &c.rc;
    pl.pool = pool + (u64)k * pool_cap;
    pl.cap = pool_cap;
    pl.n = 0;
    pl.full = false;
    Tr trA;
    tr_init(trA, c.wc);
    int Score = 0;
    u64 tR2 = 0, tG2 = 0, mask = 0;
    bool ok = true;
    for (int i = 0; i < depth && ok; i++) {
        bool excl = (sb.key >> (63 - i)) & 1;
        if (!excl) {
            int dScore = include_align(trA, WA[i], tR2, tG2, c.rc);
            if (dScore <= -1000000) {
                ok = false;
            } else {
                Score += dScore;
                tR2 = (u64)WA[i].rStart + WA[i].Length - 1;
                tG2 = WA[i].gStart + WA[i].Length - 1;
                mask |= 1ULL << i;
            }
        } else if (!(WA[i].Anchor != 2 || trA.nAnchor > 0)) {
            ok = false;
        }
    }
    u32 nf = 0;
    if (ok) {
        if ((u32)depth >= c.nA) {
            if (tR2 != 0) pl(trA, Score, tR2, tG2, mask);  // pool_cap >= 1: it fits
        } else {
            Frame2* st = scratch_st(scr, scroff, k, c.nA);
            u64 steps = 0;
            int d = 0;
            if (!dfs(trA, st, depth, Score, tR2, tG2, mask, c.nA, WA, c.rc, pl, budget, steps, &d)) {
                // the branches left, in DFS order: the subtree at the top of the stack (or its exclusion), then the
                // exclusions pending below it, from the deepest
                SubJob* fr = frontier + (u64)k * (MAX_WA + 1);
                u64 path = sb.key;  // decisions on aligns depth.. along the stack
                for (int i = depth; i < d; i++)
                    if (st[i].phase == 2) path |= 1ULL << (63 - i);
                for (int i = d; i >= depth; i--) {
                    const Frame2& F = st[i];
                    u64 above = path & (i == 0 ? 0ULL : ~((1ULL << (64 - i)) - 1));  // decisions on aligns 0..i-1
                    if (i == d && F.phase == 0) {
                        fr[nf++] = SubJob{j, (u32)i, above};
                    } else if (F.phase == 1 && (WA[i].Anchor != 2 || F.nAnchorBefore > 0)) {
                        fr[nf++] = SubJob{j, (u32)(i + 1), above | (1ULL << (63 - i))};
                    }
                }
            }
        }
    }
    leafcount[s] = (u32)pl.n;
    subflags[s] = nf ? 2u : 0u;
    nfront[s] = nf;
}

// rows: the window jobs; their subtree jobs in DFS order: order[sub0[j] .. sub0[j] + nsub[j]), whose leaves are at
// leafptr[s], leafcount[s] of them
extern "C" __global__ void commit_heavy(const WinJob* jobs, const u32* rows, int n, const WinC* WCall,
                                        const WinA* WAall, const WinState* WSall, const u8* R0, const u8* R2,
                                        const u64* roff, const u32* Lreads, const u32* rlen0, const u32* rlen1, const u32* mmlen,
                                        const u64* slotptr, const u64* idxptr, const u32* slotcap, WinOut* outs,
                                        const u64* wapos, const u32* sub0, const u32* nsub, const u32* order,
                                        const u64* leafptr, const u32* leafcount, u8* scr, const u64* scroff) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    u32 j = rows[k];
    if (j == 0xFFFFFFFFu) return;
    JobCtx c;
    job_ctx(c, j, jobs, WCall, WSall, R0, R2, roff, Lreads, rlen0, rlen1, mmlen);
    WinA* WA = scratch_WA(scr, scroff, k);
    load_WA(WA, c, WAall, WSall, wapos, 0, 1);
    WinList wl;
    list_init(wl, j, slotptr, idxptr, slotcap);
    MateState ms;
    mate_init(ms, c.job);
    int range = (int)par.outFilterMultimapScoreRange;
    Tr trA, leaf;
    int best0 = 0;  // the score at the head of the list, while it does not change
    for (u32 p = 0; p < nsub[j] && !wl.overflow; p++) {
        u32 s = order[sub0[j] + p];
        const LeafRec* L = (const LeafRec*)leafptr[s];
        u32 cnt = leafcount[s];
        for (u32 q = 0; q < cnt && !wl.overflow; q++) {
            LeafRec r = L[q];
            int Score = r.score;
            // what recordTranscript decides, without the transcript
            if (r.frag >= 0) ms.local[r.frag] = max_(ms.local[r.frag], Score);
            bool cond1 = Score + range >= best0 || par.chimSegmentMin > 0;
            bool cond2 = false;
            if (r.frag >= 0) {
                if (ms.in[r.frag] == MATE_UNKNOWN) {
                    if (!cond1 && Score + range >= ms.local[r.frag])
                        ms.need[r.frag] = max_(ms.need[r.frag], Score + range);
                } else {
                    cond2 = Score + range >= max_(ms.in[r.frag], ms.local[r.frag]);
                }
            }
            if (!(cond1 || cond2)) continue;
            int S0;
            u64 a, b;
            replay(trA, c.wc, r.mask, c.nA, WA, c.rc, S0, a, b);
            leaf = trA;
            finalizeLeaf(leaf, S0, a, b, c.rc);
            recordTranscript(leaf, wl, ms);
            best0 = wl.n > 0 ? wl.slots[wl.idx[0]].maxScore : 0;
        }
    }
    write_out(outs, j, wl, ms, 0u);
}

// maxScoreMate before each window of a read: the running max of the leaf maxima of its earlier windows, from 0.
// The jobs of read t are job_start[t] .. job_start[t+1]-1, in window order.
extern "C" __global__ void mate_prefix(const u64* job_start, int nreads, const WinOut* outs, WinJob* jobs) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nreads) return;
    int cur0 = 0, cur1 = 0;
    for (u64 j = job_start[t]; j < job_start[t + 1]; j++) {
        jobs[j].mateIn[0] = cur0;
        jobs[j].mateIn[1] = cur1;
        cur0 = max_(cur0, outs[j].leafMax[0]);
        cur1 = max_(cur1, outs[j].leafMax[1]);
    }
}

// The transcripts of the window jobs packed in their order (idxptr), tr bytes each: transcript t of all, of job
// tjob[t] (its first at off[j]), to out + t * trb; their order becomes 0, 1, ... (at out + idx_base)
extern "C" __global__ void compact_slots(long long total, const u32* tjob, const u64* off, const u64* slotptr,
                                         const u64* idxptr, u64 trb, u8* out, u64 idx_base) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    u32 j = tjob[t];
    u64 i = (u64)t - off[j];
    const u32* idx = (const u32*)idxptr[j];
    const u64* src = (const u64*)(slotptr[j] + (u64)idx[i] * trb);
    u64* dst = (u64*)(out + (u64)t * trb);
    for (u64 w = 0; w < trb / 8; w++) dst[w] = src[w];
    ((u32*)(out + idx_base))[t] = (u32)i;
}
