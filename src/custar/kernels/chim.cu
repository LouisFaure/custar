// Chimeric alignments: ReadAlign::chimericDetectionOld (--chimSegmentMin > 0, --chimMultimapNmax 0), one thread per
// read, over the transcripts of its windows as select_reads walks them. Ported from STAR 2.7.2a.

struct ChimRec {
    Tr tr[2];       // trChim[0], trChim[1] (the junction shifted into place)
    Tr orig[2];     // the same before the shift: their variants (varAllele, varGenCoord) are those
    u64 chimJ0, chimJ1;
    int chimMotif;
    u32 chimRepeat0, chimRepeat1;
    u32 read;
};

// Transcript::alignScore: the score and mismatches of a transcript, recalculated (chimeric parts)
__device__ void alignScore(Tr& t, const u8* R) {
    t.maxScore = 0;
    t.nMM = 0;
    t.nMatch = 0;
    for (u32 iex = 0; iex < t.nExons; iex++) {
        for (u64 ii = 0; ii < t.exL[iex]; ii++) {
            u8 r1 = R[ii + t.exR[iex]];
            u8 g1 = genome()[ii + t.exG[iex]];
            if (r1 > 3 || g1 > 3) {
            } else if (r1 == g1) {
                ++t.maxScore;
                ++t.nMatch;
            } else {
                ++t.nMM;
                --t.maxScore;
            }
        }
    }
    for (u32 iex = 0; iex + 1 < t.nExons; iex++) {
        if (t.sjAnnot[iex] == 1) {
            t.maxScore += (int)par.sjdbScore;
        } else {
            switch (t.canonSJ[iex]) {
                case -3: break;
                case -2: t.maxScore += (int)(((i64)t.exR[iex + 1] - t.exR[iex] - t.exL[iex]) * par.scoreInsBase + par.scoreInsOpen); break;
                case -1: t.maxScore += (int)(((i64)(t.exG[iex + 1] - t.exG[iex] - t.exL[iex])) * par.scoreDelBase + par.scoreDelOpen); break;
                case 0: t.maxScore += (int)(par.scoreGapNoncan + par.scoreGap); break;
                case 1: case 2: t.maxScore += (int)par.scoreGap; break;
                case 3: case 4: t.maxScore += (int)(par.scoreGapGCAG + par.scoreGap); break;
                case 5: case 6: t.maxScore += (int)(par.scoreGapATAC + par.scoreGap); break;
            }
        }
    }
    if (par.scoreGenomicLengthLog2scale != 0) {
        u64 gl = t.exG[t.nExons - 1] + t.exL[t.nExons - 1] - t.exG[0];
        if (gl < 1) gl = 1;
        double l2 = (gl & (gl - 1)) == 0 ? (double)(63 - __clzll((long long)gl)) : log2((double)gl);
        t.maxScore += int(ceil(l2 * par.scoreGenomicLengthLog2scale - 0.5));
    }
}

__device__ __forceinline__ char gG(u64 i) { return (char)genome()[(i64)i]; }
__device__ __forceinline__ char gC(u64 i) {  // complemented genome base
    char b = (char)genome()[(i64)i];
    return b < 4 ? (char)(3 - b) : b;
}

__device__ __forceinline__ u32 chim_strand(const Tr& t) {
    if (t.intronMotifs[1] == 0 && t.intronMotifs[2] == 0) return 0;
    return ((t.Str == 0) == (t.intronMotifs[1] > 0)) ? 1 : 2;
}

__device__ bool chimericDetectionOld(const ReadRes& r, u32 t, u32 nW, const u64* waoff, const int* win_job,
                                     const WinOut* wouts, const u64* slotptr, const u64* idxptr, const u8* R,
                                     u64 Lread, const u64* readLength, ChimRec& o) {
    if (r.nW == 0 || r.best.job == 0xFFFFFFFFu) return false;  // trBest is trInit (rLength 0)
    if (r.nTr > par.chimMainSegmentMultNmax && r.nTr != 2) return false;
    const Tr& trBest = ((const Tr*)slotptr[r.best.job])[r.best.slot];
    u64 segMin = par.chimSegmentMin;
    if (!(segMin > 0 && trBest.rLength >= segMin &&
          ((u64)trBest.exR[trBest.nExons - 1] + trBest.exL[trBest.nExons - 1] + segMin <= Lread ||
           trBest.exR[0] >= segMin) &&
          trBest.intronMotifs[0] == 0 && (trBest.intronMotifs[1] == 0 || trBest.intronMotifs[2] == 0)))
        return false;

    int chimScoreBest = 0, chimScoreNext = 0;
    o.tr[0] = trBest;
    TrRef trChim1 = {0xFFFFFFFFu, 0};
    u64 roStart1 = trBest.Str == 0 ? trBest.exR[0]
                                   : Lread - trBest.exR[trBest.nExons - 1] - trBest.exL[trBest.nExons - 1];
    u64 roEnd1 = trBest.Str == 0 ? (u64)trBest.exR[trBest.nExons - 1] + trBest.exL[trBest.nExons - 1] - 1
                                 : Lread - trBest.exR[0] - 1;
    if (roStart1 > readLength[0]) roStart1--;
    if (roEnd1 > readLength[0]) roEnd1--;
    u32 chimStrBest = 0;
    u32 chimStr = chim_strand(trBest);

    u64 trNtotal = 0;
    for (u32 iW = 0; iW < nW; iW++) {
        int j = win_job[waoff[t] + iW];
        if (j < 0) continue;
        if (trNtotal + par.alignTranscriptsPerWindowNmax >= par.alignTranscriptsPerReadNmax) break;
        u32 nWinTr = wouts[j].nWinTr;
        if (nWinTr == 0) continue;
        trNtotal += nWinTr;
        const Tr* slots = (const Tr*)slotptr[j];
        const u32* idx = (const u32*)idxptr[j];
        bool bestWin = ((u32)j == r.best.job && idx[0] == r.best.slot);
        for (u32 iWt = 0; iWt < nWinTr; iWt++) {
            if (!bestWin && iWt > 0) break;
            if (bestWin && iWt == 0) continue;
            const Tr& tw = slots[idx[iWt]];
            if (tw.intronMotifs[0] > 0) continue;
            u32 chimStr1 = chim_strand(tw);
            if (chimStr != 0 && chimStr1 != 0 && chimStr != chimStr1) continue;
            u64 roStart2 = tw.Str == 0 ? tw.exR[0] : Lread - tw.exR[tw.nExons - 1] - tw.exL[tw.nExons - 1];
            u64 roEnd2 = tw.Str == 0 ? (u64)tw.exR[tw.nExons - 1] + tw.exL[tw.nExons - 1] - 1 : Lread - tw.exR[0] - 1;
            if (roStart2 > readLength[0]) roStart2--;
            if (roEnd2 > readLength[0]) roEnd2--;
            u64 chimOverlap = roStart2 > roStart1 ? (roStart2 > roEnd1 ? 0 : roEnd1 - roStart2 + 1)
                                                  : (roEnd2 < roStart1 ? 0 : roEnd2 - roStart1 + 1);
            bool diffMates = (roEnd1 < readLength[0] && roStart2 >= readLength[0]) ||
                             (roEnd2 < readLength[0] && roStart1 >= readLength[0]);
            if (roEnd1 > segMin + roStart1 + chimOverlap && roEnd2 > segMin + roStart2 + chimOverlap &&
                (diffMates || ((roEnd1 + par.chimSegmentReadGapMax + 1) >= roStart2 &&
                               (roEnd2 + par.chimSegmentReadGapMax + 1) >= roStart1))) {
                int chimScore = trBest.maxScore + tw.maxScore - (int)chimOverlap;
                u64 overlap1 = 0;
                if (iWt > 0 && chimScoreBest > 0) overlap1 = blocksOverlap(o.tr[1], tw);
                if (chimScore > chimScoreBest) {
                    o.tr[1] = tw;
                    trChim1.job = (u32)j;
                    trChim1.slot = idx[iWt];
                    if (overlap1 == 0) chimScoreNext = chimScoreBest;
                    chimScoreBest = chimScore;
                    o.tr[1].roStart = o.tr[1].roStr == 0 ? o.tr[1].rStart : Lread - o.tr[1].rStart - o.tr[1].rLength;
                    o.tr[1].cStart = o.tr[1].gStart - gen.chrStart[o.tr[1].Chr];
                    chimStrBest = chimStr1;
                } else if (chimScore > chimScoreNext && overlap1 == 0) {
                    chimScoreNext = chimScore;
                }
            }
        }
    }
    int rl01 = (int)(readLength[0] + readLength[1]);
    if (!(chimScoreBest >= par.chimScoreMin && chimScoreBest + par.chimScoreDropMax >= rl01)) return false;
    if (r.nTr > par.chimMainSegmentMultNmax) {  // nTr == 2: the second segment must be the other alignment
        bool m0 = r.mult[0].job == trChim1.job && r.mult[0].slot == trChim1.slot;
        bool m1 = r.mult[1].job == trChim1.job && r.mult[1].slot == trChim1.slot;
        if (!m0 && !m1) return false;
    }
    if (chimStr == 0) chimStr = chimStrBest;
    if (chimScoreNext + par.chimScoreSeparation >= chimScoreBest) return false;
    if (o.tr[0].roStart > o.tr[1].roStart) {
        Tr tmp = o.tr[0];
        o.tr[0] = o.tr[1];
        o.tr[1] = tmp;
    }
    o.orig[0] = o.tr[0];
    o.orig[1] = o.tr[1];
    Tr& t0 = o.tr[0];
    Tr& t1 = o.tr[1];
    u32 e0 = t0.Str == 1 ? 0 : t0.nExons - 1;
    u32 e1 = t1.Str == 0 ? 0 : t1.nExons - 1;
    u64 chimJ0 = 0, chimJ1 = 0;
    u32 chimRepeat0 = 0, chimRepeat1 = 0;
    int chimMotif = 0;
    if (t0.exFrag[e0] > t1.exFrag[e1]) {
        return false;
    } else if (t0.exFrag[e0] < t1.exFrag[e1]) {  // the mates bracket the junction
        chimMotif = -1;
        chimJ0 = t0.Str == 1 ? t0.exG[e0] - 1 : t0.exG[e0] + t0.exL[e0];
        chimJ1 = t1.Str == 0 ? t1.exG[e1] - 1 : t1.exG[e1] + t1.exL[e1];
    } else {  // the junction is within a mate
        if (!(t0.exL[e0] >= par.chimJunctionOverhangMin && t1.exL[e1] >= par.chimJunctionOverhangMin)) return false;
        u64 roStart0 = t0.Str == 0 ? t0.exR[e0] : Lread - t0.exR[e0] - t0.exL[e0];
        u64 roStartB = t1.Str == 0 ? t1.exR[e1] : Lread - t1.exR[e1] - t1.exL[e1];
        u64 jR, jRbest = 0;
        int jScore = 0, jMotif = 0, jScoreBest = -999999, jScoreJ = 0;
        u64 jRmax = roStartB + t1.exL[e1];
        jRmax = jRmax > roStart0 ? jRmax - roStart0 - 1 : 0;
        bool chimN = true;
        for (jR = 0; jR < jRmax; jR++) {
            if (jR == readLength[0]) jR++;
            char bR = (char)R[roStart0 + jR];
            char b0, b1;
            if (t0.Str == 0) b0 = gG(t0.exG[e0] + jR);
            else b0 = gC(t0.exG[e0] + t0.exL[e0] - 1 - jR);
            if (t1.Str == 0) b1 = gG(t1.exG[e1] - roStartB + roStart0 + jR);
            else b1 = gC(t1.exG[e1] + t1.exL[e1] - 1 + roStartB - roStart0 - jR);
            if ((par.chimFilterGenomicN && (b0 > 3 || b1 > 3)) || bR > 3) {
                chimN = false;
                break;
            }
            char b01, b02, b11, b12;
            if (t0.Str == 0) {
                b01 = gG(t0.exG[e0] + jR + 1);
                b02 = gG(t0.exG[e0] + jR + 2);
            } else {
                b01 = gC(t0.exG[e0] + t0.exL[e0] - 1 - jR - 1);
                b02 = gC(t0.exG[e0] + t0.exL[e0] - 1 - jR - 2);
            }
            if (t1.Str == 0) {
                b11 = gG(t1.exG[e1] - roStartB + roStart0 + jR - 1);
                b12 = gG(t1.exG[e1] - roStartB + roStart0 + jR);
            } else {
                b11 = gC(t1.exG[e1] + t1.exL[e1] - 1 + roStartB - roStart0 - jR + 1);
                b12 = gC(t1.exG[e1] + t1.exL[e1] - 1 + roStartB - roStart0 - jR);
            }
            jMotif = 0;
            if (b01 == 2 && b02 == 3 && b11 == 0 && b12 == 2) {
                if (chimStr != 2) jMotif = 1;
            } else if (b01 == 1 && b02 == 3 && b11 == 0 && b12 == 1) {
                if (chimStr != 1) jMotif = 2;
            }
            if (bR == b0 && bR != b1) jScore++;
            else if (bR != b0 && bR == b1) jScore--;
            jScoreJ = jMotif == 0 ? jScore + (int)par.chimScoreJunctionNonGTAG : jScore;
            if (jScoreJ > jScoreBest || (jScoreJ == jScoreBest && jMotif > 0)) {
                chimMotif = jMotif;
                jRbest = jR;
                jScoreBest = jScoreJ;
            }
        }
        if (!chimN) return false;
        if (chimMotif == 0) {
            chimScoreBest += 1 + (int)par.chimScoreJunctionNonGTAG;
            if (!(chimScoreBest >= par.chimScoreMin && chimScoreBest + par.chimScoreDropMax >= rl01)) return false;
        }
        if (t0.Str == 1) {
            t0.exR[e0] += t0.exL[e0] - jRbest - 1;
            t0.exG[e0] += t0.exL[e0] - jRbest - 1;
            t0.exL[e0] = (u32)(jRbest + 1);
            chimJ0 = t0.exG[e0] - 1;
        } else {
            t0.exL[e0] = (u32)(jRbest + 1);
            chimJ0 = t0.exG[e0] + t0.exL[e0];
        }
        if (t1.Str == 0) {
            t1.exR[e1] += (u32)(roStart0 + jRbest + 1 - roStartB);
            t1.exG[e1] += roStart0 + jRbest + 1 - roStartB;
            t1.exL[e1] = (u32)(roStartB + t1.exL[e1] - roStart0 - jRbest - 1);
            chimJ1 = t1.exG[e1] - 1;
        } else {
            u64 l1 = roStartB + t1.exL[e1] - roStart0 - jRbest - 1;  // 64 bits in STAR: may wrap below 0
            t1.exL[e1] = (u32)l1;
            chimJ1 = t1.exG[e1] + l1;
        }
        char b0, b1;
        for (jR = 0; jR < 100; jR++) {
            b0 = t0.Str == 0 ? gG(chimJ0 + jR) : gC(chimJ0 - jR);
            b1 = t1.Str == 0 ? gG(chimJ1 + 1 + jR) : gC(chimJ1 - 1 - jR);
            if (b0 != b1) break;
        }
        chimRepeat1 = (u32)jR;
        for (jR = 0; jR < 100; jR++) {
            b0 = t0.Str == 0 ? gG(chimJ0 - 1 - jR) : gC(chimJ0 + 1 + jR);
            b1 = t1.Str == 0 ? gG(chimJ1 - jR) : gC(chimJ1 + jR);
            if (b0 != b1) break;
        }
        chimRepeat0 = (u32)jR;
    }
    u64 dist = t0.Str == 0 ? chimJ1 - chimJ0 + 1ULL : chimJ0 - chimJ1 + 1ULL;
    if (t0.Str != t1.Str || t0.Chr != t1.Chr || dist > (chimMotif >= 0 ? par.alignIntronMax : par.alignMatesGapMax)) {
        if (chimMotif >= 0 && (t0.exL[e0] < par.chimJunctionOverhangMin + chimRepeat0 ||
                               t1.exL[e1] < par.chimJunctionOverhangMin + chimRepeat1))
            return false;
        o.chimJ0 = chimJ0;
        o.chimJ1 = chimJ1;
        o.chimMotif = chimMotif;
        o.chimRepeat0 = chimRepeat0;
        o.chimRepeat1 = chimRepeat1;
        o.read = t;
        return true;
    }
    return false;
}

// cand null: flag[t] = the read is chimeric; else the records of the reads cand[0..n)
extern "C" __global__ void chim_detect(int n, const u32* cand, const ReadRes* res, const u32* nWin, const u64* waoff,
                                       const int* win_job, const WinOut* wouts, const u64* slotptr,
                                       const u64* idxptr, const u8* R0, const u64* roff, const u32* Lreads,
                                       const u32* rlen0, const u32* rlen1, const u8* skip, u32* flag,
                                       ChimRec* out) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    u32 t = cand ? cand[k] : (u32)k;
    u64 readLength[2] = {rlen0[t], rlen1[t]};
    ChimRec o;
    bool yes = !(skip && skip[t]) && chimericDetectionOld(res[t], t, nWin[t], waoff, win_job, wouts, slotptr, idxptr, R0 + roff[t],
                                    Lreads[t], readLength, o);
    if (cand) out[k] = o;
    else flag[t] = yes ? 1 : 0;
}

extern "C" __global__ void chim_sizes(u64* out) { out[0] = sizeof(ChimRec); }

// ---- chimericDetectionMult (--chimMultimapNmax > 0) ----

struct ChimMRec {
    Tr a1, a2;         // the two segments, stitched (al1, al2)
    u64 chimJ1, chimJ2;
    int chimMotif;
    u32 chimRepeat1, chimRepeat2;
    int chimScore;
    u32 read, chimN;
    int chimScoreBest, maxNonChim;
    u32 mergedL;       // the length of the merged mates (--peOverlapNbasesMin, PEmerged), or 0
    u32 pad;
};

struct Seg {  // ChimericSegment
    u32 str;
    u64 roS, roE;
};

__device__ void make_seg(const Tr& a, u64 Lread, const u64* readLength, Seg& s) {
    if ((a.intronMotifs[1] == 0 && a.intronMotifs[2] == 0) || (a.intronMotifs[1] > 0 && a.intronMotifs[2] > 0))
        s.str = 0;
    else if ((a.Str == 0) == (a.intronMotifs[1] > 0))
        s.str = 1;
    else
        s.str = 2;
    s.roS = a.Str == 0 ? a.exR[0] : Lread - a.exR[a.nExons - 1] - a.exL[a.nExons - 1];
    s.roE = a.Str == 0 ? (u64)a.exR[a.nExons - 1] + a.exL[a.nExons - 1] - 1 : Lread - a.exR[0] - 1;
    if (s.roS > readLength[0]) s.roS--;
    if (s.roE > readLength[0]) s.roE--;
}

__device__ __forceinline__ bool seg_check(const Tr& a) {
    return a.rLength >= par.chimSegmentMin && a.intronMotifs[0] == 0;
}

__device__ int chimericAlignScore(int m1, const Seg& s1, int m2, const Seg& s2, const u64* readLength) {
    u64 chimOverlap = s2.roS > s1.roS ? (s2.roS > s1.roE ? 0 : s1.roE - s2.roS + 1)
                                      : (s2.roE < s1.roS ? 0 : s2.roE - s1.roS + 1);
    bool diffMates = (s1.roE < readLength[0] && s2.roS >= readLength[0]) ||
                     (s2.roE < readLength[0] && s1.roS >= readLength[0]);
    u64 segMin = par.chimSegmentMin;
    if (s1.roE > segMin + s1.roS + chimOverlap && s2.roE > segMin + s2.roS + chimOverlap &&
        (diffMates || ((s1.roE + par.chimSegmentReadGapMax + 1) >= s2.roS &&
                       (s2.roE + par.chimSegmentReadGapMax + 1) >= s1.roS)))
        return m1 + m2 - (int)chimOverlap;
    return 0;
}

// ChimericAlign: constructor, chimericCheck and chimericStitching. Returns false when chimericCheck fails; o.chimScore
// is the score after stitching (0 when rejected)
__device__ bool chim_align(const Tr& t1, const Seg& s1, const Tr& t2, const Seg& s2, int chimScore, const u8* R0,
                           const u8* R2, u64 Lread, const u64* readLength, ChimMRec& o) {
    bool sw = t1.roStart > t2.roStart;
    o.a1 = sw ? t2 : t1;
    o.a2 = sw ? t1 : t2;
    Tr& a1 = o.a1;
    Tr& a2 = o.a2;
    u32 ex1 = a1.Str == 1 ? 0 : a1.nExons - 1;
    u32 ex2 = a2.Str == 0 ? 0 : a2.nExons - 1;
    if (!(a1.exFrag[ex1] <= a2.exFrag[ex2])) return false;
    if (!(a1.exFrag[ex1] < a2.exFrag[ex2] ||
          (a1.exL[ex1] >= par.chimJunctionOverhangMin && a2.exL[ex2] >= par.chimJunctionOverhangMin)))
        return false;
    o.chimScore = chimScore;
    u32 chimStr = s1.str > s2.str ? s1.str : s2.str;
    o.chimRepeat1 = 0; o.chimRepeat2 = 0; o.chimJ1 = 0; o.chimJ2 = 0; o.chimMotif = 0;
    if (a1.exFrag[ex1] < a2.exFrag[ex2]) {
        o.chimMotif = -1;
        o.chimJ1 = a1.Str == 1 ? a1.exG[ex1] - 1 : a1.exG[ex1] + a1.exL[ex1];
        o.chimJ2 = a2.Str == 0 ? a2.exG[ex2] - 1 : a2.exG[ex2] + a2.exL[ex2];
    } else {
        u64 roStart0 = a1.Str == 0 ? a1.exR[ex1] : Lread - a1.exR[ex1] - a1.exL[ex1];
        u64 roStart1 = a2.Str == 0 ? a2.exR[ex2] : Lread - a2.exR[ex2] - a2.exL[ex2];
        u64 jR, jRbest = 0;
        int jScore = 0, jMotif = 0, jScoreBest = -999999, jScoreJ = 0;
        u64 jRmax = roStart1 + a2.exL[ex2];
        jRmax = jRmax > roStart0 ? jRmax - roStart0 - 1 : 0;
        for (jR = 0; jR < jRmax; jR++) {
            if (jR == readLength[0]) jR++;
            char bR = (char)R0[roStart0 + jR];
            char b0 = a1.Str == 0 ? gG(a1.exG[ex1] + jR) : gC(a1.exG[ex1] + a1.exL[ex1] - 1 - jR);
            char b1 = a2.Str == 0 ? gG(a2.exG[ex2] - roStart1 + roStart0 + jR)
                                  : gC(a2.exG[ex2] + a2.exL[ex2] - 1 + roStart1 - roStart0 - jR);
            if ((par.chimFilterGenomicN && (b0 > 3 || b1 > 3)) || bR > 3) {
                o.chimScore = 0;
                return true;
            }
            char b01, b02, b11, b12;
            if (a1.Str == 0) {
                b01 = gG(a1.exG[ex1] + jR + 1);
                b02 = gG(a1.exG[ex1] + jR + 2);
            } else {
                b01 = gC(a1.exG[ex1] + a1.exL[ex1] - 1 - jR - 1);
                b02 = gC(a1.exG[ex1] + a1.exL[ex1] - 1 - jR - 2);
            }
            if (a2.Str == 0) {
                b11 = gG(a2.exG[ex2] - roStart1 + roStart0 + jR - 1);
                b12 = gG(a2.exG[ex2] - roStart1 + roStart0 + jR);
            } else {
                b11 = gC(a2.exG[ex2] + a2.exL[ex2] - 1 + roStart1 - roStart0 - jR + 1);
                b12 = gC(a2.exG[ex2] + a2.exL[ex2] - 1 + roStart1 - roStart0 - jR);
            }
            jMotif = 0;
            if (b01 == 2 && b02 == 3 && b11 == 0 && b12 == 2) {
                if (chimStr != 2) jMotif = 1;
            } else if (b01 == 1 && b02 == 3 && b11 == 0 && b12 == 1) {
                if (chimStr != 1) jMotif = 2;
            }
            if (bR == b0 && bR != b1) jScore++;
            else if (bR != b0 && bR == b1) jScore--;
            jScoreJ = jMotif == 0 ? jScore + (int)par.chimScoreJunctionNonGTAG : jScore;
            if (jScoreJ > jScoreBest || (jScoreJ == jScoreBest && jMotif > 0)) {
                o.chimMotif = jMotif;
                jRbest = jR;
                jScoreBest = jScoreJ;
            }
        }
        if (a1.Str == 1) {
            a1.exR[ex1] += a1.exL[ex1] - jRbest - 1;
            a1.exG[ex1] += a1.exL[ex1] - jRbest - 1;
            a1.exL[ex1] = (u32)(jRbest + 1);
            o.chimJ1 = a1.exG[ex1] - 1;
        } else {
            a1.exL[ex1] = (u32)(jRbest + 1);
            o.chimJ1 = a1.exG[ex1] + a1.exL[ex1];
        }
        if (a2.Str == 0) {
            a2.exR[ex2] += (u32)(roStart0 + jRbest + 1 - roStart1);
            a2.exG[ex2] += roStart0 + jRbest + 1 - roStart1;
            a2.exL[ex2] = (u32)(roStart1 + a2.exL[ex2] - roStart0 - jRbest - 1);
            o.chimJ2 = a2.exG[ex2] - 1;
        } else {
            u64 l2 = roStart1 + a2.exL[ex2] - roStart0 - jRbest - 1;  // 64 bits in STAR: may wrap below 0
            a2.exL[ex2] = (u32)l2;
            o.chimJ2 = a2.exG[ex2] + l2;
        }
        char b0, b1;
        for (jR = 0; jR < 100; jR++) {
            b0 = a1.Str == 0 ? gG(o.chimJ1 + jR) : gC(o.chimJ1 - jR);
            b1 = a2.Str == 0 ? gG(o.chimJ2 + 1 + jR) : gC(o.chimJ2 - 1 - jR);
            if (b0 != b1) break;
        }
        o.chimRepeat2 = (u32)jR;
        for (jR = 0; jR < 100; jR++) {
            b0 = a1.Str == 0 ? gG(o.chimJ1 - 1 - jR) : gC(o.chimJ1 + 1 + jR);
            b1 = a2.Str == 0 ? gG(o.chimJ2 - jR) : gC(o.chimJ2 + jR);
            if (b0 != b1) break;
        }
        o.chimRepeat1 = (u32)jR;
    }
    if (o.chimMotif >= 0 &&
        (a1.exL[ex1] < par.chimJunctionOverhangMin || a2.exL[ex2] < par.chimJunctionOverhangMin)) {
        o.chimScore = 0;
        return true;
    }
    alignScore(a1, a1.roStr == 0 ? R0 : R2);
    alignScore(a2, a2.roStr == 0 ? R0 : R2);
    o.chimScore = a1.maxScore + a2.maxScore + (o.chimMotif == 0 ? (int)par.chimScoreJunctionNonGTAG : 0);
    return true;
}

// chimericDetectionMult in steps, so that a read with thousands of transcripts does not hold one thread through all
// their pairs (STAR's scan, over the windows before wEnd, of every pair p < q of their transcripts in order):
//   chim_mult_ntr    a thread per read: the reads looked at, their transcripts in the scan (ntr) and maxNonChim
//   chim_mult_flat   a thread per read: its transcripts in the scan's order, and their segments
//   chim_mult_pairs  a warp per transcript p: the q after it whose pair passes the gates that do not depend on the
//                    scan's running chimScoreBest, in order (counted, then written)
//   chim_mult        a thread per read: STAR's scan over those pairs only. The others do nothing in STAR's scan, so
//                    the running chimScoreBest and the records are the same.

// chimericDetection's gate: the reads looked at, and their maxNonChim (trBest->maxScore)
__device__ bool chim_mult_looked(const ReadRes& r, u32 t, const u64* slotptr, const u8* skip, int merged,
                                 u64 readLength0, u64 readLength1, int& maxNonChim) {
    // trBest->maxScore <= readLength[0] + readLength[1] - chimNonchimScoreDropMin; the merged mates
    // (chimericDetectionPEmerged) are gated on the pair's alignments, by the caller
    if (!(r.nW > 0 && r.best.job != 0xFFFFFFFFu && !(skip && skip[t]))) return false;
    maxNonChim = ((const Tr*)slotptr[r.best.job])[r.best.slot].maxScore;
    return merged || maxNonChim <= (int)(readLength0 + readLength1) - (int)par.chimNonchimScoreDropMin;
}

// the windows with transcripts, as select_reads walks them: those before wEnd with a job and transcripts
__device__ u32 chim_mult_wend(u32 t, u32 nW, const u64* waoff, const int* win_job, const WinOut* wouts, u64& trN) {
    trN = 0;
    for (u32 iW = 0; iW < nW; iW++) {
        int j = win_job[waoff[t] + iW];
        if (j < 0 || wouts[j].nWinTr == 0) continue;
        if (trN + par.alignTranscriptsPerWindowNmax >= par.alignTranscriptsPerReadNmax) return iW;
        trN += wouts[j].nWinTr;
    }
    return nW;
}

extern "C" __global__ void chim_mult_ntr(int n, const ReadRes* res, const u32* nWin, const u64* waoff,
                                         const int* win_job, const WinOut* wouts, const u64* slotptr,
                                         const u32* rlen0, const u32* rlen1, const u8* skip, int merged, u32* ntr,
                                         int* mnc) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int maxNonChim = 0;
    u64 trN = 0;
    if (chim_mult_looked(res[t], t, slotptr, skip, merged, rlen0[t], rlen1[t], maxNonChim))
        chim_mult_wend(t, nWin[t], waoff, win_job, wouts, trN);
    ntr[t] = (u32)trN;
    mnc[t] = maxNonChim;
}

extern "C" __global__ void chim_mult_flat(int n, int a0, const u64* tr_off, const u32* nWin, const u64* waoff,
                                          const int* win_job, const WinOut* wouts, const u64* slotptr,
                                          const u64* idxptr, const u32* Lreads, const u32* rlen0, const u32* rlen1,
                                          u64* ftr, u32* fread, u64* fro, u32* fstr, int* fsc, u8* fok) {
    int t = a0 + blockIdx.x * blockDim.x + threadIdx.x;  // (the reads a0..n-1 of a range)
    if (t >= n || tr_off[t] == tr_off[t + 1]) return;
    u64 readLength[2] = {rlen0[t], rlen1[t]};
    u64 trN, f = tr_off[t];
    u32 wEnd = chim_mult_wend(t, nWin[t], waoff, win_job, wouts, trN);
    for (u32 iW = 0; iW < wEnd; iW++) {
        int jj = win_job[waoff[t] + iW];
        if (jj < 0 || wouts[jj].nWinTr == 0) continue;
        const Tr* sl = (const Tr*)slotptr[jj];
        const u32* ix = (const u32*)idxptr[jj];
        for (u32 iA = 0; iA < wouts[jj].nWinTr; iA++, f++) {
            const Tr& a = sl[ix[iA]];
            Seg sg;
            make_seg(a, Lreads[t], readLength, sg);
            ftr[f] = (u64)&a;
            fread[f] = (u32)t;
            fro[2 * f] = sg.roS;
            fro[2 * f + 1] = sg.roE;
            fstr[f] = sg.str;
            fsc[f] = a.maxScore;
            fok[f] = seg_check(a);
        }
    }
}

__device__ __forceinline__ Seg seg_at(u64 f, const u64* fro, const u32* fstr) {
    Seg s;
    s.str = fstr[f];
    s.roS = fro[2 * f];
    s.roE = fro[2 * f + 1];
    return s;
}

// a warp per transcript p: cq null, ccount[p] = the q of its pairs that pass; else write them at coff[p]
extern "C" __global__ void chim_mult_pairs(long long nf, const u64* tr_off, const u32* fread, const u64* fro,
                                           const u32* fstr, const int* fsc, const u8* fok, const u32* rlen0,
                                           const u32* rlen1, const int* mnc, u32* ccount, const u64* coff, u32* cq) {
    long long p = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    u32 lane = threadIdx.x % 32;
    if (p >= nf) return;  // (the whole warp)
    u32 found = 0;
    if (fok[p]) {
        u32 t = fread[p];
        u64 readLength[2] = {rlen0[t], rlen1[t]};
        int maxPossible = (int)(readLength[0] + readLength[1]);
        int maxNonChim = mnc[t];
        Seg s1 = seg_at(p, fro, fstr);
        int m1 = fsc[p];
        u64 end = tr_off[t + 1];
        for (u64 c = p + 1; c < end; c += 32) {
            u64 q = c + lane;
            bool pass = false;
            if (q < end && fok[q]) {
                Seg s2 = seg_at(q, fro, fstr);
                if (!(s1.str != 0 && s2.str != 0 && s2.str != s1.str)) {
                    int chimScore = chimericAlignScore(m1, s1, fsc[q], s2, readLength);
                    pass = chimScore > maxNonChim && chimScore >= maxPossible - (int)par.chimScoreDropMax &&
                           chimScore >= (int)par.chimScoreMin;
                }
            }
            unsigned b = __ballot_sync(0xffffffffu, pass);
            if (cq && pass) cq[coff[p] + found + __popc(b & ((1u << lane) - 1))] = (u32)q;
            found += __popc(b);
        }
    }
    if (!cq && lane == 0) ccount[p] = found;
}

// The scan of chimericDetectionMult over the pairs that passed chim_mult_pairs, transcripts f0 .. f1 of the read.
// pass 0: the final chimScoreBest; pass 1: chimN, the alignments within multimapScoreRange of `best`; pass 2: write
// them to out
__device__ u32 chim_mult_scan(int pass, int best, u64 f0, u64 f1, const u64* ftr, const u64* fro, const u32* fstr,
                              const int* fsc, const u64* coff, const u32* cq, const u8* R0, const u8* R2, u64 Lread,
                              const u64* readLength, int maxNonChim, int& chimScoreBest, ChimMRec* out) {
    int range = (int)par.chimMultimapScoreRange;
    chimScoreBest = 0;
    u32 count = 0;
    ChimMRec cur;
    for (u64 p = f0; p < f1; p++) {
        if (coff[p] == coff[p + 1]) continue;
        const Tr& t1 = *(const Tr*)ftr[p];
        Seg s1 = seg_at(p, fro, fstr);
        for (u64 c = coff[p]; c < coff[p + 1]; c++) {
            u32 q = cq[c];
            const Tr& t2 = *(const Tr*)ftr[q];
            Seg s2 = seg_at(q, fro, fstr);
            int chimScore = chimericAlignScore(fsc[p], s1, fsc[q], s2, readLength);
            if (chimScore >= chimScoreBest - range) {
                if (!chim_align(t1, s1, t2, s2, chimScore, R0, R2, Lread, readLength, cur)) continue;
                if (cur.chimScore > maxNonChim) {
                    if (cur.chimScore > chimScoreBest) chimScoreBest = cur.chimScore;
                    if (pass >= 1 && cur.chimScore >= best - range) {
                        if (pass == 2) out[count] = cur;
                        count++;
                    }
                }
            }
        }
    }
    return count;
}

// cand null: count[t] = the chimeric alignments of read t (0: not chimeric); else write the records of the reads
// cand[0..n) at rec_off
extern "C" __global__ void chim_mult(int n, int a0, const u32* cand, const u64* tr_off, const u64* ftr, const u64* fro,
                                     const u32* fstr, const int* fsc, const u64* coff, const u32* cq, const int* mnc,
                                     const u8* R0, const u8* R2, const u64* roff, const u32* Lreads,
                                     const u32* rlen0, const u32* rlen1, int merged, u32* count, const u64* rec_off,
                                     ChimMRec* out) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    u32 t = cand ? cand[k] : (u32)(a0 + k);  // (cand null: the reads a0..a0+n-1)
    u64 readLength[2] = {rlen0[t], rlen1[t]};
    u64 f0 = tr_off[t], f1 = tr_off[t + 1];
    u32 c = 0;
    if (coff[f1] > coff[f0]) {  // (a read looked at with no pair through the gates: chimScoreBest 0)
        int maxNonChim = mnc[t];
        const u8* r0 = R0 + roff[t];
        const u8* r2 = R2 + roff[t];
        int best, b2;
        chim_mult_scan(0, 0, f0, f1, ftr, fro, fstr, fsc, coff, cq, r0, r2, Lreads[t], readLength, maxNonChim, best,
                       0);
        if (best > 0) {
            c = chim_mult_scan(1, best, f0, f1, ftr, fro, fstr, fsc, coff, cq, r0, r2, Lreads[t], readLength,
                               maxNonChim, b2, 0);
            if (c > par.chimMultimapNmax) c = 0;
            if (c > 0 && cand) {
                ChimMRec* o = out + rec_off[k];
                chim_mult_scan(2, best, f0, f1, ftr, fro, fstr, fsc, coff, cq, r0, r2, Lreads[t], readLength,
                               maxNonChim, b2, o);
                for (u32 i = 0; i < c; i++) {
                    o[i].read = t;
                    o[i].chimN = c;
                    o[i].chimScoreBest = best;
                    o[i].maxNonChim = maxNonChim;
                    o[i].mergedL = merged ? (u32)Lreads[t] : 0;
                    o[i].pad = 0;
                }
            }
        }
    }
    if (!cand) count[t] = c;
}

extern "C" __global__ void chim_mult_sizes(u64* out) { out[0] = sizeof(ChimMRec); }
