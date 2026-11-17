// Selection: the end of ReadAlign::stitchPieces (trBest over the windows), ReadAlign::multMapSelect and
// ReadAlign::mappedFilter, one thread per read. Ported from STAR 2.7.2a.

#define MAX_MULT 64  // outFilterMultimapNmax at most (checked on the host)

struct TrRef {
    u32 job, slot;
};

struct ReadRes {
    int unmapType;  // -1 mapped, 0 other (no good windows), 1 too short, 2 too many mismatches, 3 too many loci
    u32 nTr;        // multMapSelect's nTr (more than outFilterMultimapNmax for multimappers that are dropped)
    u32 nW;         // windows with transcripts
    int maxScore;
    TrRef best;     // trBest (job = 0xFFFFFFFF: trInit)
    TrRef mult[MAX_MULT];
    u32 primary;    // index in mult of the primary alignment
    u32 mapMarker;
    u32 nbest;      // with the best alignments brought to the top of mult: how many (outMultimapperOrder Random)
};

// win_job[w]: the job of window w, or -1 when the window had no aligns
extern "C" __global__ void select_reads(int n, const SeedOut* seeds, const u32* nWin, const u64* waoff,
                                        const int* win_job, const WinOut* wouts, const u64* slotptr,
                                        const u64* idxptr, const u32* Lreads,
                                        const u32* rlen0, const u32* rlen1, const u32* mmlen, const u8* merged,
                                        ReadRes* res) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    u32 iread = (u32)t;
    u64 Lread = Lreads[iread];
    u64 outFilterMismatchNmaxTotal =
        min_(par.outFilterMismatchNmax, (u64)(par.outFilterMismatchNoverReadLmax * (double)mmlen[iread]));
    // merged: the windows are those of the merged mates (--peOverlapNbasesMin), converted back to the pair
    // (ReadAlign::peOverlapSEtoPE): trBest is the first best window, and nW stays as it is
    bool mrg = merged && merged[iread];
    ReadRes r;
    r.unmapType = -1;
    r.nTr = 0;
    r.nW = 0;
    r.maxScore = 0;
    r.best.job = 0xFFFFFFFFu;
    r.best.slot = 0;
    r.primary = 0;
    r.nbest = 0;
    r.mapMarker = seeds[t].mapMarker;
    u32 nW = nWin[t];
    int bestScore = 0;
    u64 bestGLength = 0;
    u64 trNtotal = 0;
    for (u32 iW = 0; iW < nW; iW++) {
        int j = win_job[waoff[t] + iW];
        if (j < 0) continue;
        if (trNtotal + par.alignTranscriptsPerWindowNmax >= par.alignTranscriptsPerReadNmax) break;
        u32 nWinTr = wouts[j].nWinTr;
        if (nWinTr == 0) continue;
        const Tr* slots = (const Tr*)slotptr[j];
        const u32* idx = (const u32*)idxptr[j];
        const Tr& t0 = slots[idx[0]];
        if (t0.maxScore > bestScore || (!mrg && t0.maxScore == bestScore && t0.gLength < bestGLength) ||
            (mrg && r.best.job == 0xFFFFFFFFu)) {
            r.best.job = (u32)j;
            r.best.slot = idx[0];
            bestScore = t0.maxScore;
            bestGLength = t0.gLength;
        }
        trNtotal += nWinTr;
        r.nW++;
    }
    if (r.best.job == 0xFFFFFFFFu) r.nW = 0;  // trBest->maxScore==0: MARKER_NO_GOOD_WINDOW
    else if (bestScore == 0 && !mrg) r.nW = 0;
    if (r.nW == 0 && nW > 0) r.mapMarker = MARKER_NO_GOOD_WINDOW;
    // multMapSelect
    if (r.nW > 0) {
        int maxScore = bestScore;
        r.maxScore = maxScore;
        trNtotal = 0;
        for (u32 iW = 0; iW < nW; iW++) {
            int j = win_job[waoff[t] + iW];
            if (j < 0) continue;
            if (trNtotal + par.alignTranscriptsPerWindowNmax >= par.alignTranscriptsPerReadNmax) break;
            u32 nWinTr = wouts[j].nWinTr;
            if (nWinTr == 0) continue;
            const Tr* slots = (const Tr*)slotptr[j];
            const u32* idx = (const u32*)idxptr[j];
            for (u32 iTr = 0; iTr < nWinTr; iTr++) {
                const Tr& tr = slots[idx[iTr]];
                if ((tr.maxScore + par.outFilterMultimapScoreRange) >= maxScore) {
                    if (r.nTr < MAX_MULT) {
                        r.mult[r.nTr].job = (u32)j;
                        r.mult[r.nTr].slot = idx[iTr];
                    }
                    r.nTr++;
                }
            }
            trNtotal += nWinTr;
        }
        if (r.nTr <= par.outFilterMultimapNmax && r.nTr > 0) {
            if (r.nTr == 1) {
                r.primary = 0;
            } else if (par.outSAMmultNmax != (u64)-1 || par.outMultimapperRandom) {
                // the best alignments to the top of the list (swaps, as STAR), the first one primary
                u32 nbest = 0;
                for (u32 itr = 0; itr < r.nTr; itr++) {
                    const Tr& ti = ((const Tr*)slotptr[r.mult[itr].job])[r.mult[itr].slot];
                    if (ti.maxScore == maxScore) {
                        TrRef tmp = r.mult[itr];
                        r.mult[itr] = r.mult[nbest];
                        r.mult[nbest] = tmp;
                        ++nbest;
                    }
                }
                r.nbest = nbest;
                r.primary = 0;
            } else {
                for (u32 i = 0; i < r.nTr; i++)
                    if (r.mult[i].job == r.best.job && r.mult[i].slot == r.best.slot) r.primary = i;
            }
        }
    }
    // mappedFilter
    if (r.nW == 0) {
        r.unmapType = 0;
    } else {
        const Tr& b = ((const Tr*)slotptr[r.best.job])[r.best.slot];
        if ((b.maxScore < par.outFilterScoreMin) ||
            (b.maxScore < (int)(par.outFilterScoreMinOverLread * (double)(Lread - 1))) ||
            (b.nMatch < par.outFilterMatchNmin) ||
            (b.nMatch < (u64)(par.outFilterMatchNminOverLread * (double)(Lread - 1)))) {
            r.unmapType = 1;
        } else if ((b.nMM > outFilterMismatchNmaxTotal) ||
                   ((double)b.nMM / (double)b.rLength > par.outFilterMismatchNoverLmax)) {
            r.unmapType = 2;
        } else if (r.nTr > par.outFilterMultimapNmax) {
            r.unmapType = 3;
        }
    }
    res[t] = r;
}

extern "C" __global__ void struct_sizes(u64* out) {
    out[0] = sizeof(PieceC);
    out[1] = sizeof(SeedOut);
    out[2] = sizeof(WinC);
    out[3] = sizeof(WinA);
    out[4] = sizeof(WinState);
    out[5] = sizeof(WinJob);
    out[6] = sizeof(WinOut);
    out[7] = sizeof(Tr);
    out[8] = sizeof(ReadRes);
    out[9] = sizeof(Frame2);
    out[10] = LIGHT_WA;
}

// (ChimRec is defined in chim.cu, after this file)

// --outMultimapperOrder Random (multMapSelect): shuffle the best alignments, then the others (Fisher-Yates), with the
// draws of rngMultOrder at u + uoff[t]; the first alignment is the primary
extern "C" __global__ void mult_shuffle(int n, ReadRes* res, const double* u, const u64* uoff) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    ReadRes& r = res[t];
    if (r.nW == 0 || r.nTr <= 1 || r.nTr > par.outFilterMultimapNmax) return;
    const double* x = u + uoff[t];
    int nbest = (int)r.nbest, nTr = (int)r.nTr, k = 0;
    for (int itr = nbest - 1; itr >= 1; itr--) {
        int rand1 = int(x[k++] * itr + 0.5);
        TrRef tmp = r.mult[itr];
        r.mult[itr] = r.mult[rand1];
        r.mult[rand1] = tmp;
    }
    for (int itr = nTr - nbest - 1; itr >= 1; itr--) {
        int rand1 = int(x[k++] * itr + 0.5);
        TrRef tmp = r.mult[nbest + itr];
        r.mult[nbest + itr] = r.mult[nbest + rand1];
        r.mult[nbest + rand1] = tmp;
    }
    r.primary = 0;
}
