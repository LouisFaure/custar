// --peOverlapNbasesMin: the transcripts of the merged mates converted back to the pair (Transcript::peOverlapSEtoPE,
// ReadAlign::peOverlapSEtoPE). Ported from STAR 2.7.2a.

// t: a transcript of the merged read (merged length mLread); o: t on the pair (readLength, Lread)
__device__ void peOverlapSEtoPE(const Tr& t, Tr& o, const u32* mateStart, const u64* readLength, u64 mLread,
                                u64 Lread) {
    u64 mLen[2] = {readLength[t.Str], readLength[1 - t.Str]};
    u64 mSta2[2] = {0, mLen[0] + 1};
    u64 mSta[2] = {mateStart[0], mateStart[1]};
    if (t.Str == 1) {
        for (int ii = 0; ii < 2; ii++) mSta[ii] = mLread - readLength[ii] - mSta[ii];
        u64 x = mSta[0];
        mSta[0] = mSta[1];
        mSta[1] = x;
    }
    u64 mEnd[2] = {mSta[0] + mLen[0], mSta[1] + mLen[1]};
    // *trInit (reset), then the exons
    o.extendL = 0;
    o.primaryFlag = 0;
    o.rStart = 0; o.roStart = 0; o.rLength = 0; o.gStart = 0; o.gLength = 0;
    o.maxScore = 0; o.nMatch = 0; o.nMM = 0;
    o.nGap = 0; o.lGap = 0; o.lDel = 0; o.lIns = 0; o.nDel = 0; o.nIns = 0;
    o.nUnique = o.nAnchor = 0;
    o.iFrag = 0;
    o.pad0 = 1;  // *trInit: no variants (varAllele empty)
    u32 n = 0;
    for (u32 imate = 0; imate < 2; imate++) {
        for (u32 iex = 0; iex < t.nExons; iex++) {
            u64 r = t.exR[iex], l = t.exL[iex];
            if (r >= mEnd[imate] || r + l <= mSta[imate]) continue;
            if (n >= MAX_N_EXONS) break;
            o.exFrag[n] = (u8)(imate == 0 ? t.Str : 1 - t.Str);
            o.exSjA[n] = t.exSjA[iex];
            if (iex + 1 < t.nExons) {
                o.canonSJ[n] = t.canonSJ[iex];
                o.sjAnnot[n] = t.sjAnnot[iex];
                o.sjStr[n] = t.sjStr[iex];
                o.shiftSJ[n][0] = t.shiftSJ[iex][0];
                o.shiftSJ[n][1] = t.shiftSJ[iex][1];
            }
            if (r >= mSta[imate]) {
                o.exG[n] = t.exG[iex];
                o.exL[n] = (u32)l;
                o.exR[n] = (u32)(r - mSta[imate] + mSta2[imate]);
            } else {
                o.exR[n] = (u32)mSta2[imate];
                u64 delta = mSta[imate] - r;
                o.exL[n] = (u32)(l - delta);
                o.exG[n] = t.exG[iex] + delta;
            }
            if (r + l > mEnd[imate]) o.exL[n] -= (u32)(r + l - mEnd[imate]);
            ++n;
        }
        if (n > 0) {
            o.canonSJ[n - 1] = -3;
            o.sjAnnot[n - 1] = 0;
            o.sjStr[n - 1] = 0;
            o.shiftSJ[n - 1][0] = 0;
            o.shiftSJ[n - 1][1] = 0;
        }
    }
    o.nExons = n;
    for (int ii = 0; ii < 3; ii++) o.intronMotifs[ii] = t.intronMotifs[ii];
    o.sjMotifStrand = t.sjMotifStrand;
    o.Chr = t.Chr;
    o.Str = t.Str;
    o.roStr = t.roStr;
    o.gStart = t.gStart;
    o.gLength = t.gLength;
    o.cStart = t.cStart;
    o.rLength = 0;
    for (u32 iex = 0; iex < n; iex++) o.rLength += o.exL[iex];
    o.mappedLength = o.rLength;
    o.rStart = n > 0 ? o.exR[0] : 0;
    o.roStart = (o.roStr == 0) ? o.rStart : Lread - o.rStart - o.rLength;
    o.nGap = t.nGap;
    o.lGap = t.lGap;
    o.nDel = t.nDel;
    o.nIns = t.nIns;
    o.lDel = t.nDel;  // sic (Transcript::peOverlapSEtoPE)
    o.lIns = t.lIns;
    o.nUnique = t.nUnique;
    o.nAnchor = t.nAnchor;
}

// For each merged read m (pair pair[m]), every transcript of its windows converted in place and rescored on the
// pair, and the best of each window swapped to its front
extern "C" __global__ void pe_convert(int n, const u32* pair, const u32* mnW, const u64* mwaoff, const int* mwin_job,
                                      const WinOut* mouts, const u64* slotptr, const u64* idxptr,
                                      const u32* mateStart, const u32* mLreads, const u32* Lreads, const u32* rlen0,
                                      const u32* rlen1, const u8* R0, const u8* R2, const u64* roff) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n) return;
    u32 t = pair[m];
    u64 readLength[2] = {rlen0[t], rlen1[t]};
    for (u32 iW = 0; iW < mnW[m]; iW++) {
        int j = mwin_job[mwaoff[m] + iW];
        if (j < 0) continue;
        u32 nWinTr = mouts[j].nWinTr;
        Tr* slots = (Tr*)slotptr[j];
        u32* idx = (u32*)idxptr[j];
        for (u32 iTr = 0; iTr < nWinTr; iTr++) {
            Tr o = slots[idx[iTr]];
            peOverlapSEtoPE(slots[idx[iTr]], o, mateStart + 2 * t, readLength, mLreads[m], Lreads[t]);
            alignScore(o, (o.roStr == 0 ? R0 : R2) + roff[t]);
            slots[idx[iTr]] = o;
            if (o.maxScore > slots[idx[0]].maxScore) {
                u32 x = idx[iTr];
                idx[iTr] = idx[0];
                idx[0] = x;
            }
        }
    }
}

// chimericDetectionPEmerged (chimericDetectionOld): the chimeric parts of the merged mates converted back to the pair,
// and the shortest segment of a mate removed. recs: ChimRec of the merged reads (read: the merged index), rewritten
// for the pair (read: the pair's index)
extern "C" __global__ void chim_pe_convert(int n, ChimRec* recs, const u32* pair, const u32* mateStart,
                                           const u32* mLreads, const u32* Lreads, const u32* rlen0,
                                           const u32* rlen1) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    ChimRec& c = recs[k];
    u32 m = c.read;
    u32 t = pair[m];
    u64 readLength[2] = {rlen0[t], rlen1[t]};
    Tr tr[2];
    for (int ii = 0; ii < 2; ii++) {
        tr[ii] = c.tr[ii];
        peOverlapSEtoPE(c.tr[ii], tr[ii], mateStart + 2 * t, readLength, mLreads[m], Lreads[t]);
    }
    u64 segLen[2][2];
    u32 segEx[2] = {0, 0};
    u64 segLmin = (u64)-1;
    u32 i1 = 0, i2 = 0;
    for (u32 ii = 0; ii < 2; ii++) {
        segLen[ii][0] = 0;
        segLen[ii][1] = 0;
        for (u32 iex = 0; iex < tr[ii].nExons; iex++) {
            if (tr[ii].exFrag[iex] == tr[ii].exFrag[0]) {
                segLen[ii][0] += tr[ii].exL[iex];
                segEx[ii] = iex;
            } else {
                segLen[ii][1] += tr[ii].exL[iex];
            }
        }
        for (u32 jj = 0; jj < 2; jj++) {
            // on a tie with ii == 0, STAR reads trChim[-1].exons[0][EX_G], inside ReadAlign::trA1 (used by the long-read
            // build only, so never written): 0
            u64 prevG = ii > 0 ? tr[ii - 1].exG[0] : 0;
            if (segLen[ii][jj] < segLmin || (segLen[ii][jj] == segLmin && tr[ii].exG[0] > prevG)) {
                segLmin = segLen[ii][jj];
                i1 = ii;
                i2 = jj;
            }
        }
    }
    Tr& a = tr[i1];
    if (i2 == 1) {
        a.nExons = segEx[i1] + 1;
    } else {
        u32 sh = segEx[i1] + 1;
        for (u32 iex = 0; iex + sh < a.nExons; iex++) {
            a.exG[iex] = a.exG[iex + sh];
            a.exR[iex] = a.exR[iex + sh];
            a.exL[iex] = a.exL[iex + sh];
            a.exSjA[iex] = a.exSjA[iex + sh];
            a.exFrag[iex] = a.exFrag[iex + sh];
            a.canonSJ[iex] = a.canonSJ[iex + sh];
            a.sjAnnot[iex] = a.sjAnnot[iex + sh];
            a.sjStr[iex] = a.sjStr[iex + sh];
            a.shiftSJ[iex][0] = a.shiftSJ[iex + sh][0];
            a.shiftSJ[iex][1] = a.shiftSJ[iex + sh][1];
        }
        a.nExons = a.nExons - sh;
    }
    c.tr[0] = tr[0];
    c.tr[1] = tr[1];
    c.orig[0] = tr[0];  // (converted: no variants)
    c.orig[1] = tr[1];
    c.read = t;
}
