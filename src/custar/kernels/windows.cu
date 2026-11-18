// Windows: the first part of ReadAlign::stitchPieces (createExtendWindowsWithAlign, the flanks, sjAlignSplit,
// assignAlignToWindow), one thread per read. Ported from STAR 2.7.2a: ReadAlign_stitchPieces.cpp,
// ReadAlign_createExtendWindowsWithAlign.cpp, ReadAlign_assignAlignToWindow.cpp, sjAlignSplit.cpp.
//
// STAR marks the bins of each window in winBin, an array over the genome per read. A window always owns the bins
// gStart..gEnd and nothing else (merging relabels the bins of the merged window, and windows on one strand and
// chromosome stay winAnchorDistNbins apart, more than two flanks), so here a bin is looked up in the window list.

#define NO_WIN 0xFFFFFFFFu

struct WinC {
    u64 gStart, gEnd;  // bins; a dead window has gStart 1, gEnd 0
    u32 Chr, Str;
};

struct WinA {  // one row of WA
    u64 gStart;
    u32 rStart, Length, Nrep, sjA;  // sjA: (u32)-1 when the align is not on a junction of the database
    u8 Anchor, iFrag, pad0, pad1;
    u32 pad2;
};

struct WinState {  // per window: nWA, WALrec, WlastAnchor
    u32 nWA, WALrec;
    int WlastAnchor;
    u32 pad;
};

// the window owning bin b on strand s, or NO_WIN
__device__ __forceinline__ u32 win_at(const WinC* WC, u32 nW, u32 s, u64 b) {
    for (u32 i = 0; i < nW; i++)
        if (WC[i].Str == s && WC[i].gStart <= b && b <= WC[i].gEnd) return i;
    return NO_WIN;
}

__device__ __forceinline__ u64 chrBinOf(u64 bin) { return gen.chrBin[bin >> gen.winBinChrNbits]; }

// createExtendWindowsWithAlign; returns 1 for EXIT_createExtendWindowsWithAlign_TOO_MANY_WINDOWS
__device__ int createExtendWindowsWithAlign(WinC* WC, u32& nW, u32 cap, bool& overflow, u64 a1, u32 aStr) {
    u64 aBin = (a1 >> gen.winBinNbits);
    u64 iBinLeft = aBin, iBinRight = aBin;
    if (win_at(WC, nW, aStr, aBin) != NO_WIN) return 0;
    u32 iWin = NO_WIN, iWinRight = NO_WIN;
    u64 iBin = (u64)-1;
    bool flagMergeLeft = false;
    if (aBin > 0) {
        // nearest window end on the left within winAnchorDistNbins
        u64 lo = aBin > gen.winAnchorDistNbins ? aBin - gen.winAnchorDistNbins : 0;
        u64 best = 0;
        u32 bestW = NO_WIN;
        for (u32 i = 0; i < nW; i++) {
            if (WC[i].Str != aStr || WC[i].gStart > WC[i].gEnd) continue;
            u64 e = WC[i].gEnd;
            if (e < aBin && e >= lo && (bestW == NO_WIN || e > best)) {
                best = e;
                bestW = i;
            }
        }
        if (bestW != NO_WIN) {
            iBin = best;
            flagMergeLeft = chrBinOf(iBin) == chrBinOf(aBin);
        }
        if (flagMergeLeft) {
            iWin = bestW;
            iBinLeft = WC[iWin].gStart;
            WC[iWin].gEnd = aBin;  // marks iBin+1..aBin
        }
    }
    bool flagMergeRight = false;
    if (aBin + 1 < gen.winBinN) {
        u64 hi = min_(aBin + gen.winAnchorDistNbins + 1, gen.winBinN);  // exclusive
        u64 best = 0;
        u32 bestW = NO_WIN;
        for (u32 i = 0; i < nW; i++) {
            if (WC[i].Str != aStr || WC[i].gStart > WC[i].gEnd || i == iWin) continue;
            u64 s = WC[i].gStart;
            if (s > aBin && s < hi && (bestW == NO_WIN || s < best)) {
                best = s;
                bestW = i;
            }
        }
        if (bestW != NO_WIN) {
            iBin = best;
            flagMergeRight = chrBinOf(iBin) == chrBinOf(aBin);
        }
        if (flagMergeRight) {
            iBin = WC[bestW].gEnd;
            iBinRight = iBin;
            iWinRight = bestW;
            if (!flagMergeLeft) iWin = bestW;
        }
    }
    if (!flagMergeLeft && !flagMergeRight) {
        if (nW >= cap) {
            overflow = true;  // custar: room for more windows in the next pass
            return 1;
        }
        iWin = nW;
        WC[iWin].Chr = (u32)chrBinOf(aBin);
        WC[iWin].Str = aStr;
        WC[iWin].gEnd = WC[iWin].gStart = aBin;
        ++nW;
        if (nW >= par.alignWindowsPerReadNmax) {
            // STAR: nW=alignWindowsPerReadNmax-1, the bin keeps the id of the dropped window (not supported)
            overflow = true;
            nW = 0xFFFFFFFFu;
            return 1;
        }
    } else {
        WC[iWin].gStart = iBinLeft;
        WC[iWin].gEnd = iBinRight;
        if (flagMergeLeft && flagMergeRight) {
            WC[iWinRight].gStart = 1;
            WC[iWinRight].gEnd = 0;
        }
    }
    return 0;
}

// createExtendWindowsWithAlign by a warp: the three scans of the window list (the window of the bin, the nearest
// window end on the left, the nearest window start on the right) shared by its lanes, the first window in the list
// winning ties as in the loops above; every lane gets the same result, lane 0 writes WC. For the reads with
// hundreds of windows and thousands of aligns, whose thread alone held a launch for tens of ms.
#define WARP_ALL 0xffffffffu

__device__ __forceinline__ void warp_best(u64& key, u32& win, bool larger) {  // (larger or smaller key, then lower win)
    for (int o = 16; o; o >>= 1) {
        u64 k2 = __shfl_xor_sync(WARP_ALL, key, o);
        u32 w2 = __shfl_xor_sync(WARP_ALL, win, o);
        bool take = w2 != NO_WIN &&
                    (win == NO_WIN || (larger ? k2 > key : k2 < key) || (k2 == key && w2 < win));
        if (take) {
            key = k2;
            win = w2;
        }
    }
}

__device__ int createExtendWindowsWithAlignWarp(WinC* WC, u32& nW, u32 cap, bool& overflow, u64 a1, u32 aStr,
                                                u32 lane) {
    u64 aBin = (a1 >> gen.winBinNbits);
    u64 iBinLeft = aBin, iBinRight = aBin;
    u64 lo = aBin > gen.winAnchorDistNbins ? aBin - gen.winAnchorDistNbins : 0;
    u64 hi = min_(aBin + gen.winAnchorDistNbins + 1, gen.winBinN);  // exclusive
    u32 own = NO_WIN, lw = NO_WIN, rw = NO_WIN;
    u64 le = 0, rs = 0;
    for (u32 i = lane; i < nW; i += 32) {
        WinC w = WC[i];
        if (w.Str != aStr) continue;
        if (own == NO_WIN && w.gStart <= aBin && aBin <= w.gEnd) own = i;
        if (w.gStart > w.gEnd) continue;
        if (w.gEnd < aBin && w.gEnd >= lo && (lw == NO_WIN || w.gEnd > le)) {
            le = w.gEnd;
            lw = i;
        }
        if (w.gStart > aBin && w.gStart < hi && (rw == NO_WIN || w.gStart < rs)) {
            rs = w.gStart;
            rw = i;
        }
    }
    for (int o = 16; o; o >>= 1) own = min_(own, __shfl_xor_sync(WARP_ALL, own, o));
    if (own != NO_WIN) return 0;
    warp_best(le, lw, true);
    u32 iWin = NO_WIN, iWinRight = NO_WIN;
    bool flagMergeLeft = false;
    if (aBin > 0 && lw != NO_WIN) flagMergeLeft = chrBinOf(le) == chrBinOf(aBin);
    if (flagMergeLeft) {
        iWin = lw;
        iBinLeft = WC[iWin].gStart;
        __syncwarp();
        if (lane == 0) WC[iWin].gEnd = aBin;
        __syncwarp();
    }
    bool flagMergeRight = false;
    if (aBin + 1 < gen.winBinN) {
        // (the right scan skips iWin: a window ending left of aBin never starts right of it, so the scan above holds)
        warp_best(rs, rw, false);
        if (rw != NO_WIN) flagMergeRight = chrBinOf(rs) == chrBinOf(aBin);
        if (flagMergeRight) {
            iBinRight = WC[rw].gEnd;
            iWinRight = rw;
            if (!flagMergeLeft) iWin = rw;
        }
    }
    if (!flagMergeLeft && !flagMergeRight) {
        if (nW >= cap) {
            overflow = true;
            return 1;
        }
        iWin = nW;
        if (lane == 0) {
            WC[iWin].Chr = (u32)chrBinOf(aBin);
            WC[iWin].Str = aStr;
            WC[iWin].gEnd = WC[iWin].gStart = aBin;
        }
        ++nW;
        __syncwarp();
        if (nW >= par.alignWindowsPerReadNmax) {
            overflow = true;
            nW = 0xFFFFFFFFu;
            return 1;
        }
    } else {
        __syncwarp();
        if (lane == 0) {
            WC[iWin].gStart = iBinLeft;
            WC[iWin].gEnd = iBinRight;
            if (flagMergeLeft && flagMergeRight) {
                WC[iWinRight].gStart = 1;
                WC[iWinRight].gEnd = 0;
            }
        }
        __syncwarp();
    }
    return 0;
}

// sjAlignSplit
__device__ __forceinline__ bool sjAlignSplit(u64 a1, u64 aLength, u64& a1D, u64& aLengthD, u64& a1A, u64& aLengthA,
                                             u64& isj) {
    u64 sj1 = (a1 - gen.sjGstart) % gen.sjdbLength;
    if (sj1 < gen.sjdbOverhang && sj1 + aLength > gen.sjdbOverhang) {
        isj = (a1 - gen.sjGstart) / gen.sjdbLength;
        aLengthD = gen.sjdbOverhang - sj1;
        aLengthA = aLength - aLengthD;
        a1D = gen.sjDstart[isj] + sj1;
        a1A = gen.sjAstart[isj];
        return true;
    }
    return false;
}

// the strand and start of the align of piece p at SA index iSA, as stitchPieces turns them
__device__ __forceinline__ void align_at(const PieceC& p, u64 iSA, u64 Lread, u64& a1, u32& aStr, u64& aRstart) {
    a1 = SA_at(iSA);
    aStr = (u32)(a1 >> gen.GstrandBit);
    a1 &= gen.GstrandMask;
    aRstart = p.rStart;
    u64 aLength = p.Length;
    if (p.Dir == 1 && aStr == 0) {
        aStr = 1;
        aRstart = Lread - (aLength + aRstart);
    } else if (p.Dir == 0 && aStr == 1) {
        aRstart = Lread - (aLength + aRstart);
        a1 = gen.nGenome - (aLength + a1);
    } else if (p.Dir == 1 && aStr == 1) {
        aStr = 0;
        a1 = gen.nGenome - (aLength + a1);
    }
}

// Creates the windows of each read from its anchor pieces, then the flanks.
// rows: the reads to process (all when null); the windows of read t go to WCall + wcoff[t], room for
// wcoff[t+1] - wcoff[t]; overflow[t] is set when that is not enough
extern "C" __global__ void create_windows(const PieceC* PCall, const u64* pcoff, const SeedOut* seeds,
                                          const u32* Lreads, const u32* rows, int n, WinC* WCall, const u64* wcoff,
                                          u32* nWout, u32* overflow) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    u32 t = rows ? rows[k] : (u32)k;
    SeedOut so = seeds[t];
    if (so.mapMarker != 0 || so.overflow) {
        nWout[t] = 0;
        return;
    }
    u64 Lread = Lreads[t];
    const PieceC* PC = PCall + pcoff[t];
    WinC* WC = WCall + wcoff[t];
    u32 cap = (u32)(wcoff[t + 1] - wcoff[t]);
    u32 nW = 0;
    bool ovf = false;
    for (u32 iP = 0; iP < so.nP; iP++) {
        PieceC p = PC[iP];
        if (p.Nrep > par.winAnchorMultimapNmax) continue;
        for (u64 iSA = p.SAstart; iSA <= p.SAend; iSA++) {
            u64 a1, aRstart;
            u32 aStr;
            align_at(p, iSA, Lread, a1, aStr, aRstart);
            if (a1 >= gen.sjGstart) {
                u64 a1D, aLengthD, a1A, aLengthA, sj1;
                if (sjAlignSplit(a1, p.Length, a1D, aLengthD, a1A, aLengthA, sj1)) {
                    if (createExtendWindowsWithAlign(WC, nW, cap, ovf, a1D, aStr)) break;
                    if (createExtendWindowsWithAlign(WC, nW, cap, ovf, a1A, aStr)) break;
                }
            } else {
                if (createExtendWindowsWithAlign(WC, nW, cap, ovf, a1, aStr)) break;
            }
        }
        if (ovf) break;
    }
    // flanks
    for (u32 iWin = 0; iWin < nW; iWin++) {
        if (WC[iWin].gStart <= WC[iWin].gEnd) {
            u64 wb = WC[iWin].gStart;
            for (u64 ii = 0; ii < gen.winFlankNbins && wb > 0 && chrBinOf(wb - 1) == WC[iWin].Chr; ii++) wb--;
            WC[iWin].gStart = wb;
            wb = WC[iWin].gEnd;
            for (u64 ii = 0; ii < gen.winFlankNbins && wb + 1 < gen.winBinN && chrBinOf(wb + 1) == WC[iWin].Chr; ii++)
                wb++;
            WC[iWin].gEnd = wb;
        }
    }
    if (nW == 0xFFFFFFFFu) {
        overflow[t] = 2;  // alignWindowsPerReadNmax
        nW = 0;
    } else {
        overflow[t] = ovf ? 1 : 0;
    }
    nWout[t] = nW;
}

// create_windows with a warp per read (rows: the reads; their windows' room as in create_windows), for the reads
// that need more than the first pass's room: the same windows, the scans of the window list shared by the lanes
extern "C" __global__ void create_windows_warp(const PieceC* PCall, const u64* pcoff, const SeedOut* seeds,
                                               const u32* Lreads, const u32* rows, int n, WinC* WCall,
                                               const u64* wcoff, u32* nWout, u32* overflow) {
    long long k = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    u32 lane = threadIdx.x % 32;
    if (k >= n) return;  // (the whole warp)
    u32 t = rows[k];
    SeedOut so = seeds[t];
    if (so.mapMarker != 0 || so.overflow) {
        if (lane == 0) nWout[t] = 0;
        return;
    }
    u64 Lread = Lreads[t];
    const PieceC* PC = PCall + pcoff[t];
    WinC* WC = WCall + wcoff[t];
    u32 cap = (u32)(wcoff[t + 1] - wcoff[t]);
    u32 nW = 0;
    bool ovf = false;
    for (u32 iP = 0; iP < so.nP; iP++) {
        PieceC p = PC[iP];
        if (p.Nrep > par.winAnchorMultimapNmax) continue;
        for (u64 iSA = p.SAstart; iSA <= p.SAend; iSA++) {
            u64 a1, aRstart;
            u32 aStr;
            align_at(p, iSA, Lread, a1, aStr, aRstart);
            if (a1 >= gen.sjGstart) {
                u64 a1D, aLengthD, a1A, aLengthA, sj1;
                if (sjAlignSplit(a1, p.Length, a1D, aLengthD, a1A, aLengthA, sj1)) {
                    if (createExtendWindowsWithAlignWarp(WC, nW, cap, ovf, a1D, aStr, lane)) break;
                    if (createExtendWindowsWithAlignWarp(WC, nW, cap, ovf, a1A, aStr, lane)) break;
                }
            } else {
                if (createExtendWindowsWithAlignWarp(WC, nW, cap, ovf, a1, aStr, lane)) break;
            }
        }
        if (ovf) break;
    }
    // flanks (each window's own)
    u32 nf = nW == 0xFFFFFFFFu ? 0 : nW;
    for (u32 iWin = lane; iWin < nf; iWin += 32) {
        if (WC[iWin].gStart <= WC[iWin].gEnd) {
            u64 wb = WC[iWin].gStart;
            for (u64 ii = 0; ii < gen.winFlankNbins && wb > 0 && chrBinOf(wb - 1) == WC[iWin].Chr; ii++) wb--;
            WC[iWin].gStart = wb;
            wb = WC[iWin].gEnd;
            for (u64 ii = 0; ii < gen.winFlankNbins && wb + 1 < gen.winBinN && chrBinOf(wb + 1) == WC[iWin].Chr; ii++)
                wb++;
            WC[iWin].gEnd = wb;
        }
    }
    if (lane == 0) {
        if (nW == 0xFFFFFFFFu) {
            overflow[t] = 2;  // alignWindowsPerReadNmax
            nW = 0;
        } else {
            overflow[t] = ovf ? 1 : 0;
        }
        nWout[t] = nW;
    }
}

__device__ __forceinline__ void wa_set(WinA& w, u64 aRstart, u64 aLength, u64 a1, u64 aNrep, bool aAnchor, u64 aFrag,
                                       u64 sjA) {
    w.rStart = (u32)aRstart;
    w.Length = (u32)aLength;
    w.gStart = a1;
    w.Nrep = (u32)aNrep;
    w.Anchor = aAnchor ? 1 : 0;
    w.iFrag = (u8)aFrag;
    w.sjA = (u32)sjA;
    w.pad0 = w.pad1 = 0;
    w.pad2 = 0;
}

// assignAlignToWindow; returns true when the read gets MARKER_TOO_MANY_ANCHORS_PER_WINDOW
__device__ bool assignAlignToWindowW(u32 iW, WinA* WAr, u32 cap, bool& ovf, WinState* ws, u64 Lread, u64 a1,
                                     u64 aLength, u64 aNrep, u64 aFrag, u64 aRstart, bool aAnchor, u64 sjA);

__device__ bool assignAlignToWindow(const WinC* WC, u32 nW, WinA* WAr, u32 cap, bool& ovf, WinState* ws, u64 Lread,
                                    u64 a1, u64 aLength, u32 aStr, u64 aNrep, u64 aFrag, u64 aRstart, bool aAnchor,
                                    u64 sjA) {
    u32 iW = win_at(WC, nW, aStr, a1 >> gen.winBinNbits);
    if (iW == NO_WIN) return false;
    return assignAlignToWindowW(iW, WAr, cap, ovf, ws, Lread, a1, aLength, aNrep, aFrag, aRstart, aAnchor, sjA);
}

// assignAlignToWindow once the window iW of the align is known
__device__ bool assignAlignToWindowW(u32 iW, WinA* WAr, u32 cap, bool& ovf, WinState* ws, u64 Lread, u64 a1,
                                     u64 aLength, u64 aNrep, u64 aFrag, u64 aRstart, bool aAnchor, u64 sjA) {
    WinState& S = ws[iW];
    WinA* WA = WAr + (u64)iW * cap;
    if (!aAnchor && aLength < S.WALrec) return false;
    u32 iA;
    for (iA = 0; iA < S.nWA; iA++) {
        const WinA& w = WA[iA];
        if (aFrag == w.iFrag && (u64)(i64)(int)w.sjA == sjA && a1 + w.rStart == w.gStart + aRstart &&
            ((aRstart >= w.rStart && aRstart < w.rStart + w.Length) ||
             (aRstart + aLength >= w.rStart && aRstart + aLength < w.rStart + w.Length)))
            break;
    }
    if (iA < S.nWA) {
        if (aLength > WA[iA].Length) {
            u32 iA0;
            for (iA0 = 0; iA0 < S.nWA; iA0++) {
                if (iA0 != iA && aRstart < WA[iA0].rStart) break;
            }
            if (iA0 > iA) --iA0;
            if (iA0 < iA) {
                for (u32 iA1 = iA; iA1 > iA0; iA1--) WA[iA1] = WA[iA1 - 1];
            } else if (iA0 > iA) {
                for (u32 iA1 = iA; iA1 < iA0; iA1++) WA[iA1] = WA[iA1 + 1];
            }
            wa_set(WA[iA0], aRstart, aLength, a1, aNrep, aAnchor, aFrag, sjA);
        }
        return false;
    }
    bool marker = false;
    if (S.nWA >= cap && cap < par.seedPerWindowNmax) {
        if (aAnchor || aLength > S.WALrec) ovf = true;  // custar: room for seedPerWindowNmax in the next pass
        return false;
    }
    if (S.nWA == par.seedPerWindowNmax) {
        S.WALrec = (u32)(Lread + 1);
        for (u32 i = 0; i < S.nWA; i++)
            if (WA[i].Anchor != 1) S.WALrec = min_(S.WALrec, WA[i].Length);
        if (S.WALrec == Lread + 1) return true;  // mapMarker, nW=0; STAR goes on with the other aligns
        if (!aAnchor && aLength < S.WALrec) return false;
        u32 iA1 = 0;
        for (u32 i = 0; i < S.nWA; i++) {
            if (WA[i].Anchor == 1 || WA[i].Length > S.WALrec) {
                WA[iA1] = WA[i];
                iA1++;
            }
        }
        S.nWA = iA1;
    }
    if (aAnchor || aLength > S.WALrec) {
        for (iA = 0; iA < S.nWA; iA++) {
            if (aRstart < WA[iA].rStart) break;
        }
        for (u32 iA1 = S.nWA; iA1 > iA; iA1--) WA[iA1] = WA[iA1 - 1];
        wa_set(WA[iA], aRstart, aLength, a1, aNrep, aAnchor, aFrag, sjA);
        S.nWA++;
        // WlastAnchor is unsigned in STAR, from (uint)-1: this test never passes, and no anchor is marked last
        if (aAnchor && (u64)(i64)S.WlastAnchor < iA) S.WlastAnchor = (int)iA;
    }
    return marker;
}

// Assigns every align of every piece to the windows: WA, nWA, WlastAnchor. A read whose window filled with
// anchors gets nW = 0 (MARKER_TOO_MANY_ANCHORS_PER_WINDOW, later MARKER_NO_GOOD_WINDOW).
// rows: the reads to process (all when null); the aligns of the windows of read t at WAall + wapos[waoff[t]], cap[t]
// per window; overflow[t] is set when a window needs more
extern "C" __global__ void assign_aligns(const PieceC* PCall, const u64* pcoff, const SeedOut* seeds,
                                         const u32* Lreads, const u32* rows, int n, const WinC* WCall,
                                         const u64* wcoff, u32* nWio, const u64* waoff, WinA* WAall,
                                         WinState* WSall, const u64* wapos, const u32* wacap, u32* overflow) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    u32 t = rows ? rows[k] : (u32)k;
    u32 nW = nWio[t];
    if (nW == 0) return;
    u64 Lread = Lreads[t];
    SeedOut so = seeds[t];
    const PieceC* PC = PCall + pcoff[t];
    const WinC* WC = WCall + wcoff[t];
    WinA* WA = WAall + wapos[waoff[t]];
    u32 cap = wacap[t];
    bool ovf = false;
    WinState* ws = WSall + waoff[t];
    for (u32 i = 0; i < nW; i++) {
        ws[i].nWA = 0;
        ws[i].WALrec = 0;
        ws[i].WlastAnchor = -1;
        ws[i].pad = 0;
    }
    bool zero = false;
    for (u32 iP = 0; iP < so.nP; iP++) {
        PieceC p = PC[iP];
        bool aAnchor = (p.Nrep <= par.winAnchorMultimapNmax);
        for (u64 iSA = p.SAstart; iSA <= p.SAend && !ovf; iSA++) {
            u64 a1, aRstart;
            u32 aStr;
            align_at(p, iSA, Lread, a1, aStr, aRstart);
            if (a1 >= gen.sjGstart) {
                u64 a1D, aLengthD, a1A, aLengthA, isj1;
                if (sjAlignSplit(a1, p.Length, a1D, aLengthD, a1A, aLengthA, isj1)) {
                    zero |= assignAlignToWindow(WC, nW, WA, cap, ovf, ws, Lread, a1D, aLengthD, aStr, p.Nrep, p.iFrag, aRstart,
                                                aAnchor, isj1);
                    zero |= assignAlignToWindow(WC, nW, WA, cap, ovf, ws, Lread, a1A, aLengthA, aStr, p.Nrep, p.iFrag,
                                                aRstart + aLengthD, aAnchor, isj1);
                }
            } else {
                zero |= assignAlignToWindow(WC, nW, WA, cap, ovf, ws, Lread, a1, p.Length, aStr, p.Nrep, p.iFrag, aRstart,
                                            aAnchor, (u64)-1);
            }
        }
    }
    if (zero) nWio[t] = 0;
    overflow[t] = ovf ? 1 : 0;
}

// The window of bin b on strand s by binary search over the read's windows sorted by (Str, gStart), dead ones last
__device__ __forceinline__ u32 win_find(const WinC* WC, const u32* ws_sorted, u32 nW, u32 s, u64 b) {
    int lo = 0, hi = (int)nW - 1, best = -1;
    while (lo <= hi) {  // last window with (Str, gStart) <= (s, b)
        int mid = (lo + hi) >> 1;
        const WinC& w = WC[ws_sorted[mid]];
        bool le = w.Str < s || (w.Str == s && w.gStart <= b && w.gStart <= w.gEnd);
        if (w.Str == s && w.gStart > w.gEnd) le = false;  // dead: sorted last within the strand
        if (le) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    if (best < 0) return NO_WIN;
    u32 i = ws_sorted[best];
    const WinC& w = WC[i];
    return (w.Str == s && w.gStart <= b && b <= w.gEnd) ? i : NO_WIN;
}

// assign_aligns with a warp per read: the lanes find the window of 32 loci at once, lane 0 assigns the ones that
// fall in a window, in STAR's order. ws_sorted: per read (at waoff[t]), its window indices sorted by (Str, gStart).
extern "C" __global__ void assign_aligns_warp(const PieceC* PCall, const u64* pcoff, const SeedOut* seeds,
                                              const u32* Lreads, const u32* rows, int n, const WinC* WCall,
                                              const u64* wcoff, u32* nWio, const u64* waoff, WinA* WAall,
                                              WinState* WSall, const u64* wapos, const u32* wacap, u32* overflow,
                                              const u32* ws_sorted_all) {
    int k = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (k >= n) return;
    u32 t = rows ? rows[k] : (u32)k;
    u32 nW = nWio[t];
    if (nW == 0) {
        if (lane == 0) overflow[t] = 0;
        return;
    }
    u64 Lread = Lreads[t];
    SeedOut so = seeds[t];
    const PieceC* PC = PCall + pcoff[t];
    const WinC* WC = WCall + wcoff[t];
    const u32* wsrt = ws_sorted_all + waoff[t];
    WinA* WA = WAall + wapos[waoff[t]];
    u32 cap = wacap[t];
    WinState* ws = WSall + waoff[t];
    for (u32 i = lane; i < nW; i += 32) {
        ws[i].nWA = 0;
        ws[i].WALrec = 0;
        ws[i].WlastAnchor = -1;
        ws[i].pad = 0;
    }
    __syncwarp();
    bool zero = false, ovf = false;
    for (u32 iP = 0; iP < so.nP && !ovf; iP++) {
        PieceC p = PC[iP];
        bool aAnchor = (p.Nrep <= par.winAnchorMultimapNmax);
        for (u64 base = p.SAstart; base <= p.SAend && !ovf; base += 32) {
            u64 iSA = base + lane;
            bool valid = iSA <= p.SAend;
            // up to two aligns per locus (the donor and acceptor parts of a junction align)
            u64 c_a1[2], c_len[2], c_r[2], c_sj = (u64)-1;
            u32 c_w[2] = {NO_WIN, NO_WIN};
            u32 aStr = 0;
            int nc = 0;
            if (valid) {
                u64 a1, aRstart;
                align_at(p, iSA, Lread, a1, aStr, aRstart);
                if (a1 >= gen.sjGstart) {
                    u64 a1D, aLengthD, a1A, aLengthA, isj1;
                    if (sjAlignSplit(a1, p.Length, a1D, aLengthD, a1A, aLengthA, isj1)) {
                        c_a1[0] = a1D; c_len[0] = aLengthD; c_r[0] = aRstart;
                        c_a1[1] = a1A; c_len[1] = aLengthA; c_r[1] = aRstart + aLengthD;
                        c_sj = isj1;
                        nc = 2;
                    }
                } else {
                    c_a1[0] = a1; c_len[0] = p.Length; c_r[0] = aRstart;
                    nc = 1;
                }
                for (int c = 0; c < nc; c++) c_w[c] = win_find(WC, wsrt, nW, aStr, c_a1[c] >> gen.winBinNbits);
            }
            unsigned mask = __ballot_sync(0xffffffffu, c_w[0] != NO_WIN || c_w[1] != NO_WIN);
            while (mask) {
                int l = __ffs(mask) - 1;
                mask &= mask - 1;
                int ncl = __shfl_sync(0xffffffffu, nc, l);
                u64 sjl = __shfl_sync(0xffffffffu, c_sj, l);
                for (int c = 0; c < ncl; c++) {
                    u32 wl = __shfl_sync(0xffffffffu, c_w[c], l);
                    u64 a1l = __shfl_sync(0xffffffffu, c_a1[c], l);
                    u64 lenl = __shfl_sync(0xffffffffu, c_len[c], l);
                    u64 rl = __shfl_sync(0xffffffffu, c_r[c], l);
                    if (lane == 0 && wl != NO_WIN && !ovf)
                        zero |= assignAlignToWindowW(wl, WA, cap, ovf, ws, Lread, a1l, lenl, p.Nrep, p.iFrag, rl,
                                                     aAnchor, sjl);
                }
                ovf = __shfl_sync(0xffffffffu, ovf, 0);
                if (ovf) break;
            }
            ovf = __shfl_sync(0xffffffffu, ovf, 0);
        }
    }
    if (lane == 0) {
        if (zero) nWio[t] = 0;
        overflow[t] = ovf ? 1 : 0;
    }
}
