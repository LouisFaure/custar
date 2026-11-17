// The read arrays of ReadAlign::oneRead: Read1[0] (mate 1, MARK_FRAG_SPACER_BASE, reverse complement of mate 2),
// Read1[1] (its complement) and Read1[2] (its reverse complement), one thread per read (pair).

__device__ __forceinline__ u8 compl_base(u8 c) { return c < 4 ? (u8)(3 - c) : c; }

// localSearch (SequenceFuns): the start in x of the best match of y (Ns of x skipped), nx when none
__device__ u64 localSearch(const u8* x, u64 nx, const u8* y, u64 ny, double pMM) {
    u64 nMatchBest = 0, nMMbest = 0, ixBest = nx;
    for (u64 ix = 0; ix < nx; ix++) {
        u64 nMatch = 0, nMM = 0;
        u64 m = ny < nx - ix ? ny : nx - ix;
        for (u64 iy = 0; iy < m; iy++) {
            if (x[ix + iy] > 3) continue;
            if (x[ix + iy] == y[iy]) nMatch++;
            else nMM++;
        }
        if ((nMatch > nMatchBest || (nMatch == nMatchBest && nMM < nMMbest)) &&
            double(nMM) / double(nMatch) <= pMM) {
            ixBest = ix;
            nMatchBest = nMatch;
            nMMbest = nMM;
        }
    }
    return ixBest;
}

// readLoad's clipping of a mate: its bases start at clip5p, and the read length after clip3p, the adapter and
// clip3pAfterAdapter
__device__ u32 clip_mate(const u8* m, u32 lo, int mate, u32& c5, bool noclip) {
    if (noclip) {
        c5 = 0;
        return lo;
    }
    c5 = (u32)par.clip5pNbases[mate];
    u64 c = par.clip5pNbases[mate] + par.clip3pNbases[mate];
    u64 L = lo > c ? lo - c : 0;
    u64 na = par.clip3pAdapterLen[mate];
    if (na > 0) {
        const u8* ad = (const u8*)par.clip3pAdapter + 256 * mate;
        u64 aN = L - localSearch(m + c5, L, ad, na, mate == 0 ? par.clip3pAdapterMMp0 : par.clip3pAdapterMMp1);
        L = L > aN ? L - aN : 0;
    }
    u64 after = par.clip3pAfterAdapterNbases[mate];
    L = L > after ? L - after : 0;
    return (u32)L;
}

// codes/offsets/lengths: the bases of the batch (mates alternate when paired); roff: start of each read in R0..R2
extern "C" __global__ void build_reads(const u8* codes, const long long* offsets, const int* lengths, int paired,
                                       int n, const u64* roff, u8* R0, u8* R1, u8* R2, u32* Lread, u32* rlen0,
                                       u32* rlen1, u32* mmlen, int noclip) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    u8* r0 = R0 + roff[t];
    u8* r1 = R1 + roff[t];
    u8* r2 = R2 + roff[t];
    u32 l0, l1 = 0, L;
    if (paired) {
        u32 c50, c51;
        l0 = clip_mate(codes + offsets[2 * t], (u32)lengths[2 * t], 0, c50, noclip);
        l1 = clip_mate(codes + offsets[2 * t + 1], (u32)lengths[2 * t + 1], 1, c51, noclip);
        const u8* m1 = codes + offsets[2 * t] + c50;
        const u8* m2 = codes + offsets[2 * t + 1] + c51;
        L = l0 + l1 + 1;
        for (u32 i = 0; i < l0; i++) r0[i] = m1[i];
        r0[l0] = MARK_FRAG_SPACER_BASE;
        for (u32 i = 0; i < l1; i++) r0[l0 + 1 + i] = compl_base(m2[l1 - 1 - i]);
    } else {
        u32 c50;
        l0 = clip_mate(codes + offsets[t], (u32)lengths[t], 0, c50, noclip);
        const u8* m1 = codes + offsets[t] + c50;
        L = l0;
        for (u32 i = 0; i < l0; i++) r0[i] = m1[i];
    }
    for (u32 i = 0; i < L; i++) r1[i] = compl_base(r0[i]);
    for (u32 i = 0; i < L; i++) r2[L - 1 - i] = r1[i];
    // padding after the read, as STAR's buffers hold zeros there
    for (u32 i = L; i < L + 8; i++) {
        r0[i] = 0;
        r1[i] = 0;
        r2[i] = 0;
    }
    Lread[t] = L;
    rlen0[t] = l0;
    rlen1[t] = l1;
    mmlen[t] = l0 + l1;
}

// localSearchNisMM: as localSearch, the Ns of x or y counted as mismatches
__device__ u64 localSearchNisMM(const u8* x, u64 nx, const u8* y, u64 ny, double pMM) {
    u64 nMatchBest = 0, nMMbest = 0, ixBest = nx;
    for (u64 ix = 0; ix < nx; ix++) {
        u64 nMatch = 0, nMM = 0;
        u64 m = ny < nx - ix ? ny : nx - ix;
        for (u64 iy = 0; iy < m; iy++) {
            if (x[ix + iy] == y[iy] && y[iy] < 4) nMatch++;
            else nMM++;
        }
        if ((nMatch > nMatchBest || (nMatch == nMatchBest && nMM < nMMbest)) &&
            double(nMM) / double(nMatch) <= pMM) {
            ixBest = ix;
            nMatchBest = nMatch;
            nMMbest = nMM;
        }
    }
    return ixBest;
}

// ReadAlign::peMergeMates (--peOverlapNbasesMin): the overlap of the two mates (Read1[0] of the pair: mate 1, the
// spacer, mate 2 reverse complemented), and the merged read. Size pass (out null): nOv, mateStart and the merged
// length; then the merged bases at out + out_off[t]
extern "C" __global__ void pe_merge(int n, const u8* R0, const u64* roff, const u32* rlen0, const u32* rlen1,
                                    u32* nOv, u32* mateStart, u32* mlen, u8* m1first, u8* out,
                                    const u64* out_off) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const u8* r = R0 + roff[t];
    u64 l0 = rlen0[t], l1 = rlen1[t];
    if (!out) {
        u64 s1 = localSearchNisMM(r, l0, r + l0 + 1, l1, par.peOverlapMMp);
        u64 s0 = localSearchNisMM(r + l0 + 1, l1, r, l0, par.peOverlapMMp);
        u64 o1 = l1 < l0 - s1 ? l1 : l0 - s1;
        u64 o0 = l0 < l1 - s0 ? l0 : l1 - s0;
        u64 nv = o0 > o1 ? o0 : o1;
        if (nv < par.peOverlapNbasesMin) nv = 0;
        nOv[t] = (u32)nv;
        m1first[t] = o1 >= o0 ? 1 : 0;
        if (o1 >= o0) {
            mateStart[2 * t] = 0;
            mateStart[2 * t + 1] = (u32)s1;
        } else {
            mateStart[2 * t] = (u32)s0;
            mateStart[2 * t + 1] = 0;
        }
        mlen[t] = nv ? (u32)(l0 + l1 - nv) : 0;
        return;
    }
    u64 nv = nOv[t];
    if (!nv) return;
    u8* o = out + out_off[t];
    if (m1first[t]) {  // o1 >= o0: mate 1, then the end of mate 2
        for (u64 i = 0; i < l0; i++) o[i] = r[i];
        for (u64 i = 0; i + nv < l1; i++) o[l0 + i] = r[l0 + 1 + nv + i];
    } else {  // mate 2, then the end of mate 1
        for (u64 i = 0; i < l1; i++) o[i] = r[l0 + 1 + i];
        for (u64 i = 0; i + nv < l0; i++) o[l1 + i] = r[nv + i];
    }
}

