// --varVCFfile and --waspOutputMode SAMtag: the SNPs a transcript covers (Transcript::variationAdjust, which only
// records them in STAR 2.7.2a) and the WASP test of ReadAlign::waspMap. Ported from STAR 2.7.2a.

// binarySearch1b: the first element >= x (X distinct), -1 when x > X[N-1]
__device__ int binarySearch1b(u64 x, const u64* X, int N) {
    if (x > X[N - 1]) return -1;
    if (x <= X[0]) return 0;
    int i1 = 0, i2 = N - 1;
    while (i2 > i1 + 1) {
        int i3 = (i1 + i2) / 2;
        if (X[i3] >= x) i2 = i3;
        else i1 = i3;
    }
    return i2;
}

// The variants of transcript a (R: Read1[0] or Read1[2] of its read, by roStr): their count; with out, per variant:
// mode 1 the allele (varAllele: 1, 2, 3 for neither, 4 for N), mode 2 the coordinate on the chromosome
// (varGenCoord), mode 3 the read coordinate (varReadCoord), mode 4 the SNP index (varInd), into out[i] (u32)
__device__ u32 tr_vars(const Tr& a, const u8* R, u32* out, int mode, u32 cap) {
    if (gen.snpN == 0 || a.pad0) return 0;
    int N = (int)gen.snpN;
    u32 c = 0;
    for (u32 ie = 0; ie < a.nExons; ie++) {
        int isnp = binarySearch1b(a.exG[ie], gen.snpLoci, N);
        if (isnp < 0) continue;
        while (isnp < N && a.exG[ie] + a.exL[ie] > gen.snpLoci[isnp]) {
            if (out && c < cap) {
                u64 rc = (u64)a.exR[ie] + gen.snpLoci[isnp] - a.exG[ie];
                if (mode == 1) {
                    u8 ntR = R[rc];
                    u32 igt;
                    if (ntR > 3) {
                        igt = 4;
                    } else {
                        for (igt = 1; igt < 3; igt++)
                            if (gen.snpNt[3 * isnp + igt] == ntR) break;
                    }
                    out[c] = igt;
                } else if (mode == 2) {
                    out[c] = (u32)(gen.snpLoci[isnp] - gen.chrStart[a.Chr]);
                } else if (mode == 3) {
                    out[c] = (u32)rc;
                } else {
                    out[c] = (u32)isnp;
                }
            }
            c++;
            isnp++;
        }
    }
    return c;
}

#define WASP_MAXV 10

// waspMap, first part: per read, waspType when it is known without remapping (-1 no variant, 2 multimapper, 7 more
// than 10 variants, 3 an N at a variant), or 0 when the allele combinations must be mapped; then nv, the alleles,
// read coordinates and SNP indices of trBest's variants
extern "C" __global__ void wasp_prep(int n, const ReadRes* res, const u64* slotptr, const u8* R0, const u8* R2,
                                     const u64* roff, int* wtype, u32* nv, u32* va, u32* vr, u32* vi) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const ReadRes& r = res[t];
    nv[t] = 0;
    if (r.best.job == 0xFFFFFFFFu) {  // trInit: no variants
        wtype[t] = -1;
        return;
    }
    const Tr& b = ((const Tr*)slotptr[r.best.job])[r.best.slot];
    const u8* R = (b.roStr == 0 ? R0 : R2) + roff[t];
    u32 k = tr_vars(b, R, 0, 0, 0);
    if (k == 0) {
        wtype[t] = -1;
    } else if (r.nTr > 1) {
        wtype[t] = 2;
    } else if (k > WASP_MAXV) {
        wtype[t] = 7;
    } else {
        u32* a = va + WASP_MAXV * (u64)t;
        tr_vars(b, R, a, 1, WASP_MAXV);
        tr_vars(b, R, vr + WASP_MAXV * (u64)t, 3, WASP_MAXV);
        tr_vars(b, R, vi + WASP_MAXV * (u64)t, 4, WASP_MAXV);
        bool hasN = false;
        for (u32 i = 0; i < k; i++)
            if (a[i] > 3) hasN = true;
        wtype[t] = hasN ? 3 : 0;
        nv[t] = k;
    }
}

// The reads of the allele combinations: combination j of read src[j] has the bits combo[j] (bit i: allele 2 for
// variant i), its Read1 arrays at roff_dst[j]
extern "C" __global__ void wasp_reads(int n, const u32* src, const u32* combo, const ReadRes* res, const u64* slotptr,
                                      const u8* R0s, const u64* roff_src, const u32* Lreads, const u32* nv,
                                      const u32* vr, const u32* vi, const u64* roff_dst, u8* R0, u8* R1, u8* R2) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    u32 t = src[j];
    u64 L = Lreads[t];
    const u8* s = R0s + roff_src[t];
    u8* r0 = R0 + roff_dst[j];
    u8* r1 = R1 + roff_dst[j];
    u8* r2 = R2 + roff_dst[j];
    for (u64 i = 0; i < L; i++) r0[i] = s[i];
    const ReadRes& r = res[t];
    const Tr& b = ((const Tr*)slotptr[r.best.job])[r.best.slot];
    for (u32 iv = 0; iv < nv[t]; iv++) {
        u32 allele = ((combo[j] >> iv) & 1) ? 2 : 1;
        u8 nt2 = gen.snpNt[3 * vi[WASP_MAXV * (u64)t + iv] + allele];
        u64 p = vr[WASP_MAXV * (u64)t + iv];
        if (b.Str == 1) {
            nt2 = 3 - nt2;
            p = L - 1 - p;
        }
        r0[p] = nt2;
    }
    for (u64 i = 0; i < L; i++) r1[i] = r0[i] < 4 ? (u8)(3 - r0[i]) : r0[i];
    for (u64 i = 0; i < L; i++) r2[L - 1 - i] = r1[i];
    for (u64 i = L; i < L + 8; i++) {
        r0[i] = 0;
        r1[i] = 0;
        r2[i] = 0;
    }
}

// The remapped combination against the read's alignment: 0 the same, 4 unmapped, 5 multimapper, 6 elsewhere
extern "C" __global__ void wasp_compare(int n, const u32* src, const ReadRes* mres, const u64* mslotptr,
                                        const ReadRes* res, const u64* slotptr, int* code) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const ReadRes& m = mres[j];
    const ReadRes& r = res[src[j]];
    const Tr& b = ((const Tr*)slotptr[r.best.job])[r.best.slot];
    int c = 0;
    if (m.unmapType != -1) {
        c = 4;
    } else if (m.nTr > 1) {
        c = 5;
    } else {
        const Tr& w = ((const Tr*)mslotptr[m.best.job])[m.best.slot];
        if (w.nExons != b.nExons) {
            c = 6;
        } else {
            for (u32 i = 0; i < b.nExons; i++)
                if (w.exR[i] != b.exR[i] || w.exG[i] != b.exG[i] || w.exL[i] != b.exL[i]) c = 6;
        }
    }
    code[j] = c;
}
