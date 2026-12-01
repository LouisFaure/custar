// STARsolo (--soloType Droplet), per read: the cell barcode and UMI (SoloReadBarcode::getCBandUMI) and the genes of
// the read (quantAlign's readTrGenes). Ported from STAR 2.7.2a.

__device__ __forceinline__ int nt01234(u8 c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default: return 4;
    }
}

__device__ __forceinline__ i64 binarySearchExact(u64 x, const u64* X, u64 N) {
    if (N == 0 || x > X[N - 1] || x < X[0]) return -1;
    u64 i1 = 0, i2 = N - 1, i3;
    while (i2 > i1 + 1) {
        i3 = (i1 + i2) / 2;
        if (X[i3] >= x) i2 = i3;
        else i1 = i3;
    }
    if (x == X[i2]) return (i64)i2;
    if (x == X[i1]) return (i64)i1;
    return -1;
}

// out per read: match (-1 none, 0 exact, 1 one match, >1 several with 1MM), cb (the whitelist index for 0 and 1),
// umi; the 1MM candidates in mcb / mq (up to 3 * cbL). stats: nNinBarcode, nUMIhomopolymer, nTooMany, nNoMatch;
// exact: per whitelist index, the reads with an exact match.
extern "C" __global__ void solo_barcodes(int n, const u8* seqs, const long long* offsets, const int* lengths,
                                         const u8* quals, const u64* wl, u64 nwl, int cbS, int cbL, int umiS,
                                         int umiL, int* match, long long* cb, u32* umi, long long* mcb, u8* mq,
                                         unsigned long long* stats, unsigned int* exact) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const u8* s = seqs + offsets[t];
    const u8* q = quals + offsets[t];
    match[t] = -1;
    cb[t] = -999;
    // the UMI: no N, not a homopolymer
    u32 umiB = 0;
    bool umiN = false;
    for (int i = 0; i < umiL; i++) {
        int nt = nt01234(s[umiS - 1 + i]);
        if (nt > 3) {
            umiN = true;
            nt = 0;
        }
        umiB = (umiB << 2) + (u32)nt;
    }
    umi[t] = umiB;
    if (umiN) {
        atomicAdd(&stats[0], 1ULL);
        return;
    }
    for (u32 jj = 0; jj < 4; jj++) {
        u32 h = 0;
        for (int i = 0; i < umiL; i++) h = (h << 2) + jj;
        if (umiB == h) {
            atomicAdd(&stats[1], 1ULL);
            return;
        }
    }
    u64 cbB = 0;
    i64 posN = -1;
    for (int i = 0; i < cbL; i++) {
        int nt = nt01234(s[cbS - 1 + i]);
        if (nt > 3) {
            if (posN >= 0) posN = -2;
            else if (posN == -1) posN = i;
            nt = 0;
        }
        cbB = (cbB << 2) + (u64)nt;
    }
    if (nwl == 0) {  // no whitelist: the barcode itself (no N)
        if (posN != -1) {
            atomicAdd(&stats[0], 1ULL);
        } else {
            cb[t] = (long long)cbB;
            match[t] = 0;
        }
        return;
    }
    if (posN == -2) {
        atomicAdd(&stats[0], 1ULL);
        return;
    }
    if (posN == -1) {
        i64 i = binarySearchExact(cbB, wl, nwl);
        if (i >= 0) {
            atomicAdd(&exact[i], 1u);
            cb[t] = i;
            match[t] = 0;
            return;
        }
    }
    if (posN >= 0) {  // one N: the 4 bases there
        u32 sh = 2 * (cbL - 1 - (u32)posN);
        i64 cbI = -999;
        for (u64 jj = 0; jj < 4; jj++) {
            i64 i1 = binarySearchExact(cbB ^ (jj << sh), wl, nwl);
            if (i1 >= 0) {
                if (cbI >= 0) {
                    atomicAdd(&stats[2], 1ULL);
                    return;
                }
                cbI = i1;
            }
        }
        if (cbI >= 0) {
            cb[t] = cbI;
            match[t] = 1;
        } else {
            atomicAdd(&stats[3], 1ULL);
        }
        return;
    }
    // one mismatch anywhere
    int nm = 0;
    long long* mc = mcb + (u64)t * 3 * cbL;
    u8* mqq = mq + (u64)t * 3 * cbL;
    i64 cbI = -999;
    for (int ii = 0; ii < cbL; ii++) {
        for (u64 jj = 1; jj < 4; jj++) {
            i64 i1 = binarySearchExact(cbB ^ (jj << (ii * 2)), wl, nwl);
            if (i1 >= 0) {
                cbI = i1;
                mc[nm] = i1;
                mqq[nm] = q[cbS - 1 + cbL - 1 - ii];
                nm++;
            }
        }
    }
    if (nm == 0) {
        atomicAdd(&stats[3], 1ULL);
        return;
    }
    cb[t] = cbI;
    match[t] = nm;
}

// The genes of each mapped read (quantAlign's readTrGenes, strand: -1 any, 0 forward, 1 reverse), as
// quantTranscriptome finds them: ngene 0, 1 (gene) or 2 (more than one). allLoci: every alignment, not the first
// --outSAMmultNmax (with allow 3: the genes of STAR >= 2.7.3a's classifyAlign, for the UB tag)
extern "C" __global__ void solo_genes(int n, const ReadRes* res, const u64* slotptr, const u8* R0, const u8* R2,
                                      const u64* roff, const u32* Lreads, const u32* rlen0, const u32* rlen1,
                                      const u64* trS, const u64* trE, const u64* trEmax, const u32* trExI,
                                      const u16* trExN, const u8* trStr, const u32* exSE, const u32* exLenCum,
                                      const u32* trGene, u32 nTr, int allow, int allLoci, int strand, int* ngene,
                                      u32* gene) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const ReadRes& r = res[t];
    int ng = 0;
    u32 g0 = 0;
    if (r.unmapType == -1) {
        u64 Lread = Lreads[t];
        u64 readLength[2] = {rlen0[t], rlen1[t]};
        u64 outFilterMismatchNmaxTotal =
            min_(par.outFilterMismatchNmax, (u64)(par.outFilterMismatchNoverReadLmax * (double)(readLength[0] + readLength[1])));
        Tr aG;
        u32 nTrOut = allLoci || (u64)r.nTr < par.outSAMmultNmax ? r.nTr : (u32)par.outSAMmultNmax;
        for (u32 iag = 0; iag < nTrOut && ng < 2; iag++) {
            aG = ((const Tr*)slotptr[r.mult[iag].job])[r.mult[iag].slot];
            if (!(allow & 1) && (aG.nDel > 0 || aG.nIns > 0)) continue;
            if (!(allow & 2)) {
                const u8* R = (aG.roStr == 0 ? R0 : R2) + roff[t];
                u64 nMM1 = 0;
                for (u32 iab = 0; iab < aG.nExons; iab++) {
                    u64 left1 = 0, right1 = 0;
                    if (iab == 0) left1 = aG.exR[iab];
                    else if (aG.canonSJ[iab - 1] == -3) left1 = aG.exR[iab] - readLength[aG.exFrag[iab - 1]] - 1;
                    if (iab == aG.nExons - 1) right1 = Lread - aG.exR[iab] - aG.exL[iab];
                    else if (aG.canonSJ[iab] == -3) right1 = readLength[aG.exFrag[iab]] - aG.exR[iab] - aG.exL[iab];
                    for (u64 b = 1; b <= left1; b++) {
                        u8 r1 = R[aG.exR[iab] - b];
                        u8 g1 = genome()[aG.exG[iab] - b];
                        if (r1 != g1 && r1 < 4 && g1 < 4) ++nMM1;
                    }
                    for (u64 b = 0; b < right1; b++) {
                        u8 r1 = R[aG.exR[iab] + aG.exL[iab] + b];
                        u8 g1 = genome()[aG.exG[iab] + aG.exL[iab] + b];
                        if (r1 != g1 && r1 < 4 && g1 < 4) ++nMM1;
                    }
                    aG.exR[iab] -= (u32)left1;
                    aG.exG[iab] -= left1;
                    aG.exL[iab] += (u32)(left1 + right1);
                }
                if ((aG.nMM + nMM1) > min_(outFilterMismatchNmaxTotal, (u64)(par.outFilterMismatchNoverLmax * (double)(Lread - 1))))
                    continue;
            }
            if (nTr == 0 || aG.exG[0] < trS[0]) continue;
            u32 tr1;
            {
                u64 x = aG.exG[0];
                if (x > trS[nTr - 1]) {
                    tr1 = nTr - 1;
                } else {
                    u32 i1 = 0, i2 = nTr - 1, i3;
                    while (i2 > i1 + 1) {
                        i3 = (i1 + i2) / 2;
                        if (trS[i3] > x) i2 = i3;
                        else i1 = i3;
                    }
                    while (i1 < nTr - 1 && x == trS[i1 + 1]) ++i1;
                    tr1 = i1;
                }
            }
            u64 aGend = aG.exG[aG.nExons - 1];
            ++tr1;
            do {
                --tr1;
                if (aGend <= trE[tr1]) {
                    AlnT aT;
                    if (alignToTranscript(aG, Lread, trS[tr1], trStr[tr1], exSE + 2 * trExI[tr1], exLenCum + trExI[tr1],
                                          trExN[tr1], aT)) {
                        u32 Str = trStr[tr1] == 1 ? aG.Str : 1 - aG.Str;
                        if (strand == -1 || (int)Str == strand) {
                            u32 gg = trGene[tr1];
                            if (ng == 0) {
                                ng = 1;
                                g0 = gg;
                            } else if (gg != g0) {
                                ng = 2;
                            }
                        }
                    }
                }
            } while (trEmax[tr1] >= aGend && tr1 > 0 && ng < 2);
        }
    }
    ngene[t] = ng;
    gene[t] = g0;
}

// SoloFeature::collapseUMI for one (cell, gene) group per thread. arr: the group's distinct UMIs, sorted, as
// (umi, reads, color) triples (STAR's umiArray); uf: room for a union-find over the colors (STAR counts the connected
// components of the color graph). out: n1 (1MM_All) and n2 (1MM_Directional); n0 is the number of UMIs.
__device__ void collapse_low_half(u32* a, u32 n0, u32 maskLow, u32& nU1, u32& nU2, u32& nC, u32* uf) {
    const u32 bitTop = 1u << 31;
    const u32 bitTopMask = ~bitTop;
    for (u32 iu = 0; iu < 3 * n0; iu += 3) {
        for (u32 iuu = iu + 3; iuu < 3 * n0; iuu += 3) {
            u32 x = a[iu] ^ a[iuu];
            if (x > maskLow) break;
            if (x >> ((__ffs(x) - 1) / 2) * 2 > 3) continue;
            if (a[iu + 2] == 0xFFFFFFFFu && a[iuu + 2] == 0xFFFFFFFFu) {
                a[iu + 2] = nC;
                a[iuu + 2] = nC;
                uf[nC] = nC;
                ++nC;
                nU1 -= 2;
            } else if (a[iu + 2] == 0xFFFFFFFFu) {
                a[iu + 2] = a[iuu + 2];
                --nU1;
            } else if (a[iuu + 2] == 0xFFFFFFFFu) {
                a[iuu + 2] = a[iu + 2];
                --nU1;
            } else if (a[iuu + 2] != a[iu + 2]) {  // a color connection
                u32 r1 = a[iu + 2], r2 = a[iuu + 2];
                while (uf[r1] != r1) r1 = uf[r1] = uf[uf[r1]];
                while (uf[r2] != r2) r2 = uf[r2] = uf[uf[r2]];
                if (r1 != r2) uf[r1] = r2;
            }
            if ((a[iuu + 1] & bitTop) == 0 && (a[iu + 1] & bitTopMask) > (2 * (a[iuu + 1] & bitTopMask) - 1)) {
                a[iuu + 1] |= bitTop;
                --nU2;
            } else if ((a[iu + 1] & bitTop) == 0 && (a[iuu + 1] & bitTopMask) > (2 * (a[iu + 1] & bitTopMask) - 1)) {
                a[iu + 1] |= bitTop;
                --nU2;
            }
        }
    }
}

__device__ void sift(u32* a, u64 i, u64 n) {  // heapsort of (key, x, y) triples by key
    while (true) {
        u64 l = 2 * i + 1, m = i;
        if (l < n && a[3 * l] > a[3 * m]) m = l;
        if (l + 1 < n && a[3 * (l + 1)] > a[3 * m]) m = l + 1;
        if (m == i) return;
        for (int k = 0; k < 3; k++) {
            u32 t = a[3 * i + k];
            a[3 * i + k] = a[3 * m + k];
            a[3 * m + k] = t;
        }
        i = m;
    }
}

// With corrU (STAR >= 2.7.3a's umiArrayCorrect_Graph, for the UB tag): per distinct UMI of the group, the UMI
// (corrU) and the UMI of its connected component with the most reads (corrC; ties: the first in the order of the
// halves-swapped UMIs), itself when it has no 1MM neighbour; bestC / bestU are scratch, one slot per UMI.
extern "C" __global__ void solo_collapse(u64 ngroups, const u64* gstart, const u32* n0s, u32* arrAll, u32* ufAll,
                                         u32 umiL, u32* n1out, u32* n2out, u32* corrU, u32* corrC, u32* bestC,
                                         u32* bestU) {
    u64 gi = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= ngroups) return;
    u32 n0 = n0s[gi];
    if (n0 < 2) {
        n1out[gi] = n0;
        n2out[gi] = n0;
        if (corrU && n0 == 1) {
            corrU[gstart[gi]] = arrAll[3 * gstart[gi]];
            corrC[gstart[gi]] = arrAll[3 * gstart[gi]];
        }
        return;
    }
    u32* a = arrAll + 3 * gstart[gi];
    u32* uf = ufAll + gstart[gi];
    u32 maskLow = (u32)((1ULL << umiL) - 1);
    u32 nU1 = n0, nU2 = n0, nC = 0;
    collapse_low_half(a, n0, maskLow, nU1, nU2, nC, uf);
    for (u32 iu = 0; iu < 3 * n0; iu += 3) {  // the halves swapped
        u32 high = a[iu] >> umiL;
        a[iu] = ((a[iu] & maskLow) << umiL) | high;
    }
    for (i64 i = (i64)n0 / 2 - 1; i >= 0; i--) sift(a, (u64)i, n0);
    for (u64 end = n0 - 1; end > 0; end--) {
        for (int k = 0; k < 3; k++) {
            u32 t = a[k];
            a[k] = a[3 * end + k];
            a[3 * end + k] = t;
        }
        sift(a, 0, end);
    }
    collapse_low_half(a, n0, maskLow, nU1, nU2, nC, uf);
    u32 comps = 0;
    for (u32 c = 0; c < nC; c++) {
        u32 r = c;
        while (uf[r] != r) r = uf[r];
        if (r == c) comps++;
    }
    n1out[gi] = nU1 + comps;
    n2out[gi] = nU2;
    if (!corrU) return;
    u32* bc = bestC + gstart[gi];
    u32* bu = bestU + gstart[gi];
    for (u32 c = 0; c < nC; c++) bc[c] = 0;
    for (u32 iu = 0; iu < 3 * n0; iu += 3) {
        if (a[iu + 2] == 0xFFFFFFFFu) continue;
        u32 r = a[iu + 2];
        while (uf[r] != r) r = uf[r];
        u32 cnt = a[iu + 1] & 0x7FFFFFFFu;
        if (bc[r] < cnt) {
            bc[r] = cnt;
            bu[r] = ((a[iu] & maskLow) << umiL) | (a[iu] >> umiL);  // the halves back
        }
    }
    for (u32 iu = 0; iu < 3 * n0; iu += 3) {
        u32 u = ((a[iu] & maskLow) << umiL) | (a[iu] >> umiL);
        u32 c = u;
        if (a[iu + 2] != 0xFFFFFFFFu) {
            u32 r = a[iu + 2];
            while (uf[r] != r) r = uf[r];
            c = bu[r];
        }
        corrU[gstart[gi] + iu / 3] = u;
        corrC[gstart[gi] + iu / 3] = c;
    }
}

// Transcriptome::geneFullAlignOverlap: the genes whose full extent (introns too) overlaps a block of one of the
// read's alignments, on the strand of --soloStrand. gf*: the genes sorted by (start, end), eMax the running max of
// the ends. Per mapped read: ng (0, 1, or 2 for more) and the gene when one.
extern "C" __global__ void solo_genefull(int n, const ReadRes* res, const u64* slotptr, const u64* gfS,
                                         const u64* gfE, const u64* gfEmax, const u32* gfG, const u8* gfStr,
                                         int nGe, int strandType, int* ng, u32* gene) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const ReadRes& r = res[t];
    int cnt = 0;
    u32 g0 = 0;
    if (r.unmapType == -1 && nGe > 0) {
        for (u32 iA = 0; iA < r.nTr && iA < MAX_MULT; iA++) {
            const Tr& a = ((const Tr*)slotptr[r.mult[iA].job])[r.mult[iA].slot];
            for (int ib = (int)a.nExons - 1; ib >= 0; ib--) {
                u64 be1 = a.exG[ib] + a.exL[ib] - 1;
                // binarySearch1a: the last gene with start <= be1
                int gi1;
                if (be1 > gfS[nGe - 1]) {
                    gi1 = nGe - 1;
                } else if (be1 < gfS[0]) {
                    gi1 = -1;
                } else {
                    int i1 = 0, i2 = nGe - 1;
                    while (i2 > i1 + 1) {
                        int i3 = (i1 + i2) / 2;
                        if (gfS[i3] > be1) i2 = i3;
                        else i1 = i3;
                    }
                    while (i1 < nGe - 1 && be1 == gfS[i1 + 1]) ++i1;
                    gi1 = i1;
                }
                while (gi1 >= 0 && gfEmax[gi1] >= a.exG[ib]) {
                    if (gfE[gi1] >= a.exG[ib]) {
                        int str1 = gfStr[gi1] == 1 ? (int)a.Str : 1 - (int)a.Str;
                        if (strandType == -1 || strandType == str1) {
                            u32 g = gfG[gi1];
                            if (cnt == 0) {
                                g0 = g;
                                cnt = 1;
                            } else if (g != g0) {
                                cnt = 2;
                            }
                        }
                    }
                    --gi1;
                }
            }
        }
    }
    ng[t] = cnt;
    gene[t] = g0;
}

// Transcript::extractSpliceJunctions of the read's first alignment (reads with nTr == 1, mapped or not): the
// junctions (start, gap), up to MAX_N_EXONS - 1 per read, and whether all are annotated
extern "C" __global__ void solo_sj(int n, const ReadRes* res, const u64* slotptr, u32* nsj, u8* annot, u64* sj) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const ReadRes& r = res[t];
    u32 c = 0;
    bool an = true;
    if (r.nTr == 1 && r.mult[0].job != 0xFFFFFFFFu) {
        const Tr& a = ((const Tr*)slotptr[r.mult[0].job])[r.mult[0].slot];
        for (u32 iex = 0; iex + 1 < a.nExons; iex++) {
            if (a.canonSJ[iex] >= 0) {
                u64 s = a.exG[iex] + a.exL[iex];
                sj[(u64)t * 2 * (MAX_N_EXONS - 1) + 2 * c] = s;
                sj[(u64)t * 2 * (MAX_N_EXONS - 1) + 2 * c + 1] = a.exG[iex + 1] - s;
                c++;
                if (a.sjAnnot[iex] == 0) an = false;
            }
        }
    }
    nsj[t] = c;
    annot[t] = an ? 1 : 0;
}

// --soloSNPsites: the sites covered by the aligned bases of each read's BAM records (cellsnp-lite's pileup of the
// sorted BAM): the records of bam_records (--outSAMmultNmax, --outSAMfilter), their flag (strand, secondary, QC
// fail from filt, then --outSAMflagAND and OR as mateBAM) and MAPQ (STAR's: by the number of loci) through
// cellsnp-lite's read filters (MAPQ, no unmapped, secondary or QC fail, aligned length). keep: the reads with a
// barcode. Count pass (hoff null): hits per
// read to nhit; then per hit its site (index in sites), base (4: N), and its record's sort keys: hk1 (refID << 32 |
// pos) and hm (its index in the read's records), the order of the sorted BAM.
extern "C" __global__ void snp_hits(int n, const ReadRes* res, const u64* slotptr, const u8* R0, const u8* R2,
                                    const u64* roff, const u8* keep, const int* filt, const u64* sites, u32 nsites,
                                    u32 minMapq, u32 minLen, long long multNmax, u32* nhit, const u64* hoff, u32* hsite,
                                    u8* hbase, u64* hk1, u32* hm) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const ReadRes& r = res[t];
    u32 c = 0;
    u32 mapq = r.nTr >= 5 ? 0u : r.nTr >= 3 ? 1u : r.nTr == 2 ? 3u : (u32)par.outSAMmapqUnique;
    if (keep[t] && r.unmapType == -1 && mapq >= minMapq && nsites > 0) {
        u32 nout = r.nTr;
        if (multNmax >= 0 && (long long)nout > multNmax) nout = (u32)multNmax;
        u64 o = hoff ? hoff[t] : 0;
        for (u32 m = 0; m < nout; m++) {
            int j = sam_filter_pick(r, slotptr, m);
            if (j < 0) continue;
            const Tr& a = ((const Tr*)slotptr[r.mult[j].job])[r.mult[j].slot];
            bool primary = par.outSAMfilter == 2 ? m == 0
                : (r.nTr == 1) || (m == r.primary) || (par.primaryAllBest && a.maxScore == r.maxScore);
            u32 flag = (a.Str ? 16u : 0u) | (primary ? 0u : 256u) | (filt[t] ? 512u : 0u);
            flag = (flag & (u32)par.outSAMflagAND) | (u32)par.outSAMflagOR;
            u64 len = 0;
            for (u32 ie = 0; ie < a.nExons; ie++) len += a.exL[ie];
            if ((flag & (4u | 256u | 512u)) != 0 || ((flag & 1u) && !(flag & 2u)) || len < minLen) continue;
            const u8* R = (a.roStr == 0 ? R0 : R2) + roff[t];
            u64 key = ((u64)a.Chr << 32) | (u32)(a.exG[0] - gen.chrStart[a.Chr]);
            for (u32 ie = 0; ie < a.nExons; ie++) {
                u64 g0 = a.exG[ie], g1 = a.exG[ie] + a.exL[ie];
                u32 lo = 0, hi = nsites;  // the first site >= g0
                while (lo < hi) {
                    u32 mid = (lo + hi) / 2;
                    if (sites[mid] < g0) lo = mid + 1;
                    else hi = mid;
                }
                for (u32 i = lo; i < nsites && sites[i] < g1; i++) {
                    if (hoff) {
                        u8 b = R[a.exR[ie] + (sites[i] - g0)];
                        hsite[o + c] = i;
                        hbase[o + c] = b > 3 ? 4 : b;
                        hk1[o + c] = key;
                        hm[o + c] = m;
                    }
                    c++;
                }
            }
        }
    }
    if (!hoff) nhit[t] = c;
}

// The sorted BAM's records with the CB and UB tags appended (STAR >= 2.7.3a, SoloFeature::addBAMtags): per record,
// the barcode (cb, cbL bases, -1: "-") and UMI (umi, umiL bases, -1: "-"); block_size updated.
extern "C" __global__ void bam_add_cbub(long long n, const u8* in, const long long* ioff, const int* ilen, u8* out,
                                        const long long* ooff, const long long* cb, const long long* umi, int cbL,
                                        int umiL) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const u8* s = in + ioff[t];
    u8* d = out + ooff[t];
    int L = ilen[t];
    for (int i = 0; i < L; i++) d[i] = s[i];
    int p = L;
    const char* nt = "ACGT";
    for (int k = 0; k < 2; k++) {
        long long v = k == 0 ? cb[t] : umi[t];
        int len = k == 0 ? cbL : umiL;
        d[p++] = k == 0 ? 'C' : 'U';
        d[p++] = 'B';
        d[p++] = 'Z';
        if (v < 0) {
            d[p++] = '-';
        } else {
            for (int i = 0; i < len; i++) d[p + i] = nt[(v >> (2 * (len - 1 - i))) & 3];
            p += len;
        }
        d[p++] = 0;
    }
    u32 bs = (u32)(p - 4);
    d[0] = bs & 255;
    d[1] = (bs >> 8) & 255;
    d[2] = (bs >> 16) & 255;
    d[3] = (bs >> 24) & 255;
}
