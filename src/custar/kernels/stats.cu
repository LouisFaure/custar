// Statistics (Stats::transcriptStats and the counters of mappedFilter / outputAlignments) and the junctions of
// SJ.out.tab (ReadAlign::outputTranscriptSJ), one thread per read. Ported from STAR 2.7.2a.

// acc: 0 readN, 1 readBases, 2 mappedReadsU, 3 mappedReadsM, 4 unmappedOther, 5 unmappedShort, 6 unmappedMismatch,
// 7 unmappedMulti, 8 mappedMismatchesN, 9 mappedInsN, 10 mappedDelN, 11 mappedInsL, 12 mappedDelL, 13 mappedBases,
// 14..20 splicesN[motif 0..6], 21 splicesNsjdb, 22 unmappedAll (with the pairs that have one mate unmapped)
extern "C" __global__ void read_stats(int n, const ReadRes* res, const u64* slotptr, const u32* rlen0,
                                      const u32* rlen1, u64* acc) {
    // acc: 24 counters, summed with atomics per block
    __shared__ unsigned long long s[24];
    if (threadIdx.x < 24) s[threadIdx.x] = 0;
    __syncthreads();
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n && res[t].unmapType != -3) {  // -3: held for the second stage of BySJout
        const ReadRes& r = res[t];
        atomicAdd(&s[0], 1ULL);
        atomicAdd(&s[1], (unsigned long long)(rlen0[t] + rlen1[t]));
        if (r.unmapType == -1) {
            if (rlen1[t] > 0) {  // a pair with one mate unmapped (unmapType 4) counts as unmapped too
                const Tr& b = ((const Tr*)slotptr[r.best.job])[r.best.slot];
                bool m[2] = {false, false};
                m[b.exFrag[0]] = true;
                m[b.exFrag[b.nExons - 1]] = true;
                if (!(m[0] && m[1])) atomicAdd(&s[22], 1ULL);
            }
            if (r.nTr > 1) {
                atomicAdd(&s[3], 1ULL);
            } else {
                atomicAdd(&s[2], 1ULL);
                const Tr& T = ((const Tr*)slotptr[r.mult[0].job])[r.mult[0].slot];
                atomicAdd(&s[8], (unsigned long long)T.nMM);
                atomicAdd(&s[9], (unsigned long long)T.nIns);
                atomicAdd(&s[10], (unsigned long long)T.nDel);
                atomicAdd(&s[11], (unsigned long long)T.lIns);
                atomicAdd(&s[12], (unsigned long long)T.lDel);
                u64 mappedL = 0;
                for (u32 ii = 0; ii < T.nExons; ii++) mappedL += T.exL[ii];
                atomicAdd(&s[13], (unsigned long long)mappedL);
                for (u32 ii = 0; ii + 1 < T.nExons; ii++) {
                    if (T.canonSJ[ii] >= 0) atomicAdd(&s[14 + T.canonSJ[ii]], 1ULL);
                    if (T.sjAnnot[ii] == 1) atomicAdd(&s[21], 1ULL);
                }
            }
        } else if (r.unmapType == 0) {
            atomicAdd(&s[4], 1ULL);
            atomicAdd(&s[22], 1ULL);
        } else if (r.unmapType == 1) {
            atomicAdd(&s[5], 1ULL);
            atomicAdd(&s[22], 1ULL);
        } else if (r.unmapType == 2) {
            atomicAdd(&s[6], 1ULL);
            atomicAdd(&s[22], 1ULL);
        } else if (r.unmapType == 3) {
            atomicAdd(&s[7], 1ULL);
            atomicAdd(&s[22], 1ULL);
        } else if (r.unmapType <= -9 && r.unmapType >= -13) {
            // a chimeric read of --chimOutType WithinBAM (unmapType -10 - u): mappedFilter counted it, but STAR does
            // not reach outputAlignments (no mapped counts, no unmappedAll)
            int u = -10 - r.unmapType;
            if (u >= 0) atomicAdd(&s[4 + u], 1ULL);
        }
    }
    __syncthreads();
    if (threadIdx.x < 24 && s[threadIdx.x]) atomicAdd((unsigned long long*)&acc[threadIdx.x], s[threadIdx.x]);
}

struct SJRec {  // one junction of one read (OutSJ's Junction fields)
    u64 start;
    u32 gap;
    u32 countUnique, countMultiple;
    u16 overhang;
    signed char motif;
    u8 annot;
};

// The junctions of each mapped read, deduplicated within the read as outputTranscriptSJ does. Size pass when out
// is null (cnt: the junctions before deduplication), then the write pass at off[t] (cnt: after deduplication).
extern "C" __global__ void read_junctions(int n, const ReadRes* res, const u64* slotptr, u32* cnt, const u64* off,
                                          SJRec* out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const ReadRes& r = res[t];
    u32 N = 0;
    if (r.unmapType == -1) {
        SJRec* o = out ? out + off[t] : 0;
        for (u32 iTr = 0; iTr < r.nTr; iTr++) {
            const Tr& T = ((const Tr*)slotptr[r.mult[iTr].job])[r.mult[iTr].slot];
            for (u32 iex = 0; iex + 1 < T.nExons; iex++) {
                if (T.canonSJ[iex] < 0) continue;
                if (!o) {
                    N++;
                    continue;
                }
                u64 start = T.exG[iex] + T.exL[iex];
                u32 gap = (u32)(T.exG[iex + 1] - start);
                u16 oh = (u16)min_(T.exL[iex], T.exL[iex + 1]);
                bool dup = false;
                for (u32 ii = 0; ii < N; ii++) {
                    if (o[ii].start == start && o[ii].gap == gap) {
                        dup = true;
                        if (o[ii].overhang < oh) o[ii].overhang = oh;
                        break;
                    }
                }
                if (dup) continue;
                SJRec j;
                j.start = start;
                j.gap = gap;
                j.overhang = oh;
                j.motif = T.canonSJ[iex];
                j.annot = T.sjAnnot[iex];
                j.countUnique = r.nTr == 1 ? 1 : 0;
                j.countMultiple = r.nTr == 1 ? 0 : 1;
                o[N++] = j;
            }
        }
    }
    cnt[t] = N;
}

// ReadsPerGene.out.tab: Transcriptome::geneCountsAddAlign for each mapped read, one thread per read. exS/exE/exEmax/
// exStr/exGene: exonGeTrInfo.tab sorted by start, exEmax the running max of the ends. counts: per gene, 3 types
// (unstranded, same strand, reverse); extra: cMulti, cNone[3], cAmbig[3].
extern "C" __global__ void gene_counts(int n, const ReadRes* res, const u64* slotptr, const u64* exS, const u64* exE,
                                       const u64* exEmax, const u8* exStr, const u32* exGene, int nEx,
                                       unsigned long long* counts, unsigned long long* extra) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const ReadRes& r = res[t];
    if (r.unmapType != -1) return;
    if (r.nTr > 1) {
        atomicAdd(&extra[0], 1ULL);
        return;
    }
    const Tr& a = ((const Tr*)slotptr[r.mult[0].job])[r.mult[0].slot];
    int gene1[3] = {-1, -1, -1};
    for (int ib = (int)a.nExons - 1; ib >= 0; ib--) {
        u64 g1 = a.exG[ib] + a.exL[ib] - 1;
        // binarySearch1a: the last exon with start <= g1
        int e1;
        if (g1 > exS[nEx - 1]) {
            e1 = nEx - 1;
        } else if (g1 < exS[0]) {
            e1 = -1;
        } else {
            int i1 = 0, i2 = nEx - 1, i3;
            while (i2 > i1 + 1) {
                i3 = (i1 + i2) / 2;
                if (exS[i3] > g1) i2 = i3;
                else i1 = i3;
            }
            while (i1 < nEx - 1 && g1 == exS[i1 + 1]) ++i1;
            e1 = i1;
        }
        while (e1 >= 0 && exEmax[e1] >= a.exG[ib]) {
            if (exE[e1] >= a.exG[ib]) {
                u64 str1 = (u64)exStr[e1] - 1;
                for (int itype = 0; itype < 3; itype++) {
                    if (itype == 1 && a.Str != str1 && str1 < 2) continue;
                    if (itype == 2 && a.Str == str1 && str1 < 2) continue;
                    if (gene1[itype] == -1) gene1[itype] = (int)exGene[e1];
                    else if (gene1[itype] == -2) continue;
                    else if (gene1[itype] != (int)exGene[e1]) gene1[itype] = -2;
                }
            }
            --e1;
        }
    }
    for (int itype = 0; itype < 3; itype++) {
        if (gene1[itype] == -1) atomicAdd(&extra[1 + itype], 1ULL);
        else if (gene1[itype] == -2) atomicAdd(&extra[4 + itype], 1ULL);
        else atomicAdd(&counts[(u64)gene1[itype] * 3 + itype], 1ULL);
    }
}

// outFilterType BySJout, stage 1: the mapped reads with an unannotated junction in one of their alignments are held
// (unmapType -3) for the second stage
extern "C" __global__ void hold_reads(int n, ReadRes* res, const u64* slotptr, u32* held) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    ReadRes& r = res[t];
    u32 h = 0;
    if (r.unmapType == -1) {
        for (u32 iTr = 0; iTr < r.nTr && !h; iTr++) {
            const Tr& T = ((const Tr*)slotptr[r.mult[iTr].job])[r.mult[iTr].slot];
            for (u32 iex = 0; iex + 1 < T.nExons; iex++)
                if (T.canonSJ[iex] >= 0 && T.sjAnnot[iex] == 0) {
                    h = 1;
                    break;
                }
        }
    }
    if (h) r.unmapType = -3;
    held[t] = h;
}
