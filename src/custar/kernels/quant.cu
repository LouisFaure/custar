// --quantMode TranscriptomeSAM: the alignments projected on the transcripts (Aligned.toTranscriptome.out.bam).
// Ported from STAR 2.7.2a: ReadAlign_quantTranscriptome.cpp, Transcriptome_quantAlign.cpp (alignToTranscript,
// quantAlign).

struct AlnT {  // an alignment on a transcript
    u32 read, tr, nExons, Str;
    u32 exR[MAX_N_EXONS], exG[MAX_N_EXONS], exL[MAX_N_EXONS];
    u8 frag[MAX_N_EXONS];
    signed char canonSJ[MAX_N_EXONS];
};

struct TrDb {
    const u64 *trS, *trE, *trEmax;
    const u32 *trExI;
    const u16 *trExN;
    const u8 *trStr;
    const u32 *exSE, *exLenCum;
    u32 nTr;
};

__device__ __forceinline__ u32 binarySearch1_u32(u32 x, const u32* X, u32 N) {
    if (x > X[N - 1] || x < X[0]) return (u32)-1;
    u32 i1 = 0, i2 = N - 1, i3;
    while (i2 > i1 + 1) {
        i3 = (i1 + i2) / 2;
        if (X[i3] > x) i2 = i3;
        else i1 = i3;
    }
    while (i1 < N - 1 && x == X[i1 + 1]) ++i1;
    return i1;
}

// alignToTranscript; aG.canonSJ[aG.nExons-1] is -999 (set by the caller, as STAR does in place)
__device__ int alignToTranscript(const Tr& aG, u64 Lread, u64 trS1, u8 trStr1, const u32* exSE1, const u32* exLenCum1,
                                 u16 exN1, AlnT& aT) {
    u32 g1 = (u32)(aG.exG[0] - trS1);
    u32 ex1 = binarySearch1_u32(g1, exSE1, 2 * exN1);
    if (ex1 >= 2u * exN1) return 0;
    if (ex1 % 2 == 1) {
        if (exSE1[ex1] == g1) --ex1;
        else return 0;
    }
    ex1 = ex1 / 2;
    aT.nExons = 0;
    for (u32 iab = 0; iab < aG.nExons; iab++) {
        if (aG.exG[iab] + aG.exL[iab] > exSE1[2 * ex1 + 1] + trS1 + 1) return 0;
        if (iab == 0 || aG.canonSJ[iab - 1] < 0) {
            u32 ne = aT.nExons;
            aT.exR[ne] = aG.exR[iab];
            aT.exG[ne] = (u32)(aG.exG[iab] - trS1 - exSE1[2 * ex1] + exLenCum1[ex1]);
            aT.exL[ne] = aG.exL[iab];
            aT.frag[ne] = aG.exFrag[iab];
            if (ne > 0) aT.canonSJ[ne - 1] = aG.canonSJ[iab - 1];
            ++aT.nExons;
        } else {
            aT.exL[aT.nExons - 1] += aG.exL[iab];
        }
        int c = aG.canonSJ[iab];
        if (iab == aG.nExons - 1) c = -999;
        if (c == -999) {
            if (trStr1 == 2) {
                u32 trlength = exLenCum1[exN1 - 1] + exSE1[2 * exN1 - 1] - exSE1[2 * exN1 - 2] + 1;
                for (u32 iex = 0; iex < aT.nExons; iex++) {
                    aT.exR[iex] = (u32)(Lread - (aT.exR[iex] + aT.exL[iex]));
                    aT.exG[iex] = trlength - (aT.exG[iex] + aT.exL[iex]);
                }
                for (u32 iex = 0; iex < aT.nExons / 2; iex++) {
                    u32 o = aT.nExons - 1 - iex;
                    u32 t;
                    t = aT.exR[iex]; aT.exR[iex] = aT.exR[o]; aT.exR[o] = t;
                    t = aT.exG[iex]; aT.exG[iex] = aT.exG[o]; aT.exG[o] = t;
                    t = aT.exL[iex]; aT.exL[iex] = aT.exL[o]; aT.exL[o] = t;
                    u8 f = aT.frag[iex]; aT.frag[iex] = aT.frag[o]; aT.frag[o] = f;
                }
                for (u32 iex = 0; iex < (aT.nExons - 1) / 2; iex++) {
                    signed char s = aT.canonSJ[iex];
                    aT.canonSJ[iex] = aT.canonSJ[aT.nExons - 2 - iex];
                    aT.canonSJ[aT.nExons - 2 - iex] = s;
                }
            }
            return 1;
        } else if (c == -3) {
            ex1 = binarySearch1_u32((u32)(aG.exG[iab + 1] - trS1), exSE1, 2 * exN1);
            if (ex1 % 2 == 1) return 0;
            ex1 = ex1 / 2;
        } else if (c == -2 || c == -1) {
        } else {
            if (aG.exG[iab] + aG.exL[iab] == exSE1[2 * ex1 + 1] + trS1 + 1 && aG.exG[iab + 1] == exSE1[2 * (ex1 + 1)] + trS1)
                ++ex1;
            else
                return 0;
        }
    }
    return 0;
}

// quantTranscriptome for each mapped read: count pass (out null), then write pass at off[t]. ban: bit 0 indels
// allowed, bit 1 soft-clips allowed, bit 2 single-mate alignments of pairs allowed
extern "C" __global__ void tr_project(int n, const ReadRes* res, const u64* slotptr, const u8* R0, const u8* R2,
                                      const u64* roff, const u32* Lreads, const u32* rlen0, const u32* rlen1,
                                      const u64* trS, const u64* trE, const u64* trEmax, const u32* trExI,
                                      const u16* trExN, const u8* trStr, const u32* exSE, const u32* exLenCum,
                                      u32 nTr, int allow, int paired, u32* count, const u64* off, AlnT* out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const ReadRes& r = res[t];
    u32 nOut = 0;
    if (r.unmapType == -1) {
        u64 Lread = Lreads[t];
        u64 readLength[2] = {rlen0[t], rlen1[t]};
        u64 outFilterMismatchNmaxTotal =
            min_(par.outFilterMismatchNmax, (u64)(par.outFilterMismatchNoverReadLmax * (double)(readLength[0] + readLength[1])));
        Tr aG;
        // (--outSAMfilter KeepAllAddedReferences: trMult cut down to the alignments on the added chromosomes)
        u32 nKept = r.nTr;
        if (par.outSAMfilter == 2) {
            nKept = 0;
            while (sam_filter_pick(r, slotptr, nKept) >= 0) ++nKept;
        }
        u32 nTrOut = (u64)nKept < par.outSAMmultNmax ? nKept : (u32)par.outSAMmultNmax;
        for (u32 iag = 0; iag < nTrOut; iag++) {
            u32 jag = par.outSAMfilter == 2 ? (u32)sam_filter_pick(r, slotptr, iag) : iag;
            aG = ((const Tr*)slotptr[r.mult[jag].job])[r.mult[jag].slot];
            if (!(allow & 1) && (aG.nDel > 0 || aG.nIns > 0)) continue;
            if (!(allow & 4) && paired && aG.exFrag[0] == aG.exFrag[aG.nExons - 1]) continue;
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
            // quantAlign: the transcripts that may hold the alignment, back from the last one starting before it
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
                        if (out) {
                            aT.read = t;
                            aT.tr = tr1;
                            aT.Str = trStr[tr1] == 1 ? aG.Str : 1 - aG.Str;
                            out[off[t] + nOut] = aT;
                        }
                        nOut++;
                    }
                }
            } while (trEmax[tr1] >= aGend && tr1 > 0);
        }
    }
    if (!out) count[t] = nOut;
}

// The BAM records of the transcriptome alignments (alignBAM with trChrStart 0, outSAMattrOrderQuant): job k is AlnT k,
// index k - off[read] of nAlignT = count[read]; prim[read] is the one marked primary.
extern "C" __global__ void tr_bam(const AlnT* alns, u64 n, const u64* off, const u32* count, const u32* prim,
                                  const u32* rlen0, const u32* rlen1, const u8* names, const long long* name_off,
                                  const int* name_len, const u8* seqs, const u8* quals, const long long* offsets,
                                  const int* lengths, int paired, const int* filt, const u8* rgs,
                                  const u32* rg_off, const u32* rg_lens, const u32* fidx, const u64* attr, int nattr,
                                  const u8* xb, const long long* xb_off, const int* xb_len, const int* wasp,
                                  u8* outb, const u64* out_off, u64* out_len, const u32* clip5) {
    u64 k = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const AlnT& aT = alns[k];
    u32 t = aT.read;
    const u8* rg = rgs + rg_off[fidx[t]];
    int rg_len = (int)rg_lens[fidx[t]];
    u32 nTrOut = count[t];
    u32 iTrOut = (u32)(k - off[t]);
    bool primary = iTrOut == prim[t];
    Writer w;
    w.p = outb ? outb + out_off[k] : 0;
    w.n = 0;
    bool flagPaired = paired != 0;
    u64 readLength[2] = {rlen0[t], rlen1[t]};
    u32 iExMate = 0, nMates = 1;
    for (iExMate = 0; iExMate + 1 < aT.nExons; iExMate++)
        if (aT.canonSJ[iExMate] == -3) {
            nMates = 2;
            break;
        }
    u64 leftMate = flagPaired ? aT.Str : 0;
    u32 row0 = flagPaired ? 2 * t : t;
    u64 nameLen = (u64)name_len[row0];
    u64 lenOrigLeft = (u64)lengths[flagPaired ? 2 * t + leftMate : t];
    Cig cig[2];
    u32 ex1[2], ex2[2];
    // a Tr holding the fields alignBAM's CIGAR reads
    Tr tr;
    tr.nExons = aT.nExons;
    for (u32 i = 0; i < aT.nExons; i++) {
        tr.exR[i] = aT.exR[i];
        tr.exG[i] = aT.exG[i];
        tr.exL[i] = aT.exL[i];
        tr.exFrag[i] = aT.frag[i];
        tr.canonSJ[i] = i + 1 < aT.nExons ? aT.canonSJ[i] : 0;
        tr.sjAnnot[i] = 0;
    }
    tr.Str = aT.Str;  // the side of the clipped bases
    for (u32 imate = 0; imate < nMates; imate++) {
        u32 e1 = (imate == 0 ? 0 : iExMate + 1);
        u32 Mate = aT.frag[e1];
        u64 lenOrigMate = (u64)lengths[flagPaired ? 2 * t + Mate : t];
        mate_cigar(tr, imate, iExMate, leftMate, readLength, lenOrigLeft, lenOrigMate, cig[imate], ex1[imate], ex2[imate],
                   clip5, t);
    }
    for (u32 imate = 0; imate < nMates; imate++) {
        u64 rec0 = w.n;
        u32 samFLAG = 0;
        if (flagPaired) samFLAG = 0x0001 | (iExMate == aT.nExons - 1 ? 0x0008 : 0x0002);
        if (filt[row0]) samFLAG |= 0x200;
        if (!primary) samFLAG |= 0x100;
        u32 iEx1 = ex1[imate], iEx2 = ex2[imate];
        u32 Mate = aT.frag[iEx1];
        u32 Str = aT.Str;
        if (Mate == 0) {
            samFLAG |= Str * 0x10;
            if (nMates == 2) samFLAG |= (1 - Str) * 0x20;
        } else {
            samFLAG |= (1 - Str) * 0x10;
            if (nMates == 2) samFLAG |= Str * 0x20;
        }
        if (flagPaired) samFLAG |= (Mate == 0 ? 0x0040 : 0x0080);
        u32 rowM = flagPaired ? 2 * t + Mate : t;
        u64 seqLen = (u64)lengths[rowM];
        const Cig& c = cig[imate];
        int MAPQ = (int)par.outSAMmapqUnique;
        if (nTrOut >= 5) MAPQ = 0;
        else if (nTrOut >= 3) MAPQ = 1;
        else if (nTrOut == 2) MAPQ = 3;
        u64 pos = aT.exG[iEx1];
        u64 end = (u64)aT.exG[iEx2] + aT.exL[iEx2];
        w.i32(0);
        w.i32(aT.tr);
        w.i32((u32)pos);
        w.i32(((u32)reg2bin((int)pos, (int)end) << 16) | ((u32)MAPQ << 8) | (u32)(nameLen + 1));
        w.i32((((samFLAG & (u32)par.outSAMflagAND) | (u32)par.outSAMflagOR) << 16) | c.n);
        w.i32((u32)seqLen);
        if (nMates > 1) {
            w.i32(aT.tr);
            w.i32(aT.exG[(imate == 0 ? iExMate + 1 : 0)]);
            if (par.outSAMtlen == 1) {
                int tlen = (int)((u64)aT.exG[aT.nExons - 1] + aT.exL[aT.nExons - 1] - aT.exG[0]);
                w.i32((u32)(imate == 0 ? tlen : -tlen));
            } else {
                u64 e1 = (u64)aT.exG[aT.nExons - 1] + aT.exL[aT.nExons - 1];
                u64 e2 = (u64)aT.exG[iExMate] + aT.exL[iExMate];
                u64 s1 = aT.exG[0], s2 = aT.exG[iExMate + 1];
                int tlen = (int)((e1 > e2 ? e1 : e2) - (s1 < s2 ? s1 : s2));
                w.i32((u32)(imate == (s1 <= s2 ? 0u : 1u) ? tlen : -tlen));
            }
        } else {
            w.i32((u32)-1);
            w.i32((u32)-1);
            w.i32(0);
        }
        const u8* nm = names + name_off[row0];
        for (u64 i = 0; i < nameLen; i++) w.b(nm[i]);
        w.b(0);
        for (u32 i = 0; i < c.n; i++) w.i32(c.op[i]);
        const u8* sq = seqs + offsets[rowM];
        const u8* ql = quals + offsets[rowM];
        bool fwd = (Mate == Str);
        for (u64 jj = 0; jj < seqLen / 2; jj++) {
            u8 a = fwd ? sq[2 * jj] : revComplNt(sq[seqLen - 1 - 2 * jj]);
            u8 b2 = fwd ? sq[2 * jj + 1] : revComplNt(sq[seqLen - 2 - 2 * jj]);
            w.b((u8)(nuclToNumBAM(a) << 4 | nuclToNumBAM(b2)));
        }
        if (seqLen % 2 == 1) {
            u8 a = fwd ? sq[seqLen - 1] : revComplNt(sq[0]);
            w.b((u8)(nuclToNumBAM(a) << 4));
        }
        for (u64 ii = 0; ii < seqLen; ii++) w.b(par.outSAMnoQS ? 0xFF : (u8)((fwd ? ql[ii] : ql[seqLen - 1 - ii]) - 33));
        for (int ia = 0; ia < nattr; ia++) {
            switch (attr[ia]) {
                case ATTR_NH: attrInt(w, nTrOut, 'N', 'H'); break;
                case ATTR_HI: attrInt(w, (i64)iTrOut + par.outSAMattrIHstart, 'H', 'I'); break;
                case ATTR_MC:
                    if (nMates > 1) {
                        const Cig& o = cig[1 - imate];
                        w.b('M'); w.b('C'); w.b('Z');
                        const char ops[5] = {'M', 'I', 'D', 'N', 'S'};
                        for (u32 i = 0; i < o.n; i++) {
                            w_dec(w, o.op[i] >> 4);
                            w.b(ops[o.op[i] & 15]);
                        }
                        w.b(0);
                    }
                    break;
                case ATTR_RG:
                    w.b('R'); w.b('G'); w.b('Z');
                    for (int i = 0; i < rg_len; i++) w.b(rg[i]);
                    w.b(0);
                    break;
                case ATTR_vW:
                    if (wasp && wasp[t] != -1) {
                        w.b('v'); w.b('W'); w.b('i'); w.i32((u32)wasp[t]);
                    }
                    break;
                default: break;
            }
        }
        if (xb) {  // SAM input: the record's attributes (readNameExtra[Mate])
            u32 rx = flagPaired ? 2 * t + Mate : t;
            for (int i = 0; i < xb_len[rx]; i++) w.b(xb[xb_off[rx] + i]);
        }
        w.at(rec0, (u32)(w.n - rec0 - 4));
    }
    if (out_len) out_len[k] = w.n;
}
