// BAM records of the mapped reads: ReadAlign::outputAlignments and ReadAlign::alignBAM (mapped mates, the Standard
// attributes NH HI AS nM), one thread per alignment. Ported from STAR 2.7.2a: ReadAlign_alignBAM.cpp,
// ReadAlign_outputAlignments.cpp, SequenceFuns.cpp (nuclToNumBAM, revComplementNucleotides).

#define BAM_CIGAR_M 0
#define BAM_CIGAR_I 1
#define BAM_CIGAR_D 2
#define BAM_CIGAR_N 3
#define BAM_CIGAR_S 4
#define BAM_CIGAR_H 5

__device__ __forceinline__ u8 nuclToNumBAM(u8 cc) {
    switch (cc) {
        case '=': return 0;
        case 'A': case 'a': return 1;
        case 'C': case 'c': return 2;
        case 'M': case 'm': return 3;
        case 'G': case 'g': return 4;
        case 'R': case 'r': return 5;
        case 'S': case 's': return 6;
        case 'V': case 'v': return 7;
        case 'T': case 't': return 8;
        case 'W': case 'w': return 9;
        case 'Y': case 'y': return 10;
        case 'H': case 'h': return 11;
        case 'K': case 'k': return 12;
        case 'D': case 'd': return 13;
        case 'B': case 'b': return 14;
        default: return 15;
    }
}

__device__ __forceinline__ u8 revComplNt(u8 c) {
    switch (c) {
        case 'A': return 'T'; case 'C': return 'G'; case 'G': return 'C'; case 'T': return 'A'; case 'N': return 'N';
        case 'R': return 'Y'; case 'Y': return 'R'; case 'K': return 'M'; case 'M': return 'K'; case 'S': return 'S';
        case 'W': return 'W'; case 'B': return 'V'; case 'D': return 'H'; case 'V': return 'B'; case 'H': return 'D';
        case 'a': return 't'; case 'c': return 'g'; case 'g': return 'c'; case 't': return 'a'; case 'n': return 'n';
        case 'r': return 'y'; case 'y': return 'r'; case 'k': return 'm'; case 'm': return 'k'; case 's': return 's';
        case 'w': return 'w'; case 'b': return 'v'; case 'd': return 'h'; case 'v': return 'b'; case 'h': return 'd';
        default: return c;
    }
}

__device__ __forceinline__ int reg2bin(int beg, int end) {
    --end;
    if (beg >> 14 == end >> 14) return ((1 << 15) - 1) / 7 + (beg >> 14);
    if (beg >> 17 == end >> 17) return ((1 << 12) - 1) / 7 + (beg >> 17);
    if (beg >> 20 == end >> 20) return ((1 << 9) - 1) / 7 + (beg >> 20);
    if (beg >> 23 == end >> 23) return ((1 << 6) - 1) / 7 + (beg >> 23);
    if (beg >> 26 == end >> 26) return ((1 << 3) - 1) / 7 + (beg >> 26);
    return 0;
}

struct Writer {
    u8* p;  // null: count only
    u64 n;
    __device__ __forceinline__ void b(u8 v) {
        if (p) p[n] = v;
        n++;
    }
    __device__ __forceinline__ void i32(u32 v) {
        if (p) {
            p[n] = v & 255; p[n + 1] = (v >> 8) & 255; p[n + 2] = (v >> 16) & 255; p[n + 3] = v >> 24;
        }
        n += 4;
    }
    __device__ __forceinline__ void at(u64 off, u32 v) {
        if (p) {
            p[off] = v & 255; p[off + 1] = (v >> 8) & 255; p[off + 2] = (v >> 16) & 255; p[off + 3] = v >> 24;
        }
    }
};

// bamAttrArrayWriteInt
__device__ void attrInt(Writer& w, i64 x, char t0, char t1) {
    w.b(t0);
    w.b(t1);
    if (x < 0) {
        if (x >= -127) {
            w.b('c'); w.b((u8)(signed char)x);
        } else if (x >= -32767) {
            w.b('s'); u16 v = (u16)(short)x; w.b(v & 255); w.b(v >> 8);
        } else {
            w.b('i'); w.i32((u32)(int)x);
        }
    } else {
        if (x <= 255) {
            w.b('C'); w.b((u8)x);
        } else if (x <= 65535) {
            w.b('S'); w.b(x & 255); w.b((x >> 8) & 255);
        } else {
            w.b('I'); w.i32((u32)x);
        }
    }
}

struct BamIn {
    const u8* names;
    const long long* name_off;
    const int* name_len;
    const u8* seqs;
    const u8* quals;
    const long long* offsets;
    const int* lengths;
    int paired;
    const u8* R0;  // Read1[0] and Read1[2] of each read, for NM and MD
    const u8* R2;
    const u64* roff;
    const u8* rgs;      // the read group IDs (RG attribute), one after the other
    const u32* rg_off;  // per read group: its offset and length in rgs
    const u32* rg_len;
    const u32* fidx;    // per read: its file (its read group)
    const u8* rg;       // the read group of the current read, rg_len bytes (set per read)
    int rg_len_r;
    const int* filt;  // per row: the read failed the filter (x:Y:), flag 0x200
    const u8* chrn;   // SAM: the chromosome names, one after the other, their offsets and lengths
    const u32* chrn_off;
    const u32* chrn_len;
    // SAM input (readNameExtra): per row, the record's attributes as BAM attributes (xb) and as text (xt)
    const u8* xb;
    const long long* xb_off;
    const int* xb_len;
    const u8* xt;
    const long long* xt_off;
    const int* xt_len;
    const int* wasp;  // per read: waspType (vW), -1 for none
    const u32* clip5;  // per read: the bases clipped at its 5' end (--clipAdapterType CellRanger4), or null
};

__device__ __forceinline__ void w_extra_bam(Writer& w, const BamIn& in, u32 row) {
    if (!in.xb) return;
    const u8* x = in.xb + in.xb_off[row];
    for (int i = 0; i < in.xb_len[row]; i++) w.b(x[i]);
}

__device__ __forceinline__ void w_extra_text(Writer& w, const BamIn& in, u32 row) {
    if (!in.xt || in.xt_len[row] == 0) return;
    w.b('\t');
    const u8* x = in.xt + in.xt_off[row];
    for (int i = 0; i < in.xt_len[row]; i++) w.b(x[i]);
}

#define ATTR_NH 1
#define ATTR_HI 2
#define ATTR_AS 3
#define ATTR_nM 4
#define ATTR_NM 5
#define ATTR_MD 6
#define ATTR_jM 7
#define ATTR_jI 8
#define ATTR_XS 9
#define ATTR_MC 10
#define ATTR_ch 11
#define ATTR_RG 12
#define ATTR_vA 13
#define ATTR_vG 14
#define ATTR_vW 15

// vA (B:c) / vG (B:i) of a transcript's variants
__device__ void attr_vars(Writer& w, const Tr& v, const u8* R, bool genCoord) {
    u32 k = tr_vars(v, R, 0, 0, 0);
    if (!k) return;
    w.b('v'); w.b(genCoord ? 'G' : 'A'); w.b('B'); w.b(genCoord ? 'i' : 'c');
    w.i32(k);
    int N = (int)gen.snpN;
    for (u32 ie = 0; ie < v.nExons; ie++) {
        int isnp = binarySearch1b(v.exG[ie], gen.snpLoci, N);
        if (isnp < 0) continue;
        for (; isnp < N && v.exG[ie] + v.exL[ie] > gen.snpLoci[isnp]; isnp++) {
            if (genCoord) {
                w.i32((u32)(gen.snpLoci[isnp] - gen.chrStart[v.Chr]));
            } else {
                u8 ntR = R[(u64)v.exR[ie] + gen.snpLoci[isnp] - v.exG[ie]];
                u32 igt;
                if (ntR > 3) {
                    igt = 4;
                } else {
                    for (igt = 1; igt < 3; igt++)
                        if (gen.snpNt[3 * isnp + igt] == ntR) break;
                }
                w.b((u8)igt);
            }
        }
    }
}

struct Cig {
    u32 n;
    u32 op[2 + 3 * MAX_N_EXONS];  // len << 4 | op
    u64 trimL1, trimR1;            // the soft-clipped bases on the left and on the right
};

__device__ __forceinline__ void w_dec(Writer& w, u64 x) {
    char buf[24];
    int k = 0;
    do {
        buf[k++] = '0' + (char)(x % 10);
        x /= 10;
    } while (x);
    while (k) w.b(buf[--k]);
}

// the CIGAR of one mate (alignBAM and calcCIGAR), and its exons iEx1..iEx2
__device__ void mate_cigar(const Tr& trOut, u32 imate, u32 iExMate, u64 leftMate, const u64* readLength,
                           u64 lenOrigLeft, u64 lenOrigMate, Cig& c, u32& iEx1, u32& iEx2, const u32* clip5, u32 t) {
    iEx1 = (imate == 0 ? 0 : iExMate + 1);
    iEx2 = (imate == 0 ? iExMate : trOut.nExons - 1);
    // clipped bases: clip5pNtotal on the 5' side of the mate, clip3pNtotal (clip3p, adapter, clip3pAfterAdapter: what
    // is left of the original read) on the 3' side
    u32 Mate = trOut.exFrag[iEx1];
    u64 c5 = clip5 ? clip5[t] : par.clip5pNbases[Mate];  // (--clipAdapterType CellRanger4: per read)
    u64 rl = readLength[Mate];
    u64 c3 = lenOrigMate >= c5 + rl ? lenOrigMate - c5 - rl
                                    : par.clip3pNbases[Mate] + par.clip3pAfterAdapterNbases[Mate];
    u64 trimL = (trOut.Str == Mate) ? c5 : c3;
    u64 exR1 = trOut.exR[iEx1];
    u64 trimL1 = trimL + exR1 - (exR1 < readLength[leftMate] ? 0 : readLength[leftMate] + 1);
    c.n = 0;
    c.trimL1 = trimL1;
    if (trimL1 > 0) c.op[c.n++] = (u32)(trimL1 << 4 | BAM_CIGAR_S);
    for (u32 ii = iEx1; ii <= iEx2; ii++) {
        if (ii > iEx1) {
            u64 gapG = trOut.exG[ii] - (trOut.exG[ii - 1] + trOut.exL[ii - 1]);
            u64 gapR = (u64)trOut.exR[ii] - trOut.exR[ii - 1] - trOut.exL[ii - 1];
            if (gapR > 0) c.op[c.n++] = (u32)(gapR << 4 | BAM_CIGAR_I);
            if (trOut.canonSJ[ii - 1] >= 0 || trOut.sjAnnot[ii - 1] == 1) c.op[c.n++] = (u32)(gapG << 4 | BAM_CIGAR_N);
            else if (gapG > 0) c.op[c.n++] = (u32)(gapG << 4 | BAM_CIGAR_D);
        }
        c.op[c.n++] = (u32)((u64)trOut.exL[ii] << 4 | BAM_CIGAR_M);
    }
    u64 trimR1 = (exR1 < readLength[leftMate] ? lenOrigLeft : readLength[leftMate] + 1 + lenOrigMate) -
                 trOut.exR[iEx2] - trOut.exL[iEx2] - trimL;
    c.trimR1 = trimR1;
    if (trimR1 > 0) c.op[c.n++] = (u32)(trimR1 << 4 | BAM_CIGAR_S);
}

// samAttrNM_MD, written as the NM or the MD attribute
__device__ void attrNM_MD(Writer& w, const Tr& trOut, u32 iEx1, u32 iEx2, const u8* R, bool md) {
    u64 tagNM = 0, matchN = 0;
    if (md) {
        w.b('M'); w.b('D'); w.b('Z');
    }
    const char nt[6] = {'A', 'C', 'G', 'T', 'N', 'N'};
    for (u32 iex = iEx1; iex <= iEx2; iex++) {
        for (u64 ii = 0; ii < trOut.exL[iex]; ii++) {
            u8 r1 = R[ii + trOut.exR[iex]];
            u8 g1 = genome()[ii + trOut.exG[iex]];
            if (r1 != g1 || r1 == 4 || g1 == 4) {
                ++tagNM;
                if (md) {
                    w_dec(w, matchN);
                    w.b(nt[g1 < 5 ? g1 : 5]);
                }
                matchN = 0;
            } else {
                matchN++;
            }
        }
        if (iex < iEx2) {
            if (trOut.canonSJ[iex] == -1) {
                tagNM += trOut.exG[iex + 1] - (trOut.exG[iex] + trOut.exL[iex]);
                if (md) {
                    w_dec(w, matchN);
                    w.b('^');
                    for (u64 ii = trOut.exG[iex] + trOut.exL[iex]; ii < trOut.exG[iex + 1]; ii++) {
                        u8 g1 = genome()[ii];
                        w.b(nt[g1 < 5 ? g1 : 5]);
                    }
                }
                matchN = 0;
            } else if (trOut.canonSJ[iex] == -2) {
                tagNM += (u64)trOut.exR[iex + 1] - trOut.exR[iex] - trOut.exL[iex];
            }
        }
    }
    if (md) {
        w_dec(w, matchN);
        w.b(0);
    } else {
        attrInt(w, (i64)tagNM, 'N', 'M');
    }
}

// samAttrNM_MD's NM
__device__ u64 calcNM(const Tr& trOut, u32 iEx1, u32 iEx2, const u8* R) {
    u64 tagNM = 0;
    for (u32 iex = iEx1; iex <= iEx2; iex++) {
        for (u64 ii = 0; ii < trOut.exL[iex]; ii++) {
            u8 r1 = R[ii + trOut.exR[iex]];
            u8 g1 = genome()[ii + trOut.exG[iex]];
            if (r1 != g1 || r1 == 4 || g1 == 4) ++tagNM;
        }
        if (iex < iEx2) {
            if (trOut.canonSJ[iex] == -1) tagNM += trOut.exG[iex + 1] - (trOut.exG[iex] + trOut.exL[iex]);
            else if (trOut.canonSJ[iex] == -2) tagNM += (u64)trOut.exR[iex + 1] - trOut.exR[iex] - trOut.exL[iex];
        }
    }
    return tagNM;
}

// What a chimeric record's SA tag says about another record (chimericDetectionOldOutput)
struct RecInfo {
    u32 chr, pos, flag, mapq;
    u64 nm;
    Cig cig;
};

// The mate info of alignBAM's arguments (mateChr, mateStart relative to its chromosome, mateStrand), and alignType:
// -1 for a normal alignment, -10 for the representative part of a chimeric alignment, -11/-12/-13 for the
// supplementary part (hard clip on the left / right, soft clips)
struct MateArgs {
    u32 mateChr;
    u32 mateStart;
    u32 mateStrand;
    int alignType;
    const Tr* var;  // the transcript whose variants vA / vG give (null: the record's)
};

// The splitting of an alignment into mates (alignBAM's start): iExMate, nMates and the CIGARs
struct Mates {
    u32 iExMate, nMates;
    u64 leftMate;
    Cig cig[2];
    u32 ex1[2], ex2[2];
};

__device__ void split_mates(const Tr& trOut, u32 t, const BamIn& in, const u64* readLength, Mates& m) {
    bool flagPaired = in.paired != 0;
    m.nMates = 1;
    for (m.iExMate = 0; m.iExMate + 1 < trOut.nExons; m.iExMate++) {
        if (trOut.canonSJ[m.iExMate] == -3) {
            m.nMates = 2;
            break;
        }
    }
    m.leftMate = flagPaired ? trOut.Str : 0;
    u64 lenOrigLeft = (u64)in.lengths[flagPaired ? 2 * t + m.leftMate : t];
    for (u32 imate = 0; imate < m.nMates; imate++) {
        u32 e1 = (imate == 0 ? 0 : m.iExMate + 1);
        u32 Mate = trOut.exFrag[e1];
        u64 lenOrigMate = (u64)in.lengths[flagPaired ? 2 * t + Mate : t];
        mate_cigar(trOut, imate, m.iExMate, m.leftMate, readLength, lenOrigLeft, lenOrigMate, m.cig[imate],
                   m.ex1[imate], m.ex2[imate], in.clip5, t);
    }
}

// One mate's record of alignBAM (alignType < 0). info: when not null, what an SA tag needs about the record;
// sa: when not null, the SA tag (BAM bytes) to append
__device__ void mateBAM(Writer& w, const Tr& trOut, const Mates& m, u32 imate, u32 nTrOut, u32 iTrOut, u32 t,
                        const BamIn& in, bool primary, const MateArgs& ma, RecInfo* info, const u8* sa, u32 saLen) {
    bool flagPaired = in.paired != 0;
    u32 nMates = m.nMates, iExMate = m.iExMate;
    u64 trChrStart = gen.chrStart[trOut.Chr];
    u32 row0 = flagPaired ? 2 * t : t;
    u64 nameLen = (u64)in.name_len[row0];  // strlen(readName) - 1 ('@' not counted)
    const u8* R = (trOut.roStr == 0 ? in.R0 : in.R2) + in.roff[t];
    u64 rec0 = w.n;
    u32 samFLAG;
    if (flagPaired) {
        samFLAG = 0x0001;
        if (iExMate == trOut.nExons - 1) {
            if (ma.mateChr > gen.nChrReal) samFLAG |= 0x0008;
        } else {
            samFLAG |= 0x0002;
        }
    } else {
        samFLAG = 0;
    }
    if (in.filt[row0]) samFLAG |= 0x200;
    bool chimSuppl = ma.alignType == -11 || ma.alignType == -12 || ma.alignType == -13;
    if (chimSuppl) samFLAG |= 0x800;
    else if (!primary) samFLAG |= 0x100;
    u32 iEx1 = m.ex1[imate], iEx2 = m.ex2[imate];
    u32 Mate = trOut.exFrag[iEx1];
    u32 Str = trOut.Str;
    if (Mate == 0) {
        samFLAG |= Str * 0x10;
        if (nMates == 2) samFLAG |= (1 - Str) * 0x20;
    } else {
        samFLAG |= (1 - Str) * 0x10;
        if (nMates == 2) samFLAG |= Str * 0x20;
    }
    if (flagPaired) {
        samFLAG |= (Mate == 0 ? 0x0040 : 0x0080);
        if (nMates == 1 && ma.mateStrand == 1) samFLAG |= 0x20;
    }
    u32 rowM = flagPaired ? 2 * t + Mate : t;
    u64 lenOrigMate = (u64)in.lengths[rowM];
    Cig c = m.cig[imate];
    // hard clips of the supplementary chimeric part
    if (ma.alignType == -11 && c.trimL1 > 0) c.op[0] = (u32)(c.trimL1 << 4 | BAM_CIGAR_H);
    if (ma.alignType == -12 && c.trimR1 > 0) c.op[c.n - 1] = (u32)(c.trimR1 << 4 | BAM_CIGAR_H);
    int MAPQ = (int)par.outSAMmapqUnique;
    if (nTrOut >= 5) MAPQ = 0;
    else if (nTrOut >= 3) MAPQ = 1;
    else if (nTrOut == 2) MAPQ = 3;
    u64 seqLen = lenOrigMate;
    u64 seqOff = 0;
    if (ma.alignType == -11) {
        seqLen -= c.trimL1;
        seqOff = c.trimL1;
    } else if (ma.alignType == -12) {
        seqLen -= c.trimR1;
    }
    u64 pos = trOut.exG[iEx1] - trChrStart;
    u64 end = trOut.exG[iEx2] + trOut.exL[iEx2] - trChrStart;
    u32 flagOut = (samFLAG & (u32)par.outSAMflagAND) | (u32)par.outSAMflagOR;
    if (info) {
        info->chr = trOut.Chr;
        info->pos = (u32)pos;
        info->flag = flagOut;
        info->mapq = (u32)MAPQ;
        info->cig = c;
        info->nm = calcNM(trOut, iEx1, iEx2, R);
    }
    w.i32(0);  // block_size, set below
    w.i32(trOut.Chr);
    w.i32((u32)pos);
    w.i32(((u32)reg2bin((int)pos, (int)end) << 16) | ((u32)MAPQ << 8) | (u32)(nameLen + 1));
    w.i32((flagOut << 16) | c.n);
    w.i32((u32)seqLen);
    if (nMates > 1) {
        w.i32(trOut.Chr);
        w.i32((u32)(trOut.exG[(imate == 0 ? iExMate + 1 : 0)] - trChrStart));
        if (par.outSAMtlen == 1) {
            int tlen = (int)(trOut.exG[trOut.nExons - 1] + trOut.exL[trOut.nExons - 1] - trOut.exG[0]);
            w.i32((u32)(imate == 0 ? tlen : -tlen));
        } else {  // outSAMtlen 2: from the leftmost to the rightmost base of the two mates
            u64 e1 = trOut.exG[trOut.nExons - 1] + trOut.exL[trOut.nExons - 1];
            u64 e2 = trOut.exG[iExMate] + trOut.exL[iExMate];
            u64 s1 = trOut.exG[0], s2 = trOut.exG[iExMate + 1];
            int tlen = (int)((e1 > e2 ? e1 : e2) - (s1 < s2 ? s1 : s2));
            u32 leftMostMate = s1 <= s2 ? 0 : 1;
            w.i32((u32)(imate == leftMostMate ? tlen : -tlen));
        }
    } else if (ma.mateChr < gen.nChrReal) {
        w.i32(ma.mateChr);
        w.i32(ma.mateStart);
        w.i32(0);
    } else {
        w.i32((u32)-1);
        w.i32((u32)-1);
        w.i32(0);
    }
    const u8* nm = in.names + in.name_off[row0];
    for (u64 i = 0; i < nameLen; i++) w.b(nm[i]);
    w.b(0);
    for (u32 i = 0; i < c.n; i++) w.i32(c.op[i]);
    const u8* sq = in.seqs + in.offsets[rowM];
    const u8* ql = in.quals + in.offsets[rowM];
    bool fwd = (Mate == Str);
    // the read as written (reverse complemented when needed), from seqOff
    auto base = [&](u64 i) -> u8 { return fwd ? sq[i] : revComplNt(sq[lenOrigMate - 1 - i]); };
    auto qual = [&](u64 i) -> u8 { return fwd ? ql[i] : ql[lenOrigMate - 1 - i]; };
    for (u64 jj = 0; jj < seqLen / 2; jj++)
        w.b((u8)(nuclToNumBAM(base(seqOff + 2 * jj)) << 4 | nuclToNumBAM(base(seqOff + 2 * jj + 1))));
    if (seqLen % 2 == 1) w.b((u8)(nuclToNumBAM(base(seqOff + seqLen - 1)) << 4));
    for (u64 ii = 0; ii < seqLen; ii++) w.b(par.outSAMnoQS ? 0xFF : (u8)(qual(seqOff + ii) - 33));
    for (u32 ia = 0; ia < par.nAttr; ia++) {
        switch (par.attr[ia]) {
            case ATTR_NH: attrInt(w, nTrOut, 'N', 'H'); break;
            case ATTR_HI: attrInt(w, (i64)iTrOut + par.outSAMattrIHstart, 'H', 'I'); break;
            case ATTR_AS: attrInt(w, trOut.maxScore, 'A', 'S'); break;
            case ATTR_nM: attrInt(w, (i64)trOut.nMM, 'n', 'M'); break;
            case ATTR_NM: attrNM_MD(w, trOut, iEx1, iEx2, R, false); break;
            case ATTR_MD: attrNM_MD(w, trOut, iEx1, iEx2, R, true); break;
            case ATTR_jM:
            case ATTR_jI: {
                bool jm = par.attr[ia] == ATTR_jM;
                u32 nsj = 0;
                for (u32 ii = iEx1 + 1; ii <= iEx2; ii++)
                    if (trOut.canonSJ[ii - 1] >= 0 || trOut.sjAnnot[ii - 1] == 1) nsj++;
                w.b('j'); w.b(jm ? 'M' : 'I'); w.b('B'); w.b(jm ? 'c' : 'i');
                if (nsj == 0) {
                    w.i32(1);
                    if (jm) w.b((u8)-1);
                    else w.i32((u32)-1);
                } else {
                    w.i32(jm ? nsj : 2 * nsj);
                    for (u32 ii = iEx1 + 1; ii <= iEx2; ii++) {
                        if (!(trOut.canonSJ[ii - 1] >= 0 || trOut.sjAnnot[ii - 1] == 1)) continue;
                        if (jm) {
                            w.b((u8)(trOut.canonSJ[ii - 1] + (trOut.sjAnnot[ii - 1] == 0 ? 0 : 20)));
                        } else {
                            w.i32((u32)(int)(trOut.exG[ii - 1] + trOut.exL[ii - 1] + 1 - trChrStart));
                            w.i32((u32)(int)(trOut.exG[ii] - trChrStart));
                        }
                    }
                }
                break;
            }
            case ATTR_XS:
                if (trOut.sjMotifStrand == 1 || trOut.sjMotifStrand == 2) {
                    w.b('X'); w.b('S'); w.b('A'); w.b(trOut.sjMotifStrand == 1 ? '+' : '-');
                }
                break;
            case ATTR_MC:
                if (nMates > 1) {
                    const Cig& o = m.cig[1 - imate];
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
                for (int i = 0; i < in.rg_len_r; i++) w.b(in.rg[i]);
                w.b(0);
                break;
            case ATTR_ch:
                if (ma.alignType <= -10) {
                    w.b('c'); w.b('h'); w.b('A'); w.b('1');
                }
                break;
            case ATTR_vA:
            case ATTR_vG: {
                const Tr& v = ma.var ? *ma.var : trOut;
                attr_vars(w, v, (v.roStr == 0 ? in.R0 : in.R2) + in.roff[t], par.attr[ia] == ATTR_vG);
                break;
            }
            case ATTR_vW:
                if (in.wasp && in.wasp[t] != -1) {
                    w.b('v'); w.b('W'); w.b('i'); w.i32((u32)in.wasp[t]);
                }
                break;
            default: break;
        }
    }
    w_extra_bam(w, in, rowM);  // readNameExtra[Mate]
    for (u32 i = 0; i < saLen; i++) w.b(sa[i]);
    w.at(rec0, (u32)(w.n - rec0 - 4));
}

// The records of one alignment (one or two mates), in alignBAM's order
// keys (when not null): per record, (refID << 32 | pos) and its offset in the output, as BAMoutput::coordOneAlign
// sorts them; nrec: the number of records written
__device__ u64 alignBAM(Writer& w, const Tr& trOut, u32 nTrOut, u32 iTrOut, u32 t, const BamIn& in,
                        const u64* readLength, bool primary, u64* keys, u32& nrec, u64 iReadAll) {
    Mates m;
    split_mates(trOut, t, in, readLength, m);
    MateArgs ma = {0xFFFFFFFFu, 0xFFFFFFFFu, 0, -1, 0};
    u64 start = w.n;
    for (u32 imate = 0; imate < m.nMates; imate++) {
        u64 rec0 = w.n;
        mateBAM(w, trOut, m, imate, nTrOut, iTrOut, t, in, primary, ma, 0, 0, 0);
        if (keys) {
            keys[3 * imate] = ((u64)trOut.Chr << 32) | (u32)(trOut.exG[m.ex1[imate]] - gen.chrStart[trOut.Chr]);
            keys[3 * imate + 1] = (iReadAll << 32) | ((u64)iTrOut << 8) | trOut.exFrag[0];
            keys[3 * imate + 2] = rec0;
        }
    }
    nrec = m.nMates;
    return w.n - start;
}

// alignBAM with alignType >= 0: the records of the unmapped mates (mateMapped[imate] false). trOut: trBest, or
// the transcript of the mapped mate (null: trInit, maxScore 0, nMM 0)
__device__ u64 unmappedBAM(Writer& w, const Tr* trOut, int alignType, const bool* mateMapped, u32 t, const BamIn& in,
                           bool primary, bool keepPairs, u64* keys, u32& nrec, u64 iReadAll) {
    bool flagPaired = in.paired != 0;
    u32 nmates = flagPaired ? 2 : 1;
    u32 row0 = flagPaired ? 2 * t : t;
    u64 nameLen = (u64)in.name_len[row0];
    u64 start = w.n;
    nrec = 0;
    for (u32 imate = 0; imate < nmates; imate++) {
        if (mateMapped[imate]) continue;
        u64 rec0 = w.n;
        u32 samFLAG = 0x4;
        u32 mateChr = 0xFFFFFFFFu, mateStart = 0;
        if (flagPaired) {
            samFLAG |= 0x1 + (imate == 0 ? 0x40 : 0x80);
            if (mateMapped[1 - imate]) {
                if (trOut->Str != (1 - imate)) samFLAG |= 0x20;
                mateChr = trOut->Chr;
                mateStart = (u32)(trOut->exG[0] - gen.chrStart[mateChr]);
                if (!primary && keepPairs) samFLAG |= 0x100;
            } else {
                samFLAG |= 0x8;
            }
        }
        if (in.filt[row0]) samFLAG |= 0x200;
        u32 rowM = flagPaired ? 2 * t + imate : t;
        u64 seqLen = (u64)in.lengths[rowM];
        w.i32(0);
        w.i32((u32)-1);
        w.i32((u32)-1);
        w.i32(((u32)reg2bin(-1, 0) << 16) | (u32)(nameLen + 1));
        w.i32(((samFLAG & (u32)par.outSAMflagAND) | (u32)par.outSAMflagOR) << 16);
        w.i32((u32)seqLen);
        bool mc = mateChr < gen.nChrReal;
        w.i32(mc ? mateChr : (u32)-1);
        w.i32(mc ? mateStart : (u32)-1);
        w.i32(0);
        const u8* nm = in.names + in.name_off[row0];
        for (u64 i = 0; i < nameLen; i++) w.b(nm[i]);
        w.b(0);
        const u8* sq = in.seqs + in.offsets[rowM];
        const u8* ql = in.quals + in.offsets[rowM];
        for (u64 jj = 0; jj < seqLen / 2; jj++) w.b((u8)(nuclToNumBAM(sq[2 * jj]) << 4 | nuclToNumBAM(sq[2 * jj + 1])));
        if (seqLen % 2 == 1) w.b((u8)(nuclToNumBAM(sq[seqLen - 1]) << 4));
        for (u64 ii = 0; ii < seqLen; ii++) w.b(par.outSAMnoQS ? 0xFF : (u8)(ql[ii] - 33));
        attrInt(w, 0, 'N', 'H');
        attrInt(w, 0, 'H', 'I');
        attrInt(w, trOut ? trOut->maxScore : 0, 'A', 'S');
        attrInt(w, trOut ? (i64)trOut->nMM : 0, 'n', 'M');
        w.b('u'); w.b('T'); w.b('A'); w.b((u8)('0' + alignType));
        if (in.rg_len_r > 0) {
            w.b('R'); w.b('G'); w.b('Z');
            for (int i = 0; i < in.rg_len_r; i++) w.b(in.rg[i]);
            w.b(0);
        }
        w_extra_bam(w, in, rowM);
        w.at(rec0, (u32)(w.n - rec0 - 4));
        if (keys) {
            keys[3 * nrec] = 0xFFFFFFFFFFFFFFFFULL;
            keys[3 * nrec + 1] = iReadAll;
            keys[3 * nrec + 2] = rec0;
        }
        nrec++;
    }
    return w.n - start;
}


// ---- SAM text (outputTranscriptSAM) ----

__device__ __forceinline__ void w_int(Writer& w, i64 x) {
    if (x < 0) {
        w.b('-');
        w_dec(w, (u64)(-x));
    } else {
        w_dec(w, (u64)x);
    }
}

__device__ __forceinline__ void w_lit(Writer& w, const char* s) {
    while (*s) w.b((u8)*s++);
}

__device__ __forceinline__ void w_chr(Writer& w, const BamIn& in, u64 chr) {
    const u8* s = in.chrn + in.chrn_off[chr];
    for (u32 i = 0; i < in.chrn_len[chr]; i++) w.b(s[i]);
}

__device__ void w_cigar(Writer& w, const Cig& c) {
    const char ops[5] = {'M', 'I', 'D', 'N', 'S'};
    for (u32 i = 0; i < c.n; i++) {
        w_dec(w, c.op[i] >> 4);
        w.b(ops[c.op[i] & 15]);
    }
}

// samAttrNM_MD as text: \tNM:i:n or \tMD:Z:...
__device__ void samNM_MD(Writer& w, const Tr& trOut, u32 iEx1, u32 iEx2, const u8* R, bool md) {
    u64 tagNM = 0, matchN = 0;
    if (md) w_lit(w, "\tMD:Z:");
    const char nt[6] = {'A', 'C', 'G', 'T', 'N', 'N'};
    for (u32 iex = iEx1; iex <= iEx2; iex++) {
        for (u64 ii = 0; ii < trOut.exL[iex]; ii++) {
            u8 r1 = R[ii + trOut.exR[iex]];
            u8 g1 = genome()[ii + trOut.exG[iex]];
            if (r1 != g1 || r1 == 4 || g1 == 4) {
                ++tagNM;
                if (md) {
                    w_dec(w, matchN);
                    w.b(nt[g1 < 5 ? g1 : 5]);
                }
                matchN = 0;
            } else {
                matchN++;
            }
        }
        if (iex < iEx2) {
            if (trOut.canonSJ[iex] == -1) {
                tagNM += trOut.exG[iex + 1] - (trOut.exG[iex] + trOut.exL[iex]);
                if (md) {
                    w_dec(w, matchN);
                    w.b('^');
                    for (u64 ii = trOut.exG[iex] + trOut.exL[iex]; ii < trOut.exG[iex + 1]; ii++) {
                        u8 g1 = genome()[ii];
                        w.b(nt[g1 < 5 ? g1 : 5]);
                    }
                }
                matchN = 0;
            } else if (trOut.canonSJ[iex] == -2) {
                tagNM += (u64)trOut.exR[iex + 1] - trOut.exR[iex] - trOut.exL[iex];
            }
        }
    }
    if (md) {
        w_dec(w, matchN);
    } else {
        w_lit(w, "\tNM:i:");
        w_dec(w, tagNM);
    }
}

// outputTranscriptSAM of an alignment (unmapType -1): one line per mate. Unlike alignBAM: TLEN is always the span
// of the pair (no --outSAMtlen 2), the sequence is the read as given, no ch attribute.
__device__ u64 alignSAM(Writer& w, const Tr& trOut, u32 nTrOut, u32 iTrOut, u32 t, const BamIn& in,
                        const u64* readLength, bool primary, u32& nrec, u32 mateChr = 0xFFFFFFFFu,
                        u64 mateStart = 0, int mateStrand = 0) {
    bool flagPaired = in.paired != 0;
    u32 iExMate = 0;
    u32 nMates = 1;
    for (iExMate = 0; iExMate + 1 < trOut.nExons; iExMate++) {
        if (trOut.canonSJ[iExMate] == -3) {
            nMates = 2;
            break;
        }
    }
    u64 leftMate = flagPaired ? trOut.Str : 0;
    u64 trChrStart = gen.chrStart[trOut.Chr];
    u32 row0 = flagPaired ? 2 * t : t;
    u64 lenOrigLeft = (u64)in.lengths[flagPaired ? 2 * t + leftMate : t];
    Cig cig[2];
    u32 ex1[2], ex2[2];
    for (u32 imate = 0; imate < nMates; imate++) {
        u32 e1 = (imate == 0 ? 0 : iExMate + 1);
        u32 Mate = trOut.exFrag[e1];
        u64 lenOrigMate = (u64)in.lengths[flagPaired ? 2 * t + Mate : t];
        mate_cigar(trOut, imate, iExMate, leftMate, readLength, lenOrigLeft, lenOrigMate, cig[imate], ex1[imate],
                   ex2[imate], in.clip5, t);
    }
    const u8* R = (trOut.roStr == 0 ? in.R0 : in.R2) + in.roff[t];
    u64 start = w.n;
    for (u32 imate = 0; imate < nMates; imate++) {
        u32 samFLAG;
        if (flagPaired) {
            samFLAG = 0x0001;
            if (iExMate == trOut.nExons - 1) {
                if (mateChr > gen.nChrReal) samFLAG |= 0x0008;
            } else {
                samFLAG |= 0x0002;
            }
        } else {
            samFLAG = 0;
        }
        if (in.filt[row0]) samFLAG |= 0x200;
        u32 iEx1 = ex1[imate], iEx2 = ex2[imate];
        u32 Mate = trOut.exFrag[iEx1];
        u32 Str = trOut.Str;
        if (Mate == 0) {
            samFLAG |= Str * 0x10;
            if (nMates == 2) samFLAG |= (1 - Str) * 0x20;
        } else {
            samFLAG |= (1 - Str) * 0x10;
            if (nMates == 2) samFLAG |= Str * 0x20;
        }
        if (flagPaired) {
            samFLAG |= (Mate == 0 ? 0x0040 : 0x0080);
            if (nMates == 1 && mateStrand == 1) samFLAG |= 0x20;
        }
        if (!primary) samFLAG |= 0x100;
        int MAPQ = (int)par.outSAMmapqUnique;
        if (nTrOut >= 5) MAPQ = 0;
        else if (nTrOut >= 3) MAPQ = 1;
        else if (nTrOut == 2) MAPQ = 3;
        const u8* nm = in.names + in.name_off[row0];
        for (int i = 0; i < in.name_len[row0]; i++) w.b(nm[i]);
        w.b('\t');
        w_dec(w, (samFLAG & (u32)par.outSAMflagAND) | (u32)par.outSAMflagOR);
        w.b('\t');
        w_chr(w, in, trOut.Chr);
        w.b('\t');
        w_dec(w, trOut.exG[iEx1] + 1 - trChrStart);
        w.b('\t');
        w_dec(w, (u64)MAPQ);
        w.b('\t');
        w_cigar(w, cig[imate]);
        if (nMates > 1) {
            w_lit(w, "\t=\t");
            w_dec(w, trOut.exG[(imate == 0 ? iExMate + 1 : 0)] + 1 - trChrStart);
            w.b('\t');
            if (imate != 0) w.b('-');
            w_dec(w, trOut.exG[trOut.nExons - 1] + trOut.exL[trOut.nExons - 1] - trOut.exG[0]);
        } else if (mateChr < gen.nChrReal) {
            w.b('\t');
            w_chr(w, in, mateChr);
            w.b('\t');
            w_dec(w, mateStart + 1 - gen.chrStart[mateChr]);
            w_lit(w, "\t0");
        } else {
            w_lit(w, "\t*\t0\t0");
        }
        w.b('\t');
        u32 rowM = flagPaired ? 2 * t + Mate : t;
        u64 seqLen = (u64)in.lengths[rowM];
        const u8* sq = in.seqs + in.offsets[rowM];
        const u8* ql = in.quals + in.offsets[rowM];
        bool fwd = (Mate == Str);
        for (u64 ii = 0; ii < seqLen; ii++) w.b(fwd ? sq[ii] : revComplNt(sq[seqLen - 1 - ii]));
        w.b('\t');
        if (par.outSAMnoQS) {
            w.b('*');
        } else {
            for (u64 ii = 0; ii < seqLen; ii++) w.b(fwd ? ql[ii] : ql[seqLen - 1 - ii]);
        }
        for (u32 ia = 0; ia < par.nAttr; ia++) {
            switch (par.attr[ia]) {
                case ATTR_NH: w_lit(w, "\tNH:i:"); w_dec(w, nTrOut); break;
                case ATTR_HI: w_lit(w, "\tHI:i:"); w_int(w, (i64)iTrOut + par.outSAMattrIHstart); break;
                case ATTR_AS: w_lit(w, "\tAS:i:"); w_int(w, trOut.maxScore); break;
                case ATTR_nM: w_lit(w, "\tnM:i:"); w_dec(w, trOut.nMM); break;
                case ATTR_NM: samNM_MD(w, trOut, iEx1, iEx2, R, false); break;
                case ATTR_MD: samNM_MD(w, trOut, iEx1, iEx2, R, true); break;
                case ATTR_jM:
                case ATTR_jI: {
                    bool jm = par.attr[ia] == ATTR_jM;
                    w_lit(w, jm ? "\tjM:B:c" : "\tjI:B:i");
                    u32 nsj = 0;
                    for (u32 ii = iEx1 + 1; ii <= iEx2; ii++) {
                        if (!(trOut.canonSJ[ii - 1] >= 0 || trOut.sjAnnot[ii - 1] == 1)) continue;
                        nsj++;
                        w.b(',');
                        if (jm) {
                            w_int(w, (i64)trOut.canonSJ[ii - 1] + (trOut.sjAnnot[ii - 1] == 0 ? 0 : 20));
                        } else {
                            w_dec(w, trOut.exG[ii - 1] + trOut.exL[ii - 1] + 1 - trChrStart);
                            w.b(',');
                            w_dec(w, trOut.exG[ii] - trChrStart);
                        }
                    }
                    if (nsj == 0) w_lit(w, ",-1");
                    break;
                }
                case ATTR_XS:
                    if (trOut.sjMotifStrand == 1) w_lit(w, "\tXS:A:+");
                    else if (trOut.sjMotifStrand == 2) w_lit(w, "\tXS:A:-");
                    break;
                case ATTR_MC:
                    if (nMates > 1) {
                        w_lit(w, "\tMC:Z:");
                        w_cigar(w, cig[1 - imate]);
                    }
                    break;
                case ATTR_RG:
                    w_lit(w, "\tRG:Z:");
                    for (int i = 0; i < in.rg_len_r; i++) w.b(in.rg[i]);
                    break;
                default: break;  // ch: BAM only
            }
        }
        w_extra_text(w, in, flagPaired ? 2 * t + imate : t);  // readNameExtra[imate] (sic: imate, not Mate)
        w.b('\n');
    }
    nrec = nMates;
    return w.n - start;
}

// outputTranscriptSAM with unmapType >= 0: the unmapped mates. No --outSAMflagOR/AND, the qualities even with
// NoQS, the read as given
__device__ u64 unmappedSAM(Writer& w, const Tr* trOut, int unmapType, const bool* mateMapped, u32 t,
                           const BamIn& in, bool primary, bool keepPairs, u32& nrec) {
    bool flagPaired = in.paired != 0;
    u32 nmates = flagPaired ? 2 : 1;
    u32 row0 = flagPaired ? 2 * t : t;
    u64 start = w.n;
    nrec = 0;
    for (u32 imate = 0; imate < nmates; imate++) {
        if (mateMapped[imate]) continue;
        bool other = flagPaired && mateMapped[1 - imate];
        u32 samFLAG = 0x4;
        if (flagPaired) {
            samFLAG |= 0x1 + (imate == 0 ? 0x40 : 0x80);
            if (other) {
                if (trOut->Str != (1 - imate)) samFLAG |= 0x20;
            } else {
                samFLAG |= 0x8;
            }
        }
        if (in.filt[row0]) samFLAG |= 0x200;
        if (other && !primary && keepPairs) samFLAG |= 0x100;
        const u8* nm = in.names + in.name_off[row0];
        for (int i = 0; i < in.name_len[row0]; i++) w.b(nm[i]);
        w.b('\t');
        w_dec(w, samFLAG);
        w_lit(w, "\t*\t0\t0\t*");
        if (other) {
            w.b('\t');
            w_chr(w, in, trOut->Chr);
            w.b('\t');
            w_dec(w, trOut->exG[0] + 1 - gen.chrStart[trOut->Chr]);
        } else {
            w_lit(w, "\t*\t0");
        }
        w_lit(w, "\t0\t");
        u32 rowM = flagPaired ? 2 * t + imate : t;
        u64 seqLen = (u64)in.lengths[rowM];
        const u8* sq = in.seqs + in.offsets[rowM];
        const u8* ql = in.quals + in.offsets[rowM];
        for (u64 ii = 0; ii < seqLen; ii++) w.b(sq[ii]);
        w.b('\t');
        for (u64 ii = 0; ii < seqLen; ii++) w.b(ql[ii]);
        w_lit(w, "\tNH:i:0\tHI:i:0\tAS:i:");
        w_int(w, trOut ? trOut->maxScore : 0);
        w_lit(w, "\tnM:i:");
        w_dec(w, trOut ? trOut->nMM : 0);
        w_lit(w, "\tuT:A:");
        w_dec(w, (u64)unmapType);
        if (in.rg_len_r > 0) {
            w_lit(w, "\tRG:Z:");
            for (int i = 0; i < in.rg_len_r; i++) w.b(in.rg[i]);
        }
        w_extra_text(w, in, rowM);
        w.b('\n');
        nrec++;
    }
    return w.n - start;
}


// the start of chimericDetectionOldOutput: the scores recalculated, the representative part and the primary flags
__device__ void chim_prepare(const ChimRec& c, u32 t, const BamIn& in, Tr* tr, int& chimRepresent, int& chimType) {
    tr[0] = c.tr[0];
    tr[1] = c.tr[1];
    alignScore(tr[0], (tr[0].roStr == 0 ? in.R0 : in.R2) + in.roff[t]);
    alignScore(tr[1], (tr[1].roStr == 0 ? in.R0 : in.R2) + in.roff[t]);
    if (tr[0].exFrag[0] != tr[0].exFrag[tr[0].nExons - 1]) {
        chimRepresent = 0; chimType = 1; tr[0].primaryFlag = 1; tr[1].primaryFlag = 0;
    } else if (tr[1].exFrag[0] != tr[1].exFrag[tr[1].nExons - 1]) {
        chimRepresent = 1; chimType = 1; tr[1].primaryFlag = 1; tr[0].primaryFlag = 0;
    } else if (tr[0].exFrag[0] != tr[1].exFrag[0]) {
        chimRepresent = -1; chimType = 2; tr[0].primaryFlag = 1; tr[1].primaryFlag = 1;
    } else {
        chimRepresent = (tr[0].maxScore > tr[1].maxScore) ? 0 : 1;
        chimType = 3;
        tr[chimRepresent].primaryFlag = 1;
        tr[1 - chimRepresent].primaryFlag = 0;
    }
}

// chimericDetectionOldOutput, WithinBAM: the records of the two chimeric parts (the representative one as a normal
// alignment, the other as supplementary, 0x800, with SA tags between the two), in STAR's order
__device__ u64 chimBAM(Writer& w, const ChimRec& c, u32 t, const BamIn& in, const u64* readLength, u64* keys,
                       u32& nrec, u64 iReadAll) {
    Tr tr[2];
    int chimRepresent, chimType;
    chim_prepare(c, t, in, tr, chimRepresent, chimType);
    Mates ms[2];
    MateArgs ma[2];
    int bamN = 0, bamIsuppl = -1, bamIrepr = -1;
    for (int itr = 0; itr < 2; itr++) {
        u32 mateChr = 0xFFFFFFFFu;
        u64 mateStart = (u64)-1;
        u32 mateStrand = 0;
        int alignType;
        if (chimType == 2) {
            const Tr& o = tr[1 - itr];
            mateChr = o.Chr;
            mateStart = o.exG[0];
            mateStrand = (o.Str != o.exFrag[0]) ? 1 : 0;
            alignType = -10;
        } else if (chimRepresent == itr) {
            alignType = -10;
            bamIrepr = bamN;
            if (tr[itr].exFrag[0] != tr[1 - itr].exFrag[0]) ++bamIrepr;
        } else {
            alignType = par.chimOutBamHardClip ? (((u32)(itr % 2) == tr[itr].Str) ? -12 : -11) : -13;
            bamIsuppl = bamN;
            if (chimType == 1) {
                const Tr& rp = tr[chimRepresent];
                u32 iex = 0;
                for (; iex + 1 < rp.nExons; iex++)
                    if (rp.exFrag[iex] != tr[itr].exFrag[0]) break;
                mateChr = rp.Chr;
                mateStart = rp.exG[iex];
                mateStrand = (rp.Str != rp.exFrag[iex]) ? 1 : 0;
            }
        }
        ma[itr].mateChr = mateChr;
        ma[itr].mateStart = (u32)(mateStart - gen.chrStart[mateChr < gen.nChrReal ? mateChr : 0]);
        ma[itr].mateStrand = mateStrand;
        ma[itr].alignType = alignType;
        ma[itr].var = &c.orig[itr];  // (the variants of the parts before the junction was shifted)
        split_mates(tr[itr], t, in, readLength, ms[itr]);
        bamN += (int)ms[itr].nMates;
    }
    // what the SA tags say: the records' positions, CIGARs, MAPQs and NMs
    RecInfo info[4];
    if (bamIrepr >= 0 && bamIsuppl >= 0) {
        Writer dry;
        dry.p = 0;
        dry.n = 0;
        int ii = 0;
        for (int itr = 0; itr < 2; itr++)
            for (u32 im = 0; im < ms[itr].nMates; im++, ii++)
                mateBAM(dry, tr[itr], ms[itr], im, 1, 0, t, in, tr[itr].primaryFlag != 0, ma[itr], &info[ii], 0, 0);
    }
    u64 start = w.n;
    int ii = 0;
    for (int itr = 0; itr < 2; itr++) {
        for (u32 im = 0; im < ms[itr].nMates; im++, ii++) {
            int tagI = -1;
            if (ii == bamIrepr) tagI = bamIsuppl;
            else if (ii == bamIsuppl) tagI = bamIrepr;
            u8 sa[640];
            u32 saLen = 0;
            if (tagI >= 0) {
                Writer sw;
                sw.p = sa;
                sw.n = 0;
                const RecInfo& r = info[tagI];
                w_lit(sw, "SAZ");
                w_chr(sw, in, r.chr);
                sw.b(',');
                w_dec(sw, (u64)r.pos + 1);
                sw.b(',');
                sw.b((r.flag & 0x10) == 0 ? '+' : '-');
                sw.b(',');
                const char ops[9] = {'M', 'I', 'D', 'N', 'S', 'H', 'P', '=', 'X'};
                for (u32 i = 0; i < r.cig.n; i++) {
                    w_dec(sw, r.cig.op[i] >> 4);
                    sw.b(ops[r.cig.op[i] & 15]);
                }
                sw.b(',');
                w_dec(sw, r.mapq);
                sw.b(',');
                w_dec(sw, r.nm);
                sw.b(';');
                sw.b(0);
                saLen = (u32)sw.n;
            }
            u64 rec0 = w.n;
            mateBAM(w, tr[itr], ms[itr], im, 1, 0, t, in, tr[itr].primaryFlag != 0, ma[itr], 0, sa, saLen);
            if (keys) {
                keys[3 * ii] = ((u64)tr[itr].Chr << 32) |
                               (u32)(tr[itr].exG[ms[itr].ex1[im]] - gen.chrStart[tr[itr].Chr]);
                keys[3 * ii + 1] = iReadAll << 32;
                keys[3 * ii + 2] = rec0;
            }
        }
    }
    nrec = (u32)bamN;
    return w.n - start;
}

#define JOB_CHIM 0xFFFFFFFDu  // the chimeric records of a read (--chimOutType WithinBAM)
#define JOB_HALF 0xFFFFFFFEu   // the unmapped mate of a pair with one mate mapped (unmapType 4)
#define JOB_UNMAPPED 0xFFFFFFFFu  // an unmapped read (unmapType 0..3)

// --outSAMfilter (outputAlignments): 1 KeepOnlyAddedReferences: no record for a read with an alignment on a
// chromosome of the genome; 2 KeepAllAddedReferences: the alignments on the chromosomes added at the mapping step
// only (the first of them primary). The alignment output m-th (-1: none).
__device__ int sam_filter_pick(const ReadRes& r, const u64* slotptr, u32 m) {
    if (par.outSAMfilter == 0) return (int)m;
    u32 c = 0;
    for (u32 j = 0; j < r.nTr; j++) {
        u32 chr = ((const Tr*)slotptr[r.mult[j].job])[r.mult[j].slot].Chr;
        if (par.outSAMfilter == 1 && chr < gen.insertChrFirst) return -1;
        if (par.outSAMfilter == 2 && chr >= gen.insertChrFirst) {
            if (c == m) return (int)j;
            ++c;
        }
    }
    return par.outSAMfilter == 1 ? (int)m : -1;
}

// One job per alignment to write: (read t, index in its mult list). out_off: where the records go (size pass:
// null out, sizes written to out_len).
// One job per alignment to write: (read t, index in its mult list, or JOB_HALF / JOB_UNMAPPED). Size pass when
// out is null (bytes to out_len, records to out_nrec); then the write pass at out_off, with per record the keys of
// STAR's coordinate sort when keys is not null: (refID << 32 | pos), (iRead << 32 | iTr << 8 | first exon's mate) or
// iRead for unmapped records, and the record's offset in out.
// unmapped: 0 None, 1 Within, 2 Within KeepPairs; sorted: the jobs are for the sorted BAM (STAR writes the unmapped
// mate of KeepPairs to the unsorted BAM only, and the unmapped mate of a half-mapped pair to the sorted one always),
// 2 when the unsorted BAM is written too
// The records of rows k: bam_records all but the chimeric ones of WithinBAM, bam_records_chim those only (its
// local memory, which CUDA reserves for every thread the GPU holds, is needed with WithinBAM only)
template <bool CHIM>
__device__ __forceinline__ void bam_records_impl(const u32* recs, int n, const ReadRes* res, const u64* slotptr,
                                       const u32* rlen0, const u32* rlen1, const u8* names,
                                       const long long* name_off, const int* name_len, const u8* seqs,
                                       const u8* quals, const long long* offsets, const int* lengths, int paired,
                                       u8* out, const u64* out_off, u64* out_len, u32* out_nrec,
                                       const u64* rec_off, u64* keys, const u8* R0, const u8* R2, const u64* roff,
                                       const u8* rgs, const u32* rg_off, const u32* rg_len, const u32* fidx,
                                       const int* filt, int unmapped, int sorted, u64 first_read,
                                       const u64* read_ids, int sam, const u8* chrn, const u32* chrn_off,
                                       const u32* chrn_len, const u32* chim_idx, const ChimRec* chim_recs,
                                       const u8* xb, const long long* xb_off, const int* xb_len, const u8* xt,
                                       const long long* xt_off, const int* xt_len, const int* wasp,
                                       const int* wasp_chim, const u32* clip5) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    BamIn in = {};
    in.names = names; in.name_off = name_off; in.name_len = name_len; in.seqs = seqs; in.quals = quals;
    in.offsets = offsets; in.lengths = lengths; in.paired = paired;
    in.R0 = R0; in.R2 = R2; in.roff = roff; in.filt = filt;
    in.chrn = chrn; in.chrn_off = chrn_off; in.chrn_len = chrn_len;
    in.xb = xb; in.xb_off = xb_off; in.xb_len = xb_len; in.xt = xt; in.xt_off = xt_off; in.xt_len = xt_len;
    in.wasp = wasp;
    in.clip5 = clip5;
    u32 t = recs[2 * k];
    u32 f = fidx[t];
    in.rg = rgs + rg_off[f];
    in.rg_len_r = (int)rg_len[f];
    u32 m = recs[2 * k + 1];
    if ((m == JOB_CHIM) != CHIM) return;  // (the chimeric records: bam_records_chim)
    const ReadRes& r = res[t];
    u64 readLength[2] = {rlen0[t], rlen1[t]};
    u64 iReadAll = read_ids ? read_ids[t] : first_read + t;
    Writer w;
    w.p = out ? out + out_off[k] : 0;
    w.n = 0;
    u32 nrec = 0, nrec2 = 0;
    u64* kk = (keys && out) ? keys + 3 * rec_off[k] : 0;
    const Tr* best = r.best.job == 0xFFFFFFFFu ? 0 : &((const Tr*)slotptr[r.best.job])[r.best.slot];
    if (sam) {  // Aligned.out.sam: the records of the unsorted BAM, as text
        bool mm[2] = {false, false};
        if (m == JOB_UNMAPPED) {
            unmappedSAM(w, best, r.unmapType, mm, t, in, false, false, nrec);
        } else if (m == JOB_HALF) {
            mm[best->exFrag[0]] = true;
            mm[best->exFrag[best->nExons - 1]] = true;
            if (!(mm[0] && mm[1]) && sam_filter_pick(r, slotptr, 0) >= 0) unmappedSAM(w, best, 4, mm, t, in, false,
                                                                                         false, nrec);
        } else if (sam_filter_pick(r, slotptr, m) >= 0) {
            u32 j = (u32)sam_filter_pick(r, slotptr, m);
            const Tr& tr = ((const Tr*)slotptr[r.mult[j].job])[r.mult[j].slot];
            bool primary = par.outSAMfilter == 2 ? m == 0
                : (r.nTr == 1) || (m == r.primary) || (par.primaryAllBest && tr.maxScore == r.maxScore);
            mm[tr.exFrag[0]] = true;
            mm[tr.exFrag[tr.nExons - 1]] = true;
            alignSAM(w, tr, r.nTr, m, t, in, readLength, primary, nrec);
            if (unmapped == 2 && paired && !(mm[0] && mm[1])) unmappedSAM(w, &tr, 4, mm, t, in, primary, true, nrec2);
        }
        if (out_len) out_len[k] = w.n;
        if (out_nrec) out_nrec[k] = nrec + nrec2;
        return;
    }
    if (m == JOB_CHIM) {
        if constexpr (CHIM) {
            in.wasp = wasp_chim;  // (written before waspMap: the waspType of the read before)
            chimBAM(w, chim_recs[chim_idx[t]], t, in, readLength, kk, nrec, iReadAll);
        }
    } else if (m == JOB_UNMAPPED) {
        bool mm[2] = {false, false};
        unmappedBAM(w, best, r.unmapType, mm, t, in, false, false, kk, nrec, iReadAll);
    } else if (m == JOB_HALF) {
        bool mm[2] = {false, false};
        mm[best->exFrag[0]] = true;
        mm[best->exFrag[best->nExons - 1]] = true;
        if (!(mm[0] && mm[1]) && sam_filter_pick(r, slotptr, 0) >= 0)
            unmappedBAM(w, best, 4, mm, t, in, false, false, kk, nrec, iReadAll);
    } else if (sam_filter_pick(r, slotptr, m) >= 0) {
        u32 j = (u32)sam_filter_pick(r, slotptr, m);
        const Tr& tr = ((const Tr*)slotptr[r.mult[j].job])[r.mult[j].slot];
        bool primary = par.outSAMfilter == 2 ? m == 0
            : (r.nTr == 1) || (m == r.primary) || (par.primaryAllBest && tr.maxScore == r.maxScore);
        bool mm[2] = {false, false};
        mm[tr.exFrag[0]] = true;
        mm[tr.exFrag[tr.nExons - 1]] = true;
        if (sorted == 2 && unmapped == 2 && paired && !(mm[0] && mm[1])) {
            // STAR writing both BAMs with KeepPairs: the KeepPairs record of the unsorted BAM overwrites the buffer
            // before it goes to the sorted BAM, with the key of the alignment
            unmappedBAM(w, &tr, 4, mm, t, in, primary, true, kk, nrec, iReadAll);
            if (kk) kk[1] = (iReadAll << 32) | ((u64)m << 8) | tr.exFrag[0];
        } else {
            alignBAM(w, tr, r.nTr, m, t, in, readLength, primary, kk, nrec, iReadAll);
        }
        if (unmapped == 2 && paired && !sorted) {
            if (!(mm[0] && mm[1])) unmappedBAM(w, &tr, 4, mm, t, in, primary, true, kk ? kk + 3 * nrec : 0, nrec2,
                                               iReadAll);
        }
    }
    if (kk)
        for (u32 i = 0; i < nrec + nrec2; i++) kk[3 * i + 2] += out_off[k];
    if (out_len) out_len[k] = w.n;
    if (out_nrec) out_nrec[k] = nrec + nrec2;
}

extern "C" __global__ void bam_records(const u32* recs, int n, const ReadRes* res, const u64* slotptr,
                                       const u32* rlen0, const u32* rlen1, const u8* names,
                                       const long long* name_off, const int* name_len, const u8* seqs,
                                       const u8* quals, const long long* offsets, const int* lengths, int paired,
                                       u8* out, const u64* out_off, u64* out_len, u32* out_nrec,
                                       const u64* rec_off, u64* keys, const u8* R0, const u8* R2, const u64* roff,
                                       const u8* rgs, const u32* rg_off, const u32* rg_len, const u32* fidx,
                                       const int* filt, int unmapped, int sorted, u64 first_read,
                                       const u64* read_ids, int sam, const u8* chrn, const u32* chrn_off,
                                       const u32* chrn_len, const u32* chim_idx, const ChimRec* chim_recs,
                                       const u8* xb, const long long* xb_off, const int* xb_len, const u8* xt,
                                       const long long* xt_off, const int* xt_len, const int* wasp,
                                       const int* wasp_chim, const u32* clip5) {
    bam_records_impl<false>(recs, n, res, slotptr, rlen0, rlen1, names, name_off, name_len, seqs, quals, offsets, lengths, paired, out, out_off, out_len, out_nrec, rec_off, keys, R0, R2, roff, rgs, rg_off, rg_len, fidx, filt, unmapped, sorted, first_read, read_ids, sam, chrn, chrn_off, chrn_len, chim_idx, chim_recs, xb, xb_off, xb_len, xt, xt_off, xt_len, wasp, wasp_chim, clip5);
}

extern "C" __global__ void bam_records_chim(const u32* recs, int n, const ReadRes* res, const u64* slotptr,
                                       const u32* rlen0, const u32* rlen1, const u8* names,
                                       const long long* name_off, const int* name_len, const u8* seqs,
                                       const u8* quals, const long long* offsets, const int* lengths, int paired,
                                       u8* out, const u64* out_off, u64* out_len, u32* out_nrec,
                                       const u64* rec_off, u64* keys, const u8* R0, const u8* R2, const u64* roff,
                                       const u8* rgs, const u32* rg_off, const u32* rg_len, const u32* fidx,
                                       const int* filt, int unmapped, int sorted, u64 first_read,
                                       const u64* read_ids, int sam, const u8* chrn, const u32* chrn_off,
                                       const u32* chrn_len, const u32* chim_idx, const ChimRec* chim_recs,
                                       const u8* xb, const long long* xb_off, const int* xb_len, const u8* xt,
                                       const long long* xt_off, const int* xt_len, const int* wasp,
                                       const int* wasp_chim, const u32* clip5) {
    bam_records_impl<true>(recs, n, res, slotptr, rlen0, rlen1, names, name_off, name_len, seqs, quals, offsets, lengths, paired, out, out_off, out_len, out_nrec, rec_off, keys, R0, R2, roff, rgs, rg_off, rg_len, fidx, filt, unmapped, sorted, first_read, read_ids, sam, chrn, chrn_off, chrn_len, chim_idx, chim_recs, xb, xb_off, xb_len, xt, xt_off, xt_len, wasp, wasp_chim, clip5);
}


// --outReadsUnmapped Fastx: the reads that are not mapped (unmapType >= 0, and pairs with one mate unmapped) as
// STAR writes them in Unmapped.out.mate1/2. which: the mate (0, 1), or 2 for the barcode read of STARsolo (in mate2).
// Size pass when out is null.
extern "C" __global__ void unmapped_fastx(int n, const ReadRes* res, const u64* slotptr, int paired, int which,
                                          const u8* names, const long long* name_off, const int* name_len,
                                          const u8* seqs, const u8* quals, const long long* offsets,
                                          const int* lengths, const int* filt, const u8* bseqs, const u8* bquals,
                                          const long long* boffsets, const int* blengths, int solo,
                                          const u8* xt, const long long* xt_off, const int* xt_len, u8* out,
                                          const u64* out_off, u64* out_len) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const ReadRes& r = res[t];
    bool mm[2] = {false, false};
    bool unm = r.unmapType >= 0;
    if (r.unmapType == -1 && paired) {
        const Tr& b = ((const Tr*)slotptr[r.best.job])[r.best.slot];
        mm[b.exFrag[0]] = true;
        mm[b.exFrag[b.nExons - 1]] = true;
        unm = !(mm[0] && mm[1]);
    }
    Writer w;
    w.p = out ? out + out_off[t] : 0;
    w.n = 0;
    if (unm) {
        u32 row0 = paired ? 2 * t : t;
        const u8* nm = names + name_off[row0];
        w.b('@');
        for (int i = 0; i < name_len[row0]; i++) w.b(nm[i]);
        if (which == 2) {  // the barcode read: name, sequence, +, qualities
            w.b('\n');
            const u8* s = bseqs + boffsets[t];
            const u8* q = bquals + boffsets[t];
            for (int i = 0; i < blengths[t]; i++) w.b(s[i]);
            w.b('\n'); w.b('+'); w.b('\n');
            for (int i = 0; i < blengths[t]; i++) w.b(q[i]);
            w.b('\n');
        } else {
            w.b(' ');
            w.b('0' + which);
            w.b(':');
            w.b(filt[row0] ? 'Y' : 'N');
            w.b(':');
            w.b(' ');
            if (solo) {  // readNameExtra: the barcode read's sequence and qualities
                const u8* s = bseqs + boffsets[t];
                const u8* q = bquals + boffsets[t];
                for (int i = 0; i < blengths[t]; i++) w.b(s[i]);
                w.b(' ');
                for (int i = 0; i < blengths[t]; i++) w.b(q[i]);
            }
            if (xt) {  // readNameExtra of SAM input: the record's attributes
                u32 rw = paired ? 2 * t + which : t;
                for (int i = 0; i < xt_len[rw]; i++) w.b(xt[xt_off[rw] + i]);
            }
            if (paired) {
                w.b(' ');
                w.b(mm[0] ? '1' : '0');
                w.b(mm[1] ? '1' : '0');
            }
            w.b('\n');
            u32 row = paired ? 2 * t + which : t;
            const u8* s = seqs + offsets[row];
            const u8* q = quals + offsets[row];
            for (int i = 0; i < lengths[row]; i++) w.b(s[i]);
            w.b('\n'); w.b('+'); w.b('\n');
            for (int i = 0; i < lengths[row]; i++) w.b(q[i]);
            w.b('\n');
        }
    }
    if (out_len) out_len[t] = w.n;
}

// Chimeric.out.junction (chimericDetectionOldOutput, Junctions): one line per ChimRec, with outputTranscriptCIGARp
__device__ void w_cigar_p(Writer& w, const Tr& tr, u64 loLeft, u64 loPair) {
    u64 trimL = tr.exR[0] - (tr.exR[0] < loLeft ? 0 : loLeft + 1);
    if (trimL > 0) { w_dec(w, trimL); w.b('S'); }
    for (u32 ii = 0; ii < tr.nExons; ii++) {
        if (ii > 0) {
            u64 end = tr.exG[ii - 1] + tr.exL[ii - 1];
            if (tr.exG[ii] >= end) {
                u64 gapG = tr.exG[ii] - end;
                if (tr.canonSJ[ii - 1] == -3) {
                    u64 s1 = loLeft - ((u64)tr.exR[ii - 1] + tr.exL[ii - 1]);
                    u64 s2 = tr.exR[ii] - (loLeft + 1);
                    if (s1 > 0) { w_dec(w, s1); w.b('S'); }
                    w_dec(w, gapG); w.b('p');
                    if (s2 > 0) { w_dec(w, s2); w.b('S'); }
                } else {
                    u64 gapR = (u64)tr.exR[ii] - tr.exR[ii - 1] - tr.exL[ii - 1];
                    if (gapR > 0) { w_dec(w, gapR); w.b('I'); }
                    if (tr.canonSJ[ii - 1] >= 0 || tr.sjAnnot[ii - 1] == 1) { w_dec(w, gapG); w.b('N'); }
                    else if (gapG > 0) { w_dec(w, gapG); w.b('D'); }
                }
            } else {
                w.b('-'); w_dec(w, end - tr.exG[ii]); w.b('p');
            }
        }
        w_dec(w, tr.exL[ii]); w.b('M');
    }
    u32 last = tr.nExons - 1;
    u64 trimR = (tr.exR[last] < loLeft ? loLeft : loPair) - tr.exR[last] - tr.exL[last];
    if (trimR > 0) { w_dec(w, trimR); w.b('S'); }
}

extern "C" __global__ void chim_junctions(int n, const ChimRec* recs, int paired, const u8* names,
                                          const long long* name_off, const int* name_len, const int* lengths,
                                          const u8* chrn, const u32* chrn_off, const u32* chrn_len, const u8* rgs,
                                          const u32* rg_off, const u32* rg_len, const u32* fidx, int with_rg,
                                          u8* out, const u64* out_off, u64* out_len) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const ChimRec& c = recs[k];
    u32 t = c.read;
    Writer w;
    w.p = out ? out + out_off[k] : 0;
    w.n = 0;
    BamIn in = {};
    in.chrn = chrn; in.chrn_off = chrn_off; in.chrn_len = chrn_len;
    u32 r0 = paired ? 2 * t : t;
    u64 lo[2] = {(u64)lengths[r0], paired ? (u64)lengths[r0 + 1] : 0};
    u64 loPair = paired ? lo[0] + lo[1] + 1 : lo[0];
    const Tr& t0 = c.tr[0];
    const Tr& t1 = c.tr[1];
    w_chr(w, in, t0.Chr); w.b('\t');
    w_dec(w, c.chimJ0 - gen.chrStart[t0.Chr] + 1); w.b('\t'); w.b(t0.Str == 0 ? '+' : '-'); w.b('\t');
    w_chr(w, in, t1.Chr); w.b('\t');
    w_dec(w, c.chimJ1 - gen.chrStart[t1.Chr] + 1); w.b('\t'); w.b(t1.Str == 0 ? '+' : '-'); w.b('\t');
    w_int(w, c.chimMotif); w.b('\t');
    w_dec(w, c.chimRepeat0); w.b('\t');
    w_dec(w, c.chimRepeat1); w.b('\t');
    const u8* nm = names + name_off[r0];
    for (int i = 0; i < name_len[r0]; i++) w.b(nm[i]);
    w.b('\t');
    w_dec(w, t0.exG[0] - gen.chrStart[t0.Chr] + 1); w.b('\t');
    w_cigar_p(w, t0, lo[paired ? t0.Str : 0], loPair); w.b('\t');
    w_dec(w, t1.exG[0] - gen.chrStart[t1.Chr] + 1); w.b('\t');
    w_cigar_p(w, t1, lo[paired ? t1.Str : 0], loPair);
    if (with_rg) {
        w.b('\t');
        u32 f = fidx[t];
        for (u32 i = 0; i < rg_len[f]; i++) w.b(rgs[rg_off[f] + i]);
    }
    w.b('\n');
    if (out_len) out_len[k] = w.n;
}

// Chimeric.out.sam (SeparateSAMold): outputTranscriptSAM of the two chimeric parts, NH 2, with the mate of pairs in
// the other part. One thread per ChimRec; size pass when out is null.
extern "C" __global__ void chim_sam(int n, const ChimRec* recs, const u32* rlen0, const u32* rlen1, const u8* names,
                                    const long long* name_off, const int* name_len, const u8* seqs, const u8* quals,
                                    const long long* offsets, const int* lengths, int paired, const u8* R0,
                                    const u8* R2, const u64* roff, const u8* rgs, const u32* rg_off,
                                    const u32* rg_len, const u32* fidx, const int* filt, const u8* chrn,
                                    const u32* chrn_off, const u32* chrn_len, const u8* xt,
                                    const long long* xt_off, const int* xt_len, u8* out, const u64* out_off,
                                    u64* out_len) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const ChimRec& c = recs[k];
    u32 t = c.read;
    BamIn in = {};
    in.names = names; in.name_off = name_off; in.name_len = name_len; in.seqs = seqs; in.quals = quals;
    in.offsets = offsets; in.lengths = lengths; in.paired = paired;
    in.R0 = R0; in.R2 = R2; in.roff = roff; in.filt = filt;
    in.chrn = chrn; in.chrn_off = chrn_off; in.chrn_len = chrn_len;
    in.xt = xt; in.xt_off = xt_off; in.xt_len = xt_len;
    u32 f = fidx[t];
    in.rg = rgs + rg_off[f];
    in.rg_len_r = (int)rg_len[f];
    u64 readLength[2] = {rlen0[t], rlen1[t]};
    Writer w;
    w.p = out ? out + out_off[k] : 0;
    w.n = 0;
    Tr tr[2];
    int chimRepresent, chimType;
    chim_prepare(c, t, in, tr, chimRepresent, chimType);
    for (u32 iTr = 0; iTr < 2; iTr++) {
        u32 nrec;
        const Tr& o = tr[1 - iTr];
        if (paired) {
            u32 iex = 0;
            if (o.exFrag[0] != o.exFrag[o.nExons - 1])
                for (; iex < o.nExons; iex++)
                    if (o.exFrag[iex] != tr[iTr].exFrag[0]) break;
            alignSAM(w, tr[iTr], 2, iTr, t, in, readLength, tr[iTr].primaryFlag != 0, nrec, o.Chr, o.exG[iex],
                     o.Str != o.exFrag[iex] ? 1 : 0);
        } else {
            alignSAM(w, tr[iTr], 2, iTr, t, in, readLength, tr[iTr].primaryFlag != 0, nrec, 0xFFFFFFFFu, 0, -1);
        }
    }
    if (out_len) out_len[k] = w.n;
}

// Chimeric.out.junction of chimericDetectionMult (ChimericAlign::chimericJunctionOutput): 20 columns
extern "C" __global__ void chim_mult_junctions(int n, const ChimMRec* recs, int paired, const u8* names,
                                               const long long* name_off, const int* name_len, const int* lengths,
                                               const u32* rlen0, const u32* rlen1, const u8* chrn,
                                               const u32* chrn_off, const u32* chrn_len, const u8* rgs,
                                               const u32* rg_off, const u32* rg_len, const u32* fidx, int with_rg,
                                               u8* out, const u64* out_off, u64* out_len) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const ChimMRec& c = recs[k];
    u32 t = c.read;
    Writer w;
    w.p = out ? out + out_off[k] : 0;
    w.n = 0;
    BamIn in = {};
    in.chrn = chrn; in.chrn_off = chrn_off; in.chrn_len = chrn_len;
    u32 r0 = paired ? 2 * t : t;
    u64 lo[2] = {(u64)lengths[r0], paired ? (u64)lengths[r0 + 1] : 0};
    u64 loPair = paired ? lo[0] + lo[1] + 1 : lo[0];
    bool pm = c.mergedL > 0;  // the merged mates (readNmates 1, their length)
    if (pm) {
        lo[0] = c.mergedL;
        lo[1] = 0;
        loPair = lo[0];
    }
    const Tr& t0 = c.a1;
    const Tr& t1 = c.a2;
    w_chr(w, in, t0.Chr); w.b('\t');
    w_dec(w, c.chimJ1 - gen.chrStart[t0.Chr] + 1); w.b('\t'); w.b(t0.Str == 0 ? '+' : '-'); w.b('\t');
    w_chr(w, in, t1.Chr); w.b('\t');
    w_dec(w, c.chimJ2 - gen.chrStart[t1.Chr] + 1); w.b('\t'); w.b(t1.Str == 0 ? '+' : '-'); w.b('\t');
    w_int(w, c.chimMotif); w.b('\t');
    w_dec(w, c.chimRepeat1); w.b('\t');
    w_dec(w, c.chimRepeat2); w.b('\t');
    const u8* nm = names + name_off[r0];
    for (int i = 0; i < name_len[r0]; i++) w.b(nm[i]);
    w.b('\t');
    w_dec(w, t0.exG[0] - gen.chrStart[t0.Chr] + 1); w.b('\t');
    w_cigar_p(w, t0, lo[paired && !pm ? t0.Str : 0], loPair); w.b('\t');
    w_dec(w, t1.exG[0] - gen.chrStart[t1.Chr] + 1); w.b('\t');
    w_cigar_p(w, t1, lo[paired && !pm ? t1.Str : 0], loPair); w.b('\t');
    w_dec(w, c.chimN); w.b('\t');
    w_dec(w, pm ? (u64)c.mergedL : (u64)rlen0[t] + rlen1[t]); w.b('\t');
    w_int(w, c.maxNonChim); w.b('\t');
    w_int(w, c.chimScore); w.b('\t');
    w_int(w, c.chimScoreBest); w.b('\t');
    w.b(pm ? '1' : '0');  // PEmerged_flag
    if (with_rg) {
        w.b('\t');
        u32 f = fidx[t];
        for (u32 i = 0; i < rg_len[f]; i++) w.b(rgs[rg_off[f] + i]);
    }
    w.b('\n');
    if (out_len) out_len[k] = w.n;
}
