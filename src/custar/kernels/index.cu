// --runMode genomeGenerate: the suffix array of the genome and its reverse complement (Genome::genomeGenerate of
// STAR 2.7.2a) and its SAindex (genomeSAindex). The suffixes are compared base by base (A C G T N, then the spacer 5
// between chromosomes); two suffixes equal up to a spacer they share are ordered by their position.

// The key of k <= 21 characters from s, 3 bits each (the first ones in the high bits); the characters after a spacer
// (5) count as 0, and lim: the characters from there on too (--genomeSuffixLengthMax). hit5: a spacer (or lim) was
// reached
__device__ __forceinline__ u64 gg_key(const u8* s, int k, u64 lim, bool& hit5) {
    u64 key = 0;
    hit5 = false;
    for (int i = 0; i < k; i++) {
        u64 c = s[i];
        if (hit5 || (u64)i >= lim) {
            if (!hit5) hit5 = true;
            c = 0;
        } else if (c == 5) {
            hit5 = true;
        }
        key = (key << 3) | c;
    }
    return key;
}

// The positions of the suffix array: p in [0, N2) with (N2 - 1 - p) % D == 0 and a base at p. mode 0: count their
// 8-character buckets; mode 1: collect those in buckets [b0, b1)
extern "C" __global__ void gg_scan(const u8* G2, u64 N2, u64 D, int mode, u64 b0, u64 b1, u64 lim,
                                   unsigned long long* bins, unsigned long long* counter, u64* out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 n = (N2 + D - 1) / D;
    if (i >= n) return;
    u64 p = N2 - 1 - i * D;
    if (G2[p] > 3) return;
    bool h;
    u64 b = gg_key(G2 + p, 8, lim, h);
    if (mode == 0) {
        atomicAdd(&bins[b], 1ULL);
    } else if (b >= b0 && b < b1) {
        out[atomicAdd(counter, 1ULL)] = p;
    }
}

// keys[j] = the 21 characters from pos[j] + off (counted from the start of the suffix for lim); fin[j]: a spacer (or
// the length limit) is in them
extern "C" __global__ void gg_keys(const u8* G2, const u64* pos, u64 n, u64 off, u64 lim, u64* keys, u8* fin) {
    u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    bool h;
    keys[j] = gg_key(G2 + pos[j] + off, 21, lim > off ? lim - off : 0, h);
    fin[j] = h ? 1 : 0;
}

// The packed SA (PackedArray::writePacked of wordLength-bit words): entries [i0, i0 + n), values p < N as they are,
// the others (p - N) | strand bit, OR-ed into out (zeroed) whose byte 0 is the byte of entry i0's first bit
extern "C" __global__ void gg_pack(const u64* pos, u64 n, u64 N, u64 strandBit, u64 wl, u64 bit0, u8* out) {
    u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    u64 p = pos[j];
    u64 v = p < N ? p : ((p - N) | (1ULL << strandBit));
    u64 b = bit0 + j * wl;
    u64 B = b >> 3, S = b & 7;
    // the word spans at most 9 bytes (wl <= 56): OR byte by byte
    unsigned long long x = (unsigned long long)v << S;
    u64 nb = (S + wl + 7) / 8;
    for (u64 k = 0; k < nb && k < 8; k++) {
        u8 byte = (u8)(x >> (8 * k));
        if (byte) atomicOr((unsigned int*)(out + ((B + k) & ~3ULL)), (unsigned int)byte << (8 * ((B + k) & 3)));
    }
    if (nb > 8) {
        u8 byte = (u8)(v >> (64 - S));
        if (byte) atomicOr((unsigned int*)(out + ((B + 8) & ~3ULL)), (unsigned int)byte << (8 * ((B + 8) & 3)));
    }
}

// funCalcSAiFromSA on the doubled genome: the Nb-base prefix of each suffix (2 bits per base), cut at the first
// non-base (iL4, -1 when none)
extern "C" __global__ void gg_sai_ind(const u8* G2, const u64* pos, u64 n, int Nb, u32* ind, signed char* iL4) {
    u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const u8* s = G2 + pos[j];
    u32 v = 0;
    int l4 = -1;
    for (int i = 0; i < Nb; i++) {
        u8 c = s[i];
        if (c > 3) {
            l4 = i;
            v <<= 2 * (Nb - i);
            break;
        }
        v = (v << 2) | c;
    }
    ind[j] = v;
    iL4[j] = (signed char)l4;
}

// The packed SAi: entries [0, n) of wordLength wl, into out (zeroed)
extern "C" __global__ void gg_pack_plain(const u64* val, u64 n, u64 wl, u8* out) {
    u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    u64 v = val[j];
    u64 b = j * wl;
    u64 B = b >> 3, S = b & 7;
    unsigned long long x = (unsigned long long)v << S;
    u64 nb = (S + wl + 7) / 8;
    for (u64 k = 0; k < nb && k < 8; k++) {
        u8 byte = (u8)(x >> (8 * k));
        if (byte) atomicOr((unsigned int*)(out + ((B + k) & ~3ULL)), (unsigned int)byte << (8 * ((B + k) & 3)));
    }
    if (nb > 8) {
        u8 byte = (u8)(v >> (64 - S));
        if (byte) atomicOr((unsigned int*)(out + ((B + 8) & ~3ULL)), (unsigned int)byte << (8 * ((B + 8) & 3)));
    }
}

// Prefix doubling (Larsson-Sadakane) over every suffix that starts with a base or N (the spacers excluded).
// mode 0: count the 8-character buckets of those suffixes; mode 1: collect those in buckets [b0, b1)
extern "C" __global__ void gg_scan_all(const u8* G2, u64 N2, int mode, u64 b0, u64 b1,
                                       unsigned long long* bins, unsigned long long* counter, u64* out) {
    u64 p = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N2) return;
    if (G2[p] == 5) return;
    bool h;
    u64 b = gg_key(G2 + p, 8, (u64)1 << 62, h);
    if (mode == 0) {
        atomicAdd(&bins[b], 1ULL);
    } else if (b >= b0 && b < b1) {
        out[atomicAdd(counter, 1ULL)] = p;
    }
}

// rank[p[j]] = val[j]
extern "C" __global__ void gg_rank_set(const u64* p, const u64* val, u64 n, u64* rank) {
    u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    rank[p[j]] = val[j];
}

// The spacers' ranks: above every suffix (M of them), in the order of their positions
extern "C" __global__ void gg_rank_spacers(const u8* G2, u64 N2, u64 M, u64* rank) {
    u64 q = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= N2) return;
    if (G2[q] == 5) rank[q] = M + q;
}

// key[j] = the rank of the suffix h after p[j] (beyond the doubled genome: spacers)
extern "C" __global__ void gg_rank_at(const u64* rank, const u64* p, u64 n, u64 h, u64 N2, u64 M, u64* key) {
    u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    u64 q = p[j] + h;
    key[j] = q >= N2 ? M + q : rank[q];
}

// The 2-bit genome (custar.genome, --genomePacked): words of 16 bases from the bytes b[0, n) (codes above 3 as their
// low bits: the runs of those decide)
extern "C" __global__ void gpack_words(const u8* b, u64 n, u32* words) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 16 >= n) return;
    u32 v = 0;
    for (int k = 0; k < 16; k++) {
        u64 p = i * 16 + k;
        if (p < n) v |= (u32)(b[p] & 3) << (2 * k);
    }
    words[i] = v;
}

// out[j] = the genome at pos[j] (positions may be outside it: the spacing char)
extern "C" __global__ void gpack_gather(const u32* words, const u64* bits, const u64* rs, const u64* re, const u8* rc,
                                        u64 nr, u64 n, const i64* pos, u64 m, u8* out) {
    u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    PackedG q = {words, bits, rs, re, rc, nr, n};
    out[j] = packed_base(q, pos[j]);
}

// out[p] = the genome at p0 + p, p < m
extern "C" __global__ void gpack_unpack(const u32* words, const u64* bits, const u64* rs, const u64* re, const u8* rc,
                                        u64 nr, u64 n, i64 p0, u64 m, u8* out) {
    u64 p = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= m) return;
    PackedG q = {words, bits, rs, re, rc, nr, n};
    out[p] = packed_base(q, p0 + (i64)p);
}
