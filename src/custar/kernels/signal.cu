// Signal output (--outWigType): signalFromBAM of STAR 2.7.2a. The records of a sorted BAM file, their coverage
// summed per position in record order, and the bedGraph / wiggle lines with glibc's number formatting.

// Per record (rec_off: its offset in the BAM bytes): tid, NH (1 when absent, 0 to skip the record), and the number
// of signal contributions of the record (wtype: 0 full, 1 read1_5p, 2 read2)
extern "C" __global__ void sig_records(int n, const u8* bam, const u64* rec_off, int wtype, int* tid, u32* nh,
                                       u32* ncontrib, u32* nh_raw) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const u8* b = bam + rec_off[r];
    auto rd32 = [&](u64 o) -> u32 { return (u32)b[o] | ((u32)b[o + 1] << 8) | ((u32)b[o + 2] << 16) | ((u32)b[o + 3] << 24); };
    u32 bs = rd32(0);
    int t = (int)rd32(4);
    u32 lname = b[12];
    u32 fl = rd32(16);
    u32 flag = fl >> 16, ncig = fl & 0xFFFF;
    u32 lseq = rd32(20);
    u64 aux = 36 + lname + 4 * (u64)ncig + (lseq + 1) / 2 + lseq;
    u64 end = 4 + (u64)bs;
    u32 NH = 0xFFFFFFFFu;  // absent
    while (aux + 3 <= end) {
        u8 t0 = b[aux], t1 = b[aux + 1], ty = b[aux + 2];
        u64 v = aux + 3;
        u64 len = 0;
        i64 iv = 0;
        bool isint = true;
        switch (ty) {
            case 'A': case 'c': case 'C': len = 1; iv = ty == 'c' ? (i64)(signed char)b[v] : (i64)b[v]; isint = ty != 'A'; break;
            case 's': case 'S': len = 2; { u32 x = (u32)b[v] | ((u32)b[v + 1] << 8); iv = ty == 's' ? (i64)(short)x : (i64)x; } break;
            case 'i': case 'I': case 'f': len = 4; { u32 x = rd32(v); iv = ty == 'i' ? (i64)(int)x : (i64)x; isint = ty != 'f'; } break;
            case 'Z': case 'H': isint = false; while (v + len < end && b[v + len]) len++; len++; break;
            case 'B': {
                isint = false;
                u8 st = b[v];
                u32 cnt = rd32(v + 1);
                u32 sz = (st == 'c' || st == 'C') ? 1 : (st == 's' || st == 'S') ? 2 : 4;
                len = 5 + (u64)cnt * sz;
                break;
            }
            default: isint = false; len = end; break;
        }
        if (t0 == 'N' && t1 == 'H' && isint) {
            NH = (u32)iv;
            break;
        }
        aux = v + len;
    }
    nh_raw[r] = NH;  // for the normalisation (records with an NH tag only)
    u32 aNH = NH == 0xFFFFFFFFu ? 1 : NH;
    if (flag & 0x400) aNH = 0;  // duplicates are not counted
    tid[r] = t;
    nh[r] = aNH;
    u32 c = 0;
    if (aNH > 0 && t >= 0) {
        if (wtype == 1) {
            c = (flag & 0x80) ? 0 : 1;
        } else {
            const u8* cg = b + 36 + lname;
            for (u32 i = 0; i < ncig; i++) {
                u32 op = rd32(36 + lname + 4 * (u64)i);
                (void)cg;
                if ((op & 15) == 0 && (wtype == 0 || (wtype == 2 && (flag & 0x80)))) c += op >> 4;
            }
        }
    }
    ncontrib[r] = c;
}

// The contributions of records [r0, r1): key (position * 2 + strand) per contribution, in record order
extern "C" __global__ void sig_contrib(int r0, int r1, const u8* bam, const u64* rec_off, const u32* nh,
                                       const u64* coff, int wtype, int stranded, u64* key, u32* cnh) {
    int r = r0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= r1) return;
    if (nh[r] == 0) return;
    const u8* b = bam + rec_off[r];
    auto rd32 = [&](u64 o) -> u32 { return (u32)b[o] | ((u32)b[o + 1] << 8) | ((u32)b[o + 2] << 16) | ((u32)b[o + 3] << 24); };
    u32 pos = rd32(8);
    u32 lname = b[12];
    u32 fl = rd32(16);
    u32 flag = fl >> 16, ncig = fl & 0xFFFF;
    u32 st = stranded ? ((((flag & 0x10) > 0) == ((flag & 0x80) == 0)) ? 1 : 0) : 0;
    u64 o = coff[r] - coff[r0];
    u32 aG = pos;
    if (wtype == 1) {
        if (flag & 0x80) return;
        if (st == 0) {
            key[o] = (u64)aG * 2 + st;
            cnh[o] = nh[r];
            return;
        }
    }
    for (u32 i = 0; i < ncig; i++) {
        u32 op = rd32(36 + lname + 4 * (u64)i);
        u32 cop = op & 15, cl = op >> 4;
        if (cop == 2 || cop == 3) {
            aG += cl;
        } else if (cop == 0) {
            if (wtype == 0 || (wtype == 2 && (flag & 0x80))) {
                for (u32 g = 0; g < cl; g++) {
                    key[o] = (u64)aG * 2 + st;
                    cnh[o] = nh[r];
                    o++;
                    aG++;
                }
            } else {
                aG += cl;
            }
        }
    }
    if (wtype == 1) {
        --aG;
        key[o] = (u64)aG * 2 + st;
        cnh[o] = nh[r];
    }
}

// For each run of equal keys (sorted, in record order within a run): the unique count and the sum of 1/NH, added in
// order as STAR does, into sig[pos * sigN + {0, 1} + 2 * strand]
extern "C" __global__ void sig_sum(int nrun, const u64* run_start, const u64* key, const u32* cnh, int sigN,
                                   double* sig) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrun) return;
    u64 a = run_start[i], z = run_start[i + 1];
    u64 k = key[a];
    u64 pos = k >> 1;
    u32 st = (u32)(k & 1);
    double* s = sig + pos * sigN + 2 * st;
    for (u64 j = a; j < z; j++) {
        u32 h = cnh[j];
        if (h == 1) s[0] += 1.0;
        s[1] += 1.0 / (double)h;
    }
}

// ---- glibc's printf for the values ----

__constant__ double P10[23] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
                               1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

// round(x * 10^k), halves to even, from the exact product (k in 0..22, x >= 0)
__device__ u64 round_scaled(double x, int k) {
    double m = P10[k];
    double p = x * m;
    double e = fma(x, m, -p);  // x * m = p + e exactly
    double f = floor(p);
    double r = (p - f) + e;
    u64 q = (u64)f;
    if (r < 0) return q;  // just below f: rounds to f
    if (r > 0.5 || (r == 0.5 && (q & 1))) q++;
    return q;
}

// round(x / 10^k), halves to even (k in 1..22)
__device__ u64 round_div(double x, int k) {
    double d = P10[k];
    double t = floor(x / d);
    double rem = fma(-t, d, x);  // x - t * d
    if (rem < 0) { t -= 1; rem += d; }
    if (rem >= d) { t += 1; rem -= d; }
    u64 q = (u64)t;
    double h = 0.5 * d;
    if (rem > h || (rem == h && (q & 1))) q++;
    return q;
}

__device__ void w_u64(Writer& w, u64 x, int width) {  // zero-padded to width (0: none)
    char buf[24];
    int n = 0;
    do {
        buf[n++] = '0' + (char)(x % 10);
        x /= 10;
    } while (x);
    while (n < width) buf[n++] = '0';
    while (n) w.b(buf[--n]);
}

// "%.5f" (std::fixed, setprecision(5))
__device__ void w_fixed5(Writer& w, double x) {
    u64 q = round_scaled(x, 5);
    w_u64(w, q / 100000, 0);
    w.b('.');
    w_u64(w, q % 100000, 5);
}

// "%g" (the default of std::ostream: 6 significant digits)
__device__ void w_g6(Writer& w, double x) {
    int X = 0;
    if (x >= 1.0) {
        while (X < 22 && x >= P10[X + 1]) X++;
    } else {
        X = -1;
        while (X > -22 && x < 1.0 / P10[-X]) X--;  // (exactness at the decade boundaries as the tables give)
    }
    u64 s;
    for (int it = 0; it < 4; it++) {  // the decade guessed from the tables, corrected on the rounded digits
        s = (5 - X) >= 0 ? round_scaled(x, 5 - X) : round_div(x, X - 5);
        if (s >= 1000000) X++;
        else if (s < 100000) X--;
        else break;
    }
    char d[6];
    for (int i = 5; i >= 0; i--) {
        d[i] = '0' + (char)(s % 10);
        s /= 10;
    }
    int last = 5;
    while (last > 0 && d[last] == '0') last--;
    if (X >= -4 && X < 6) {
        if (X >= 0) {
            for (int i = 0; i <= X; i++) w.b(d[i]);
            if (last > X) {
                w.b('.');
                for (int i = X + 1; i <= last; i++) w.b(d[i]);
            }
        } else {
            w.b('0');
            w.b('.');
            for (int i = 0; i < -X - 1; i++) w.b('0');
            for (int i = 0; i <= last; i++) w.b(d[i]);
        }
    } else {
        w.b(d[0]);
        if (last > 0) {
            w.b('.');
            for (int i = 1; i <= last; i++) w.b(d[i]);
        }
        w.b('e');
        w.b(X < 0 ? '-' : '+');
        int ax = X < 0 ? -X : X;
        if (ax < 10) w.b('0');
        w_u64(w, (u64)ax, 0);
    }
}

// bedGraph (fmt 0): one line per run of equal non-zero signal [s, e); wiggle (1): one line per non-zero position.
// starts: the run starts (bedGraph) or the positions (wiggle), n of them; chr: the name; norm: the factor; rpm:
// fixed 5 decimals (else %g)
extern "C" __global__ void sig_lines(int n, const u64* starts, const u64* ends, const double* sig, int sigN, int is,
                                     const u8* chr, int chr_len, double norm, int rpm, int fmt, u8* out,
                                     const u64* out_off, u64* out_len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Writer w;
    w.p = out ? out + out_off[i] : 0;
    w.n = 0;
    u64 s = starts[i];
    double v = sig[s * sigN + is] * norm;
    if (fmt == 0) {
        for (int c = 0; c < chr_len; c++) w.b(chr[c]);
        w.b('\t');
        w_u64(w, s, 0);
        w.b('\t');
        w_u64(w, ends[i], 0);
    } else {
        w_u64(w, s + 1, 0);
    }
    w.b('\t');
    if (rpm) w_fixed5(w, v);
    else w_g6(w, v);
    w.b('\n');
    if (out_len) out_len[i] = w.n;
}
