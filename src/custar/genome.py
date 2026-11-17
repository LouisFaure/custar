"""A STAR genome index (``STAR --runMode genomeGenerate``) on the GPU, as ``Genome::genomeLoad`` loads it."""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import _kernels as K

PAD = 200  # bytes of GENOME_spacingChar (5) before and after the genome, as STAR's G1
SPACING_CHAR = 5


class _PackedBytes:
    """The packed genome read as the byte array G of the unpacked one (PAD spacing chars first): G[a:b] or
    G[index array] (cupy), decoded on the GPU."""

    def __init__(self, g):
        self.g = g

    def __getitem__(self, idx):
        import cupy as cp

        q = self.g._q()
        if isinstance(idx, slice):
            a = 0 if idx.start is None else idx.start
            b = PAD + self.g.nGenome + PAD if idx.stop is None else idx.stop
            m = max(b - a, 0)
            out = cp.empty(m, dtype=cp.uint8)
            if m:
                K.kernel("gpack_unpack")(((m + 255) // 256,), (256,), (*q, np.int64(a - PAD), np.uint64(m), out))
            return out
        pos = cp.ascontiguousarray(cp.asarray(idx, dtype=cp.int64) - PAD)
        out = cp.empty(pos.shape, dtype=cp.uint8)
        m = int(pos.size)
        if m:
            K.kernel("gpack_gather")(((m + 255) // 256,), (256,), (*q, pos, np.uint64(m), out))
        return out


def _params(path: Path) -> dict:
    """genomeParameters.txt: key, values; and the ``### GstrandBit`` line."""
    out: dict = {}
    for line in path.read_text().splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "###":
            if len(words) >= 3 and words[1] == "GstrandBit":
                out["GstrandBit"] = int(words[2])
            continue
        out[words[0]] = words[1:]
    return out


_PINNED: dict = {}


def _pinned(slot: int, size: int):
    """A page-locked host buffer kept for the process (allocating them costs more than reading the index)."""
    import cupy as cp

    b = _PINNED.get(slot)
    if b is None or b[1] < size:
        mem = cp.cuda.alloc_pinned_memory(size)
        b = _PINNED[slot] = (np.frombuffer(mem, dtype=np.uint8, count=size), size, mem)
    return b[0]


def _load(parts, chunk: int = 1 << 28, threads: int | None = None) -> None:
    """Read file ranges into GPU arrays: parts are (path, file offset, nbytes, destination cupy uint8 array).

    Threads read chunks into page-locked buffers of their own (in parallel, the page cache serves them several
    times faster than one reader) and copy them on their own CUDA streams, two buffers each so that a buffer is
    read into while the other is copied."""
    import cupy as cp

    tasks = []
    fds = {}
    for path, foff, nbytes, dst in parts:
        if str(path) not in fds:
            fds[str(path)] = os.open(path, os.O_RDONLY)
        for off in range(0, nbytes, chunk):
            tasks.append((fds[str(path)], foff + off, min(chunk, nbytes - off), dst, off, path))
    threads = threads or max(1, min(8, len(os.sched_getaffinity(0))))
    threads = max(1, min(threads, len(tasks)))

    def work(k: int) -> None:
        hosts = [_pinned(2 * k + b, chunk) for b in range(2)]
        streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
        for j, (fd, foff, want, dst, doff, path) in enumerate(tasks[k::threads]):
            host, stream = hosts[j & 1], streams[j & 1]
            stream.synchronize()  # the last copy out of this buffer is done
            got = 0
            while got < want:
                n = os.preadv(fd, [memoryview(host)[got:want]], foff + got)
                if n <= 0:
                    raise OSError(f"{path}: short read at {foff + got}")
                got += n
            dst[doff : doff + want].set(host[:want], stream=stream)
        for st in streams:
            st.synchronize()

    try:
        with ThreadPoolExecutor(threads) as ex:
            for f in [ex.submit(work, k) for k in range(threads)]:
                f.result()
    finally:
        for fd in fds.values():
            os.close(fd)


@dataclass
class Genome:
    """The arrays of a STAR genome, on the GPU, and the values derived from them in ``Genome::genomeLoad``."""

    dir: Path
    nGenome: int
    nSA: int
    GstrandBit: int
    gSAindexNbases: int
    gChrBinNbits: int
    gSAsparseD: int
    sjdbOverhang: int
    chr_names: list[str]
    chr_start: np.ndarray  # nChrReal + 1, the last one is the start of the sjdb insert
    chr_length: np.ndarray
    sjdbN: int = 0
    sjGstart: int = 0
    # host copies of the junction database (sjdbInfo.txt)
    sjdb: dict = field(default_factory=dict)
    # GPU arrays
    G: object = None  # genome bytes, with PAD spacing chars before and after
    SA: object = None  # packed, GstrandBit+1 bits per entry, padded with 16 zero bytes
    SAi: object = None  # packed, GstrandBit+3 bits per entry
    SAiStart: object = None  # genomeSAindexStart, gSAindexNbases+1 values
    chrBin: object = None
    d_chr_start: object = None
    d_chr_length: object = None
    d_sjdb: dict = field(default_factory=dict)
    version: str = ""
    packed: bool = False  # the genome on the GPU as 2 bits per base (Gp), G then reads it as bytes
    Gp: dict | None = None

    def host_view(self):
        """What the outputs need once the GPU arrays are gone: names, lengths, starts, chrBin."""
        from types import SimpleNamespace

        return SimpleNamespace(chr_names=self.chr_names, chr_length=self.chr_length, chr_start=self.chr_start,
                               chr_bin_host=self.chr_bin_host, gChrBinNbits=self.gChrBinNbits,
                               nChrReal=self.nChrReal)

    @property
    def nChrReal(self) -> int:
        return len(self.chr_names)

    @property
    def sjdbLength(self) -> int:
        return 0 if self.sjdbOverhang == 0 else self.sjdbOverhang * 2 + 1

    # ------------------------------------------------------------- the 2-bit genome (--genomePacked)
    def _pack(self, chunks, n: int) -> None:
        """Gp from the genome bytes [0, n), given by chunks: (start, cupy uint8) in order, multiples of 64 bases."""
        import cupy as cp

        words = cp.zeros((n + 15) // 16 + 1, dtype=cp.uint32)
        rs, re, rc = [], [], []
        for a, x in chunks:
            m = int(x.size)
            K.kernel("gpack_words")((((m + 15) // 16 + 255) // 256,), (256,), (x, np.uint64(m), words[a // 16 :]))
            ex = x > 3
            if bool(ex.any()):  # the runs of codes above 3 (N, spacer), cut at the chunk ends (joined below)
                xi = x.astype(cp.int16)
                prev = cp.concatenate([cp.full(1, -1, dtype=cp.int16), xi[:-1]])
                nxt = cp.concatenate([xi[1:], cp.full(1, -1, dtype=cp.int16)])
                st = cp.flatnonzero(ex & (xi != prev))
                en = cp.flatnonzero(ex & (xi != nxt)) + 1
                rs.append((st + a).get())
                re.append((en + a).get())
                rc.append(x[st].get())
        rs = np.concatenate(rs) if rs else np.zeros(0, np.int64)
        re = np.concatenate(re) if re else np.zeros(0, np.int64)
        rc = np.concatenate(rc) if rc else np.zeros(0, np.uint8)
        if rs.size:  # runs that touch with the same code (across chunks): one run
            new = np.ones(rs.size, dtype=bool)
            new[1:] = (rs[1:] != re[:-1]) | (rc[1:] != rc[:-1])
            grp = np.cumsum(new) - 1
            last = np.flatnonzero(np.append(new[1:], True))
            rs, rc, re = rs[new], rc[new], re[last]
            del grp
        nblk = (n + 63) // 64
        diff = np.zeros(nblk + 1, dtype=np.int32)
        np.add.at(diff, rs >> 6, 1)
        np.add.at(diff, ((re - 1) >> 6) + 1, -1)
        flag = np.cumsum(diff[:nblk]) > 0
        bits = np.packbits(np.concatenate([flag, np.zeros((-nblk) % 64, dtype=bool)]), bitorder="little")
        self.Gp = {"words": words, "bits": cp.asarray(bits.view(np.uint64)),
                   "rs": cp.asarray(rs.astype(np.uint64)), "re": cp.asarray(re.astype(np.uint64)),
                   "rc": cp.asarray(rc.astype(np.uint8)), "n": n}
        self.packed = True
        self.G = _PackedBytes(self)

    def _q(self) -> tuple:
        q = self.Gp
        return (q["words"], q["bits"], q["rs"], q["re"], q["rc"], np.uint64(q["rs"].size), np.uint64(q["n"]))

    def genome_bytes(self):
        """The genome as bytes with PAD spacing chars around it (cupy; decoded when packed)."""
        return self.G[0 : PAD + self.nGenome + PAD] if self.packed else self.G

    def set_genome_bytes(self, Gpad, n_genome: int) -> None:
        """The genome from bytes with PAD spacing chars around it (packed again when packed)."""
        self.nGenome = n_genome
        if not self.packed:
            self.G = Gpad
            return
        step = 1 << 25
        body = Gpad[PAD : PAD + n_genome]
        self._pack(((a, body[a : a + step]) for a in range(0, n_genome, step)), n_genome)

    @classmethod
    def load(cls, gdir: str | Path, packed: bool = False) -> Genome:
        """Load a STAR genome directory (Genome, SA, SAindex, chromosomes, junctions) onto the GPU.

        ``packed``: keep the genome as 2 bits per base (``--genomePacked``), decoded exactly by the kernels.
        """
        import cupy as cp

        gdir = Path(gdir)
        par = _params(gdir / "genomeParameters.txt")
        names = (gdir / "chrName.txt").read_text().split()
        starts = np.array([int(x) for x in (gdir / "chrStart.txt").read_text().split()], dtype=np.uint64)
        lengths = np.array([int(x) for x in (gdir / "chrLength.txt").read_text().split()], dtype=np.uint64)
        n_genome = os.path.getsize(gdir / "Genome")
        n_sa_byte = os.path.getsize(gdir / "SA")
        sizes = par.get("genomeFileSizes")
        if sizes and int(sizes[0]) > 0:
            n_genome = int(sizes[0])
        if sizes and len(sizes) > 1 and int(sizes[1]) > 0:
            n_sa_byte = int(sizes[1])
        gsb = par.get("GstrandBit", 0)
        if gsb == 0:
            gsb = max(32, int(math.floor(math.log(n_genome) / math.log(2))) + 1)
        n_sa = (n_sa_byte * 8) // (gsb + 1)

        g = cls(
            dir=gdir,
            nGenome=n_genome,
            nSA=n_sa,
            GstrandBit=gsb,
            gSAindexNbases=int(par["genomeSAindexNbases"][0]),
            gChrBinNbits=int(par["genomeChrBinNbits"][0]),
            gSAsparseD=int(par.get("genomeSAsparseD", ["1"])[0]),
            sjdbOverhang=int(par.get("sjdbOverhang", ["0"])[0]),
            chr_names=names,
            chr_start=starts,
            chr_length=lengths,
            version=par.get("versionGenome", [""])[0],
        )
        # SAindex: gSAindexNbases, genomeSAindexStart[gSAindexNbases+1], then the packed SAi
        with open(gdir / "SAindex", "rb") as f:
            nb = int(np.frombuffer(f.read(8), dtype=np.uint64)[0])
            sai_start = np.frombuffer(f.read(8 * (nb + 1)), dtype=np.uint64).copy()
        g.gSAindexNbases = nb
        n_sai = int(sai_start[nb])
        sai_bytes = (n_sai - 1) * (gsb + 3) // 8 + 8
        # Genome with PAD spacing chars around it, SA and SAi with zero padding for the 8-byte packed reads
        g.SA = cp.zeros(n_sa_byte + 16, dtype=cp.uint8)
        g.SAi = cp.zeros(sai_bytes + 16, dtype=cp.uint8)
        parts = [(gdir / "SA", 0, n_sa_byte, g.SA), (gdir / "SAindex", 8 * (nb + 2), sai_bytes, g.SAi)]
        if packed:  # the genome packed from the file, a chunk at a time
            step = 1 << 25  # (the packing's temporaries: a few times a chunk)

            def chunks():
                for a in range(0, n_genome, step):
                    m = min(step, n_genome - a)
                    yield a, cp.asarray(np.fromfile(gdir / "Genome", dtype=np.uint8, count=m, offset=a))

            g._pack(chunks(), n_genome)
        else:
            g.G = cp.empty(PAD + n_genome + PAD, dtype=cp.uint8)
            g.G[:PAD] = SPACING_CHAR
            g.G[PAD + n_genome :] = SPACING_CHAR
            parts.append((gdir / "Genome", 0, n_genome, g.G[PAD : PAD + n_genome]))
        _load(parts)
        g.SAiStart = cp.asarray(sai_start)
        g._chr_bin()
        g._load_sjdb()
        g.d_chr_start = cp.asarray(starts)
        g.d_chr_length = cp.asarray(lengths)
        return g

    def _chr_bin(self) -> None:
        import cupy as cp

        n_bases = 1 << self.gChrBinNbits
        n = int(self.chr_start[self.nChrReal]) // n_bases + 1
        starts = np.arange(n, dtype=np.uint64) * n_bases
        b = np.searchsorted(self.chr_start[1 : self.nChrReal + 1], starts, side="right")
        # chrBinFill: ichr advances when ii*bin >= chrStart[ichr]; at most once per bin
        out = np.empty(n, dtype=np.uint64)
        ichr = 1
        for ii in range(n):
            if ii * n_bases >= int(self.chr_start[ichr]):
                ichr += 1
            out[ii] = ichr - 1
        del b
        self.chrBin = cp.asarray(out)
        self.chr_bin_host = out

    def _load_sjdb(self) -> None:
        import cupy as cp

        n_real = self.nChrReal
        if self.nGenome == int(self.chr_start[n_real]):
            self.sjdbN = 0
            self.sjGstart = int(self.chr_start[n_real]) + 1
            z64 = cp.zeros(1, dtype=cp.uint64)
            z8 = cp.zeros(1, dtype=cp.uint8)
            self.d_sjdb = dict(
                start=z64, end=z64, D=z64, A=z64, motif=z8, shiftL=z8, shiftR=z8, strand=z8
            )
            return
        tokens = (self.dir / "sjdbInfo.txt").read_text().split()
        n, overhang = int(tokens[0]), int(tokens[1])
        self.sjdbN = n
        self.sjdbOverhang = overhang
        a = np.array(tokens[2 : 2 + 6 * n], dtype=np.int64).reshape(n, 6)
        start = a[:, 0].astype(np.uint64)
        end = a[:, 1].astype(np.uint64)
        motif = a[:, 2].astype(np.uint8)
        shl = a[:, 3].astype(np.uint8)
        shr = a[:, 4].astype(np.uint8)
        strand = a[:, 5].astype(np.uint8)
        dstart = start - np.uint64(overhang)
        astart = end + np.uint64(1)
        nonc = motif == 0
        dstart[nonc] += shl[nonc].astype(np.uint64)
        astart[nonc] += shl[nonc].astype(np.uint64)
        self.sjGstart = int(self.chr_start[n_real])
        self.sjdb = dict(start=start, end=end, motif=motif, shiftL=shl, shiftR=shr, strand=strand, D=dstart, A=astart)
        self.d_sjdb = {k: cp.asarray(v) for k, v in self.sjdb.items()}

    # ------------------------------------------------------------- window bins (Genome.cpp, after the sjdb)
    def window_params(self, opt) -> dict:
        """winBinNbits and the other window sizes, as Genome::genomeLoad redefines them from the options."""
        win_bin_nbits = opt.winBinNbits
        win_anchor = opt.winAnchorDistNbins
        win_flank = opt.winFlankNbins
        if not (opt.alignIntronMax == 0 and opt.alignMatesGapMax == 0):
            v = max(max(4, opt.alignIntronMax), 1000 if opt.alignMatesGapMax == 0 else opt.alignMatesGapMax) // 4
            win_bin_nbits = int(math.floor(math.log2(v) + 0.5))
            win_bin_nbits = max(win_bin_nbits, int(math.floor(math.log2(self.nGenome // 40000 + 1) + 0.5)))
        if win_bin_nbits > self.gChrBinNbits:
            win_bin_nbits = self.gChrBinNbits
        if not (opt.alignIntronMax == 0 and opt.alignMatesGapMax == 0):
            win_flank = max(opt.alignIntronMax, opt.alignMatesGapMax) // (1 << win_bin_nbits) + 1
            win_anchor = 2 * win_flank
        return dict(
            winBinNbits=win_bin_nbits,
            winAnchorDistNbins=win_anchor,
            winFlankNbins=win_flank,
            winBinChrNbits=self.gChrBinNbits - win_bin_nbits,
            winBinN=self.nGenome // (1 << win_bin_nbits) + 1,
        )
