"""--quantMode GeneCounts: ReadsPerGene.out.tab, as Transcriptome::geneCountsAddAlign and quantsOutput."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import _kernels as K
from .align import BLOCK, Aligned


class GeneCounts:
    def __init__(self, gdir: str | Path):
        import cupy as cp

        gdir = Path(gdir)
        lines = (gdir / "geneInfo.tab").read_text().splitlines()
        n_ge = int(lines[0].split()[0])
        self.gene_ids = [ln.split()[0] for ln in lines[1 : 1 + n_ge]]
        tok = (gdir / "exonGeTrInfo.tab").read_text().split()
        n_ex = int(tok[0])
        a = np.array(tok[1 : 1 + 5 * n_ex], dtype=np.int64).reshape(n_ex, 5)
        self.n_ex = n_ex
        self.exS = cp.asarray(a[:, 0].astype(np.uint64))
        self.exE = cp.asarray(a[:, 1].astype(np.uint64))
        self.exEmax = cp.asarray(np.maximum.accumulate(a[:, 1]).astype(np.uint64))
        self.exStr = cp.asarray(a[:, 2].astype(np.uint8))
        self.exGene = cp.asarray(a[:, 3].astype(np.uint32))
        self.counts = cp.zeros(n_ge * 3, dtype=cp.uint64)
        self.extra = cp.zeros(7, dtype=cp.uint64)

    def add(self, al: Aligned) -> None:
        n = len(al.reads)
        if self.n_ex == 0:
            return
        K.kernel("gene_counts")(((n + BLOCK - 1) // BLOCK,), (BLOCK,),
                                (np.int32(n), al.res, al.slots.slotptr, self.exS, self.exE, self.exEmax, self.exStr,
                                 self.exGene, np.int32(self.n_ex), self.counts, self.extra))

    def write(self, path, unmapped_all: int) -> None:
        c = self.counts.get().reshape(-1, 3)
        e = self.extra.get()
        with open(path, "w") as f:
            f.write("N_unmapped" + f"\t{unmapped_all}" * 3 + "\n")
            f.write("N_multimapping" + f"\t{int(e[0])}" * 3 + "\n")
            f.write("N_noFeature" + "".join(f"\t{int(e[1 + i])}" for i in range(3)) + "\n")
            f.write("N_ambiguous" + "".join(f"\t{int(e[4 + i])}" for i in range(3)) + "\n")
            for gid, row in zip(self.gene_ids, c, strict=True):
                f.write(f"{gid}\t{int(row[0])}\t{int(row[1])}\t{int(row[2])}\n")


def star_rng(opt) -> np.random.MT19937:
    """ReadAlign's rngMultOrder: std::mt19937 seeded with runRNGseed * (iChunk + 1), chunk 0 (one thread)."""
    rng = np.random.MT19937()
    rng._legacy_seeding(opt.runRNGseed)
    return rng


def uniform(rng: np.random.MT19937, k: int) -> np.ndarray:
    """k draws of std::uniform_real_distribution<double>(0, 1) on std::mt19937 (generate_canonical, 2 words)."""
    raw = rng.random_raw(2 * k).astype(np.float64).reshape(k, 2)
    u = (raw[:, 0] + raw[:, 1] * 4294967296.0) / 18446744073709551616.0
    return np.where(u >= 1.0, np.nextafter(1.0, 0.0), u)


class TranscriptomeSAM:
    """Aligned.toTranscriptome.out.bam: each alignment projected on the transcripts it fits (quantTranscriptome).
    The primary alignment of each read is drawn as STAR draws it on one thread (mt19937 seeded with runRNGseed)."""

    def __init__(self, gdir: str | Path, opt):
        import cupy as cp

        from .options import quant_attrs

        gdir = Path(gdir)
        tok = (gdir / "transcriptInfo.tab").read_text().split()
        n_tr = int(tok[0])
        self.tr_id = tok[1::8][:n_tr]
        tr = np.array([x for i, x in enumerate(tok[1:]) if i % 8], dtype=np.int64).reshape(n_tr, 7)
        tok = (gdir / "exonInfo.tab").read_text().split()
        n_ex = int(tok[0])
        e = np.array(tok[1 : 1 + 3 * n_ex], dtype=np.int64).reshape(n_ex, 3)  # (C-level parse of each token)
        self.n_tr = n_tr
        self.trS = cp.asarray(tr[:, 0].astype(np.uint64))
        self.trE = cp.asarray(tr[:, 1].astype(np.uint64))
        self.trEmax = cp.asarray(tr[:, 2].astype(np.uint64))
        self.trStr = cp.asarray(tr[:, 3].astype(np.uint8))
        self.trExN = cp.asarray(tr[:, 4].astype(np.uint16))
        self.trExI = cp.asarray(tr[:, 5].astype(np.uint32))
        self.exSE = cp.asarray(e[:, :2].reshape(-1).astype(np.uint32))
        self.exLenCum = cp.asarray(e[:, 2].astype(np.uint32))
        last = tr[:, 5] + tr[:, 4] - 1
        self.tr_len = (e[last, 2] + e[last, 1] - e[last, 0] + 1).astype(np.int64)
        self.trGene = cp.asarray(tr[:, 6].astype(np.uint32))
        lines = (gdir / "geneInfo.tab").read_text().splitlines()
        n_ge = int(lines[0].split()[0])
        cols = [ln.split("\t") if "\t" in ln else ln.split() for ln in lines[1 : 1 + n_ge]]
        self.gene_ids = [c[0] for c in cols]
        self.gene_names = [c[1] if len(c) > 1 else "" for c in cols]
        ban = opt.quantTranscriptomeBan
        if ban not in ("IndelSoftclipSingleend", "Singleend"):
            raise ValueError("--quantTranscriptomeBan: IndelSoftclipSingleend or Singleend")
        self.allow = 0 if ban == "IndelSoftclipSingleend" else 3  # indels and soft-clips with Singleend
        self.attrs = cp.asarray(np.array(quant_attrs(opt), dtype=np.uint64))
        self.rng = star_rng(opt)

    def header(self, rg: list[str]) -> bytes:
        import struct

        text = "".join(f"@SQ\tSN:{t}\tLN:{int(n)}\n" for t, n in zip(self.tr_id, self.tr_len, strict=True))
        text += "".join(f"{x}\n" for x in rg)
        t = text.encode()
        out = [b"BAM\1", struct.pack("<i", len(t)), t, struct.pack("<i", self.n_tr)]
        for name, ln in zip(self.tr_id, self.tr_len, strict=True):
            nm = name.encode() + b"\0"
            out += [struct.pack("<i", len(nm)), nm, struct.pack("<i", int(ln))]
        return b"".join(out)

    def _uniform(self, k: int) -> np.ndarray:
        return uniform(self.rng, k)

    def records(self, al, batch, paired: bool, rg, unmapped=None, u=None, wasp=None):
        """The BAM records of a batch (input order). unmapped: (bytes, per read lengths) of the unmapped reads'
        records, which STAR writes into this file too with --outSAMunmapped Within. u: the draws of rngMultOrder
        for the primary alignments (one per mapped read), when the caller shares the generator."""
        import cupy as cp

        from .align import _scan, struct_sizes
        from .output import BLOCK

        n = len(al.reads)
        rb = struct_sizes()["ReadRes"]
        ut = al.res.view(cp.int32).reshape(n, rb // 4)[:, 0]
        cnt = cp.zeros(n, dtype=cp.uint32)
        args = lambda off, out: (np.int32(n), al.res, al.slots.slotptr, al.reads.R0, al.reads.R2,  # noqa: E731
                                 al.reads.roff, al.reads.Lread, al.reads.rlen0, al.reads.rlen1, self.trS, self.trE,
                                 self.trEmax, self.trExI, self.trExN, self.trStr, self.exSE, self.exLenCum,
                                 np.uint32(self.n_tr), np.int32(self.allow), np.int32(paired), cnt, off, out)
        k = K.kernel("tr_project")
        k(((n + BLOCK - 1) // BLOCK,), (BLOCK,), args(0, 0))
        off = _scan(cnt)
        total = int(off[-1])
        # the primary of each read that reaches quantTranscriptome (mapped, not held): one draw each, in input order
        calls = cp.flatnonzero(ut == -1)
        u = cp.asarray(self._uniform(int(calls.size))) if u is None else u
        prim = cp.zeros(n, dtype=cp.uint32)
        prim[calls] = (u * cnt[calls].astype(cp.float64)).astype(cp.uint32)
        if total == 0:
            return unmapped[0] if unmapped is not None else cp.empty(0, dtype=cp.uint8)
        aln_bytes = 4 * 4 + 3 * 4 * 20 + 20 + 20
        alns = cp.empty(total * aln_bytes, dtype=cp.uint8)
        k(((n + BLOCK - 1) // BLOCK,), (BLOCK,), args(off, alns))
        lens = cp.zeros(total, dtype=cp.uint64)
        from .output import extras, file_index

        rgs, rg_off, rg_len = rg
        fidx = file_index(batch, n)
        bk = K.kernel("tr_bam")

        def bargs(outb, ooff, olen):
            return (alns, np.uint64(total), off, cnt, prim, al.reads.rlen0, al.reads.rlen1, batch.names,
                    batch.name_offsets.astype(cp.int64), batch.name_lengths.astype(cp.int32), batch.seqs, batch.quals,
                    batch.offsets.astype(cp.int64), batch.lengths.astype(cp.int32), np.int32(paired), batch.filt,
                    rgs, rg_off, rg_len, fidx, self.attrs, np.int32(self.attrs.size), *extras(batch, text=False),
                    wasp if wasp is not None else 0, outb, ooff, olen,
                    al.reads.clip5 if al.reads.clip5 is not None else 0)

        grid = ((total + BLOCK - 1) // BLOCK,)
        bk(grid, (BLOCK,), bargs(0, 0, lens))
        ooff = _scan(lens)
        out = cp.empty(int(ooff[-1]), dtype=cp.uint8)
        bk(grid, (BLOCK,), bargs(out, ooff, 0))
        if unmapped is None or not int(unmapped[0].size):
            return out
        # interleave by read: the transcriptome records of a read, or its unmapped records
        from .fastq import _kernel as fq_kernel

        per_tr = cp.zeros(n, dtype=cp.uint64)
        rid = cp.repeat(cp.arange(n, dtype=cp.int64), cnt.astype(cp.int64))
        cp.add.at(per_tr, rid, lens)
        um_bytes, per_um = unmapped
        tr_start = _scan(per_tr)[:-1]
        um_start = _scan(per_um)[:-1]
        both = per_tr + per_um
        dst = _scan(both)
        merged = cp.empty(int(dst[-1]), dtype=cp.uint8)
        src = cp.concatenate([out, um_bytes])
        # each read: one span from one of the two
        from_um = per_um > 0
        soff = cp.where(from_um, um_start + cp.uint64(out.size), tr_start).astype(cp.int64)
        ln = both.astype(cp.int32)
        fq_kernel("gather_spans")(((n * 32 + 255) // 256,), (256,),
                                  (src, merged, soff, dst[:-1].astype(cp.int64), ln, np.int64(n), 0))
        return merged
