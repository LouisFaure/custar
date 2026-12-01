"""Per-cell allele counts at known sites while aligning (``--soloSNPsites``, a custar extension of STARsolo), and the
CB / UB tags of the sorted BAM (``--outSAMattributes CB UB``, as STAR >= 2.7.3a writes them).

The counts are those cellsnp-lite 1.2.3 (mode 1a: a VCF of sites, a barcode list) gives on the sorted BAM with
``--cellTAG CB --UMItag UB``, written in its files (``cellSNP.base.vcf``, ``cellSNP.samples.tsv``, the AD, DP and OTH
matrices) under ``Solo.out/SNP/``. The rules are those of cubam's port of cellsnp-lite (cubam.apps.alleles):

- a read counts at a site when an aligned base covers it (not a deletion, an intron or a soft clip);
- records: those of the sorted BAM (``--outSAMmultNmax``, ``--outSAMprimaryFlag``), with a MAPQ of at least
  ``--soloSNPminMAPQ`` (20: STAR's unique reads; 3, 1 and 0 for 2, 3-4 and more loci), a flag without unmapped,
  secondary or QC fail, at least ``--soloSNPminLEN`` (30) aligned bases, a CB in the barcode list;
- one count per (site, cell, UB): the base of the first record of the UMI in the sorted BAM;
- sites with more than two alleles, or a REF or ALT longer than one base, are skipped; a site is kept with a total
  of at least ``--soloSNPminCOUNT`` and a minor allele (inferred) of at least ``--soloSNPminMAF`` of it.

CB is the barcode STARsolo assigned to the read (exact, one mismatch, or several resolved by their posterior), "-"
when none; without a whitelist, the read's barcode when STARsolo counted a read of it in the first feature. UB is
the UMI after the 1MM_All correction within the read's cell and gene (the UMI of its connected component with the
most reads) for the reads STARsolo counts in a gene of the first of ``--soloFeatures``, the UMI of the read
otherwise, "-" without a CB.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

from . import _kernels as K
from .align import BLOCK
from .solo import resolve_multi, rows_text

_BASE = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}


def _read_lines(path) -> list[str]:
    with open(path, "rb") as fh:
        gz = fh.read(2) == b"\x1f\x8b"
    with gzip.open(path, "rt") if gz else open(path) as fh:
        return fh.read().splitlines()


def read_sites(path):
    """The sites of a VCF (plain or gzip): a DataFrame of chrom, pos (1-based), ref, alt (columns 1, 2, 4 and 5 of
    the lines, '#' starting a comment, as cubam reads them for cellsnp-lite)."""
    import pandas as pd

    with open(path, "rb") as fh:
        gz = fh.read(2) == b"\x1f\x8b"
    return pd.read_csv(path, sep="\t", comment="#", header=None, usecols=[0, 1, 3, 4],
                       names=["chrom", "pos", "ref", "alt"],
                       dtype={"chrom": str, "pos": np.int64, "ref": str, "alt": str},
                       compression="gzip" if gz else None, keep_default_na=False, na_values=[""])


def _base_code(alleles) -> np.ndarray:
    """csp_mplp_base2int of the first letter: 0-3 for ACGT, 4 for N, -1 otherwise."""
    first = alleles.fillna("").str[:1].str.upper()
    return first.map(_BASE).fillna(-1).astype(np.int8).to_numpy()


def _infer_allele(bc):
    """infer_allele of cellsnp-lite on an (n, 5) array: the two most frequent bases (ties: the lower index)."""
    k1 = np.where(bc[:, 0] < bc[:, 1], 1, 0)
    k2 = 1 - k1
    m1 = np.maximum(bc[:, 0], bc[:, 1])
    m2 = np.minimum(bc[:, 0], bc[:, 1])
    for i in range(2, 5):
        c = bc[:, i]
        gt1 = c > m1
        gt2 = ~gt1 & (c > m2)
        m2, k2 = np.where(gt1, m1, np.where(gt2, c, m2)), np.where(gt1, k1, np.where(gt2, i, k2))
        m1, k1 = np.where(gt1, c, m1), np.where(gt1, i, k1)
    return k1, k2


def _infer_alt(bc, ref):
    """infer_alt of cellsnp-lite: the most frequent base other than REF (the first on ties)."""
    masked = bc.copy()
    masked[np.arange(bc.shape[0]), np.maximum(ref, 0)] = -1
    k = np.argmax(masked, axis=1)
    none = masked.max(axis=1) <= 0
    return np.where(none, np.where(ref == 0, 1, 0), k).astype(np.int8)


def _encode(name: str, L: int) -> int | None:
    """A barcode of L bases as 2 bits per base, None if it is not one."""
    if len(name) != L or not set(name) <= set("ACGT"):
        return None
    v = 0
    for ch in name:
        v = (v << 2) | "ACGT".index(ch)
    return v


def _decode(values: np.ndarray, L: int) -> list[str]:
    from .solo import decode

    return decode(values, L)


def _calls(bc, ref, alt, min_count: int, min_maf: float):
    """Per site (rows of base counts bc, REF and ALT codes from the VCF, -1 for none): kept, and the REF and ALT
    of cellsnp-lite (inferred when the VCF has none)."""
    n = bc.shape[0]
    tc = bc.sum(axis=1)
    inf_ref, inf_alt = _infer_allele(bc)
    kept = (tc >= min_count) & (tc > 0) & ~(bc[np.arange(n), inf_alt] < tc * min_maf)
    no_ref = ref < 0
    ref = np.where(no_ref, inf_ref, ref).astype(np.int8)
    alt = np.where(no_ref, inf_alt, np.where(alt < 0, _infer_alt(bc, ref), alt)).astype(np.int8)
    return kept, ref, alt


def _lexsort2(minor, major) -> np.ndarray:
    """The order by (major, minor), sorted on the GPU, or on the host when it does not fit."""
    import cupy as cp

    try:
        return cp.lexsort(cp.stack([cp.asarray(minor), cp.asarray(major)])).get()
    except MemoryError:
        pass
    cp.get_default_memory_pool().free_all_blocks()
    return np.lexsort((minor, major))


class ReadBarcodes:
    """The barcode of the reads STARsolo saw (Solo.add), kept for those that need their CB and UB at the end: the
    reads with a barcode, mapped or with an unmapped record. Per read 16 bytes: its index (uint32, as STAR's iRead),
    its barcode (the whitelist index, -2 - index for a single 1MM match, -1 for several, those kept apart; the
    barcode itself without a whitelist), its UMI and its gene in the UB feature."""

    def __init__(self, solo, unmapped: bool):
        self.unmapped = unmapped  # the unmapped reads have a record (--outSAMunmapped Within)
        self.cb_type = np.int32 if solo.wl_yes or solo.cbL < 16 else np.int64
        self.parts = []
        self.multi = []  # the reads with several 1MM matches: (iread, candidates, their qualities)

    def add(self, info: dict, ids, keep=None) -> None:
        """ids: the index of each read of the batch in the input (cupy); keep: the rows of info to keep (numpy bool,
        None: those with a record)."""
        rows = info["rows"]
        match = info["match"]
        k = match >= 0
        if not self.unmapped:
            k &= info["mapped"]
        if keep is not None:
            k &= keep
        sel = np.flatnonzero(k)
        if not sel.size:
            return
        iread = ids[rows].get()[sel]
        if iread.size and int(iread.max()) >= 1 << 32:
            raise ValueError("CB / UB, --soloSNPsites: at most 2^32 reads")
        iread = iread.astype(np.uint32)
        match = match[sel]
        cb = info["cb"][sel].astype(np.int64)
        code = np.where(match == 0, cb, np.where(match == 1, -2 - cb, -1)).astype(self.cb_type)
        self.parts.append((iread, code, info["umi"][sel].astype(np.uint32), info["gene"][sel].astype(np.int32)))
        mm = info["mm"]
        if mm.size:
            j = np.flatnonzero(match > 1)
            if j.size:
                pos = np.searchsorted(mm, sel[j])
                w = int(match[j].max())  # (the candidates of the batch, of the 3 x cbL kept per read)
                self.multi.append((iread[j], info["mcb"][pos, :w].astype(np.int32), info["mq"][pos, :w],
                                   match[j].astype(np.int32)))

    def resolve(self, solo, qs_add: int = 0):
        """(iread sorted, cb, ub) on the host: per read kept, its CB (the barcode as 2 bits per base, -1: "-") and
        UB (the UMI, -1: "-"). Reads not kept have neither. Computed on the GPU a slice of reads at a time.
        qs_add: --outQSconversionAdd, which STAR >= 2.7.3a applies to the qualities of the barcode reads too."""
        import cupy as cp

        if not self.parts:
            z = np.zeros(0, dtype=np.int64)
            return z.astype(np.uint32), z, z
        iread = np.concatenate([p[0] for p in self.parts])
        order = _argsort(iread)
        iread = iread[order]
        code, umi, gene = (np.concatenate([p[k] for p in self.parts])[order] for k in (1, 2, 3))
        self.parts = []
        del order
        # several 1MM matches: the candidate whose posterior passes cbMinP, a batch at a time
        mpos, midx = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
        if solo.wl_yes:
            for mi, cand, qual, nm in self.multi:
                q = qual.astype(np.int64)
                if qs_add:
                    q = np.clip(q + qs_add, 33, 126)  # (readLoad)
                best, accept = resolve_multi(cand, q, nm, solo.exact_cnt)
                mpos.append(np.searchsorted(iread, mi[accept]))
                midx.append(best[accept].astype(np.int64))
        self.multi = []
        mpos, midx = np.concatenate(mpos), np.concatenate(midx)
        o = np.argsort(mpos, kind="stable")
        mpos, midx = mpos[o], midx[o]
        t = solo.ub_table
        index = _UBIndex(t) if t is not None and len(t) else None
        if solo.wl_yes:
            d_exact = cp.asarray(solo.exact_cnt if solo.exact_cnt.size else np.zeros(1, np.int64))
            d_wl = cp.asarray(solo.wl.astype(np.int64) if solo.wl.size else np.zeros(1, np.int64))
        else:  # the barcodes STARsolo counted in the UB feature (STAR's SoloReadFeature::inputRecords)
            bwl = cp.asarray((solo.ub_wl if solo.ub_wl is not None else np.zeros(0)).astype(np.int64))
        n = iread.size
        cb_out = np.empty(n, dtype=np.int64)
        ub_out = np.empty(n, dtype=np.int64)
        for s in range(0, n, RESOLVE_SLICE):
            e = min(n, s + RESOLVE_SLICE)
            c = cp.asarray(code[s:e]).astype(cp.int64)
            if solo.wl_yes:
                idx = cp.where(c >= 0, c, -1)
                one = cp.flatnonzero(c <= -2)
                if one.size:
                    w = -2 - c[one]
                    idx[one] = cp.where(d_exact[w] > 0, w, -1)  # (a single 1MM match counts with exact reads only)
                i, j = np.searchsorted(mpos, [s, e])
                if j > i:
                    idx[cp.asarray(mpos[i:j] - s)] = cp.asarray(midx[i:j])
                cb = cp.where(idx >= 0, d_wl[cp.maximum(idx, 0)], -1)
            else:
                if bwl.size:
                    idx = cp.minimum(cp.searchsorted(bwl, c), bwl.size - 1)
                    idx = cp.where(bwl[idx] == c, idx, -1)
                else:
                    idx = cp.full(c.size, -1, dtype=cp.int64)
                cb = cp.where(idx >= 0, c, -1)
            u = cp.asarray(umi[s:e]).astype(cp.int64)
            g = cp.asarray(gene[s:e]).astype(cp.int64)
            ub = cp.where(idx >= 0, u, -1)
            counted = cp.flatnonzero((idx >= 0) & (g >= 0))
            if index is not None and counted.size:
                ub[counted] = index.lookup(idx[counted], g[counted], u[counted])
            cb_out[s:e] = cb.get()
            ub_out[s:e] = ub.get()
            del c, idx, cb, u, g, ub, counted
        return iread, cb_out, ub_out


RESOLVE_SLICE = 1 << 25  # reads resolved at once on the GPU


def _argsort(a: np.ndarray) -> np.ndarray:
    """The order of a (distinct values), sorted on the GPU, or on the host when it does not fit."""
    import cupy as cp

    try:
        return cp.argsort(cp.asarray(a)).get()
    except MemoryError:
        pass
    cp.get_default_memory_pool().free_all_blocks()
    return np.argsort(a, kind="stable")


class _UBIndex:
    """The UB table (host rows (cb, gene, umi, corrected umi), sorted) on the GPU, to look up corrected UMIs."""

    def __init__(self, t: np.ndarray):
        import cupy as cp

        g = (cp.asarray(np.ascontiguousarray(t[:, 0])) << 24) | cp.asarray(np.ascontiguousarray(t[:, 1]))
        new = cp.ones(len(t), dtype=cp.bool_)  # (cb index < 2^39, gene < 2^24)
        new[1:] = g[1:] != g[:-1]
        self.keys = g[cp.flatnonzero(new)]
        del g
        rank = (cp.cumsum(new) - 1).astype(cp.uint64)
        del new
        self.comb = (rank << cp.uint64(32)) | cp.asarray(np.ascontiguousarray(t[:, 2])).astype(cp.uint64)
        del rank
        self.corr = cp.asarray(t[:, 3].astype(np.uint32))

    def lookup(self, cb, gene, umi):
        """The corrected UMI of each (cb, gene, umi) (cupy int64)."""
        import cupy as cp

        q = (cb << 24) | gene
        r = cp.searchsorted(self.keys, q)
        if not bool((self.keys[cp.minimum(r, self.keys.size - 1)] == q).all()):
            raise RuntimeError("UB: a counted read's (cell, gene) is not in the UMI table")
        qc = (r.astype(cp.uint64) << cp.uint64(32)) | umi.astype(cp.uint64)
        i = cp.searchsorted(self.comb, qc)
        if not bool((self.comb[cp.minimum(i, self.comb.size - 1)] == qc).all()):
            raise RuntimeError("UB: a counted read's UMI is not in the UMI table")
        return self.corr[i].astype(cp.int64)


class CellSNP:
    """The (site, read) pairs of each batch, deduplicated per (site, cell, UMI), then the cellsnp-lite counts."""

    def __init__(self, opt, chr_names, chr_start, chr_length):
        import cupy as cp

        self.opt = opt
        df = read_sites(opt.soloSNPsites)
        self.n_sites_in = len(df)
        # cellsnp-lite skips the sites with more than two alleles, or a REF or ALT longer than one base
        ref_s, alt_s = df["ref"].fillna("").astype(str), df["alt"].fillna(".").astype(str)
        single = ((ref_s.str.len() <= 1) & ~alt_s.str.contains(",", regex=False) &
                  ((alt_s.str.len() <= 1) | (alt_s == "."))).to_numpy()
        df = df[single].reset_index(drop=True)
        self.sites = df
        index = {n: i for i, n in enumerate(chr_names)}
        ids = {}
        for c in df["chrom"].unique():  # with or without a chr prefix, as cellsnp-lite
            ids[c] = index.get(c, index.get(c[3:], -1) if c.startswith("chr") else index.get("chr" + c, -1))
        rid = df["chrom"].map(ids).to_numpy(np.int64)
        pos = df["pos"].to_numpy(np.int64)
        # a position outside its contig (a VCF of another assembly) has no reads, as in cellsnp-lite
        found = rid >= 0
        found &= (pos >= 1) & (pos <= np.asarray(chr_length, dtype=np.int64)[np.maximum(rid, 0)])
        gcoord = np.where(found, np.asarray(chr_start, dtype=np.int64)[np.maximum(rid, 0)] + pos - 1, -1)
        key = np.where(found, (rid << 32) | (pos - 1), np.iinfo(np.int64).max)
        order = np.argsort(key, kind="stable")
        self.order = order[found[order]]  # sorted site -> row of the kept sites
        self.n_found = int(found.sum())
        g = gcoord[self.order].astype(np.uint64)
        self.d_sites = cp.asarray(g if g.size else np.zeros(1, np.uint64))
        self.n_sites = int(g.size)
        self.parts = []  # per batch: (site, k2, k1, base), deduplicated per (site, cb, umi, gene) in the batch
        self.stats = {"reads": 0, "read_sites": 0}
        self.names = None  # the cells of --soloSNPbarcodes (read now: a bad file fails before the alignment)
        if opt.soloSNPbarcodes != "-":
            names = [x.strip() for x in _read_lines(opt.soloSNPbarcodes) if x.strip()]
            if len(set(names)) != len(names):
                raise ValueError(f"--soloSNPbarcodes {opt.soloSNPbarcodes}: duplicate barcodes")
            if "-" in names:  # (cellsnp-lite would count the reads without a barcode in that column)
                raise ValueError(f"--soloSNPbarcodes {opt.soloSNPbarcodes}: '-' is not a barcode")
            self.names = names

    def add(self, al, info: dict, ids, filt=None) -> np.ndarray:
        """One batch: info from Solo.add, ids the input index of each read (cupy), filt its QC-fail marks (cupy
        int32, None: none). Returns, per row of info, whether the read has a site (numpy bool)."""
        import cupy as cp

        n = len(al.reads)
        rows = info["rows"]
        m = int(rows.size)
        keep = cp.zeros(n, dtype=cp.uint8)
        match = cp.asarray(info["match"])
        keep[rows] = (match >= 0).astype(cp.uint8)
        nhit = cp.zeros(n, dtype=cp.uint32)
        grid = ((n + BLOCK - 1) // BLOCK,)
        o = self.opt
        filt = cp.zeros(n, dtype=cp.int32) if filt is None else cp.ascontiguousarray(filt, dtype=cp.int32)
        args = (np.int32(n), al.res, al.slots.slotptr, al.reads.R0, al.reads.R2, al.reads.roff, keep, filt,
                self.d_sites, np.uint32(self.n_sites), np.uint32(o.soloSNPminMAPQ), np.uint32(o.soloSNPminLEN),
                np.int64(o.outSAMmultNmax), nhit)
        K.kernel("snp_hits")(grid, (BLOCK,), (*args, 0, 0, 0, 0, 0))
        total = int(nhit.sum())
        has = np.zeros(m, dtype=bool)
        if total == 0:
            return has
        hoff = cp.cumsum(nhit.astype(cp.uint64)) - nhit.astype(cp.uint64)
        hsite = cp.empty(total, dtype=cp.uint32)
        hbase = cp.empty(total, dtype=cp.uint8)
        hk1 = cp.empty(total, dtype=cp.uint64)
        hm = cp.empty(total, dtype=cp.uint32)
        K.kernel("snp_hits")(grid, (BLOCK,), (*args, hoff, hsite, hbase, hk1, hm))
        t = cp.repeat(cp.arange(n, dtype=cp.int64), nhit.astype(cp.int64))
        # per row of the batch: STARsolo's barcode (row of info), for the deduplication within the batch
        pos = cp.full(n, -1, dtype=cp.int64)
        pos[rows] = cp.arange(m, dtype=cp.int64)
        p = pos[t]
        cb = cp.asarray(info["cb"])[p]
        mt = match[p]
        iread = ids[t].astype(cp.uint64)
        # reads with several 1MM matches: no barcode yet, kept apart
        cell = cp.where(mt > 1, -1 - iread.astype(cp.int64), cb)
        umi = cp.asarray(info["umi"]).astype(cp.int64)[p]
        gene = cp.asarray(info["gene"])[p]
        # the record's place in the sorted BAM: (refID, pos), then (iRead, its index among the read's records)
        kk = hk1
        k2 = (iread << cp.uint64(32)) | (hm.astype(cp.uint64) << cp.uint64(8))
        order = cp.lexsort(cp.stack([k2, kk, gene.astype(cp.uint64), umi.astype(cp.uint64),
                                     cell.astype(cp.uint64), hsite.astype(cp.uint64)]))
        s_site, s_cell, s_umi, s_gene = hsite[order], cell[order], umi[order], gene[order]
        first = cp.ones(total, dtype=cp.bool_)
        first[1:] = ((s_site[1:] != s_site[:-1]) | (s_cell[1:] != s_cell[:-1]) | (s_umi[1:] != s_umi[:-1]) |
                     (s_gene[1:] != s_gene[:-1]))
        sel = order[first]
        self.parts.append((hsite[sel].get(), k2[sel].get(), kk[sel].get(), hbase[sel].get()))
        self.stats["read_sites"] += total
        hp = cp.zeros(m, dtype=cp.bool_)
        hp[p] = True
        has = hp.get()
        self.stats["reads"] += int(has.sum())
        return has

    def write(self, outdir, tags, solo) -> dict:
        """The cellsnp-lite files in outdir; tags: ReadBarcodes.resolve's (iread, cb, ub). The hits are counted on
        the GPU, in ranges of sites when they do not fit (each site is counted on its own)."""
        import cupy as cp

        from .solo import ROWS_TEXT_CHUNK, KeyRows, in_ranges

        o = self.opt
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        t_iread, t_cb, t_ub = tags
        d_iread = cp.asarray(t_iread)
        rows = KeyRows(self.parts, 4)  # (site, k2, k1, base)
        listed = None
        if self.names is not None:  # barcode -> cell (names that are not a barcode of cbL bases match no read)
            vals = np.array([v for v in (_encode(x, solo.cbL) for x in self.names) if v is not None], dtype=np.int64)
            listed = cp.asarray(np.sort(vals))
        ref_all = _base_code(self.sites["ref"])[self.order]
        alt_all = _base_code(self.sites["alt"])[self.order]
        ns = self.n_sites

        def count(lo, hi):
            """The sites [lo, hi) (all: lo None): their base counts, calls and (site, cell barcode, AD, DP, OTH) of
            the kept ones, on the host, and the barcodes with a hit."""
            s0, s1 = (0, ns) if lo is None else (lo, min(hi, ns))
            site, k2, k1, base = rows.gpu(lo, hi)
            site, base = site.astype(cp.int64), base.astype(cp.int64)
            cb = ub = site
            if site.size:
                iread = (k2 >> cp.uint64(32)).astype(cp.uint32)
                j = cp.minimum(cp.searchsorted(d_iread, iread), max(d_iread.size - 1, 0))
                if not bool((d_iread[j] == iread).all()):
                    raise RuntimeError("--soloSNPsites: a read without its barcode")
                jh = j.get()
                cb, ub = cp.asarray(t_cb[jh]), cp.asarray(t_ub[jh])
                del iread, j, jh
            present = cp.unique(cb[cb >= 0]).get()
            if listed is not None and listed.size:
                j = cp.minimum(cp.searchsorted(listed, cb), listed.size - 1)
                cb = cp.where(listed[j] == cb, cb, -1)
            elif listed is not None:
                cb = cp.full(cb.size, -1, dtype=cp.int64)
            k = cb >= 0
            site, cb, ub, k1, k2, base = site[k], cb[k], ub[k], k1[k], k2[k], base[k]
            # one count per (site, cell, UB): the first record in the sorted BAM (k1, then the read and its record)
            if site.size:
                order = cp.lexsort(cp.stack([k2, k1, ub.astype(cp.uint64), cb.astype(cp.uint64),
                                             site.astype(cp.uint64)]))
                site, cb, ub, base = site[order], cb[order], ub[order], base[order]
                del order
            del k1, k2
            first = cp.ones(site.size, dtype=cp.bool_)
            first[1:] = (site[1:] != site[:-1]) | (cb[1:] != cb[:-1]) | (ub[1:] != ub[:-1])
            site, cb, base = site[first], cb[first], base[first]
            if site.size:
                bc = cp.bincount((site - s0) * 5 + base, minlength=(s1 - s0) * 5)[: (s1 - s0) * 5]
                bc = bc.reshape(s1 - s0, 5).get().astype(np.int64)
            else:
                bc = np.zeros((s1 - s0, 5), dtype=np.int64)
            kept, ref, alt = _calls(bc, ref_all[s0:s1], alt_all[s0:s1], o.soloSNPminCOUNT, o.soloSNPminMAF)
            # per (site, cell): AD, DP and OTH of the kept sites
            d_ref, d_alt, d_kept = (cp.asarray(x) for x in (ref, alt, kept))
            ls = site - s0
            k = d_kept[ls]
            site, cb, base, ls = site[k], cb[k], base[k], ls[k]
            out = (np.zeros(0, np.int64),) * 5
            if site.size:
                is_alt = base == d_alt[ls]
                is_ref = base == d_ref[ls]
                order = cp.lexsort(cp.stack([cb, site]))
                site, cb, is_alt, is_ref = site[order], cb[order], is_alt[order], is_ref[order]
                new = cp.ones(site.size, dtype=cp.bool_)
                new[1:] = (site[1:] != site[:-1]) | (cb[1:] != cb[:-1])
                inv = cp.cumsum(new) - 1
                m = int(inv[-1]) + 1
                AD = cp.bincount(inv, weights=is_alt.astype(cp.float64), minlength=m).astype(cp.int64)
                DP = cp.bincount(inv, weights=(is_alt | is_ref).astype(cp.float64), minlength=m).astype(cp.int64)
                OTH = cp.bincount(inv, minlength=m).astype(cp.int64) - DP
                first = cp.flatnonzero(new)
                out = (site[first].get(), cb[first].get(), AD.get(), DP.get(), OTH.get())
            return bc, kept, ref, alt, out, present

        parts = in_ranges(count, np.arange(ns, dtype=np.int64))
        rows = None  # (the hits)
        bc = np.concatenate([x[0] for x in parts]) if parts else np.zeros((0, 5), np.int64)
        kept, ref, alt = (np.concatenate([x[k] for x in parts]) for k in (1, 2, 3))
        site, cbv, AD, DP, OTH = (np.concatenate([x[4][k] for x in parts]) for k in range(5))
        # the cells: the barcode list, or every barcode with a hit, sorted
        if self.names is not None:
            names = self.names
            vals = np.array([_encode(x, solo.cbL) if _encode(x, solo.cbL) is not None else -1 for x in names],
                            dtype=np.int64)
            o2 = np.argsort(vals, kind="stable")
            ce = o2[np.searchsorted(vals[o2], cbv)] if cbv.size else cbv
        else:
            present = np.unique(np.concatenate([x[5] for x in parts])) if parts else np.zeros(0, np.int64)
            names = _decode(present.astype(np.uint64), solo.cbL)
            ce = np.searchsorted(present, cbv)
        del parts
        tc = bc.sum(axis=1)
        # the kept sites in input order, numbered from 0
        kept_rows = np.flatnonzero(kept)
        input_row = self.order[kept_rows]
        rank = np.argsort(input_row, kind="stable")
        new_index = np.zeros(ns, dtype=np.int64)
        new_index[kept_rows[rank]] = np.arange(kept_rows.size)
        st = new_index[site]
        o2 = _lexsort2(ce, st)
        st, ce, AD, DP, OTH = st[o2] + 1, ce[o2] + 1, AD[o2], DP[o2], OTH[o2]
        ks = kept_rows[rank]
        rows_in = input_row[rank]
        s_ad = bc[ks, alt[ks].astype(np.int64)]
        s_dp = s_ad + bc[ks, ref[ks].astype(np.int64)]
        letters = np.array(list("ACGTN"))
        sub = self.sites.iloc[rows_in]
        lines = (sub["chrom"].astype(str) + "\t" + sub["pos"].astype(str) + "\t.\t" + letters[ref[ks]] + "\t" +
                 letters[alt[ks]] + "\t.\tPASS\tAD=" + s_ad.astype(str) + ";DP=" + s_dp.astype(str) + ";OTH=" +
                 (tc[ks] - s_dp).astype(str))
        with open(outdir / "cellSNP.base.vcf", "w") as fh:
            fh.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
            fh.write("\n".join(lines) + ("\n" if len(lines) else ""))
        (outdir / "cellSNP.samples.tsv").write_text("".join(x + "\n" for x in names))
        for name, v in (("AD", AD), ("DP", DP), ("OTH", OTH)):
            nz = np.flatnonzero(v > 0)
            with open(outdir / f"cellSNP.tag.{name}.mtx", "wb") as fh:
                fh.write(b"%%MatrixMarket matrix coordinate integer general\n%\n")
                fh.write(f"{kept_rows.size}\t{len(names)}\t{nz.size}\n".encode())
                for i in range(0, nz.size, ROWS_TEXT_CHUNK):  # (formatted on the GPU, a block at a time)
                    z = nz[i : i + ROWS_TEXT_CHUNK]
                    fh.write(rows_text([st[z], ce[z], v[z]], "\t"))
        return {"sites": self.n_sites_in, "sites_on_contigs": self.n_found, "sites_kept": int(kept_rows.size),
                "cells": len(names), **self.stats}
