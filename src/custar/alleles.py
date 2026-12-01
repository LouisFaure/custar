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
                self.multi.append((iread[j], info["mcb"][pos], info["mq"][pos], match[j]))

    def resolve(self, solo):
        """(iread sorted, cb, ub): per read kept, its CB (the barcode as 2 bits per base, -1: "-") and UB (the UMI,
        -1: "-"). Reads not kept have neither."""
        import cupy as cp

        if not self.parts:
            z = np.zeros(0, dtype=np.int64)
            return z.astype(np.uint32), z, z
        iread = cp.asarray(np.concatenate([p[0] for p in self.parts]))
        order = cp.argsort(iread)
        iread = iread[order]
        code, umi, gene = (cp.asarray(np.concatenate([p[k] for p in self.parts]))[order] for k in (1, 2, 3))
        self.parts = []
        code = code.astype(cp.int64)
        if solo.wl_yes:
            exact = cp.asarray(solo.exact_cnt)
            idx = cp.where(code >= 0, code, -1)
            one = cp.flatnonzero(code <= -2)
            if one.size:
                w = -2 - code[one]
                idx[one] = cp.where(exact[w] > 0, w, -1)  # (a single 1MM match counts with exact reads only)
            del one
            if self.multi:
                k3 = max(x[1].shape[1] for x in self.multi)
                mi = np.concatenate([x[0] for x in self.multi])
                cand = np.concatenate([np.pad(x[1], ((0, 0), (0, k3 - x[1].shape[1]))) for x in self.multi])
                qual = np.concatenate([np.pad(x[2], ((0, 0), (0, k3 - x[2].shape[1]))) for x in self.multi])
                nm = np.concatenate([x[3] for x in self.multi]).astype(np.int64)
                self.multi = []
                j = cp.searchsorted(iread, cp.asarray(mi))
                best, accept = resolve_multi(np.maximum(cand, 0), qual.astype(np.int64), nm, solo.exact_cnt)
                idx[j[cp.asarray(accept)]] = cp.asarray(best[accept])
            cb = cp.where(idx >= 0, cp.asarray(solo.wl.astype(np.int64))[cp.maximum(idx, 0)], -1)
        else:
            # no whitelist: the barcodes STARsolo counted in the UB feature have one, the others "-" (STAR's
            # SoloReadFeature::inputRecords, its tentative whitelist)
            bwl = cp.asarray((solo.ub_wl if solo.ub_wl is not None else np.zeros(0)).astype(np.int64))
            if bwl.size:
                idx = cp.minimum(cp.searchsorted(bwl, code), bwl.size - 1)
                idx = cp.where(bwl[idx] == code, idx, -1)
            else:
                idx = cp.full(code.size, -1, dtype=cp.int64)
            cb = cp.where(idx >= 0, code, -1)
        del code
        ub = cp.where(idx >= 0, umi.astype(cp.int64), -1)
        counted = cp.flatnonzero((idx >= 0) & (gene >= 0))
        t = solo.ub_table
        if t is not None and counted.size and len(t):
            ub[counted] = _lookup_ub(cp.asarray(t), idx[counted], gene[counted].astype(cp.int64),
                                     umi[counted].astype(cp.int64))
        return iread.get(), cb.get(), ub.get()


def _lookup_ub(t, cb, gene, umi):
    """The corrected UMI of each (cb, gene, umi) in the UB table (cupy rows (cb, gene, umi, corrected), sorted)."""
    import cupy as cp

    g = (t[:, 0] << 24) | t[:, 1]  # cb index < 2^39, gene < 2^24
    new = cp.ones(len(t), dtype=cp.bool_)
    new[1:] = g[1:] != g[:-1]
    gstart = cp.flatnonzero(new)
    keys = g[gstart]
    rank = cp.cumsum(new) - 1
    comb = (rank.astype(cp.uint64) << cp.uint64(32)) | t[:, 2].astype(cp.uint64)
    q = (cb << 24) | gene
    r = cp.searchsorted(keys, q)
    if not bool((keys[cp.minimum(r, keys.size - 1)] == q).all()):
        raise RuntimeError("UB: a counted read's (cell, gene) is not in the UMI table")
    qc = (r.astype(cp.uint64) << cp.uint64(32)) | umi.astype(cp.uint64)
    i = cp.searchsorted(comb, qc)
    if not bool((comb[cp.minimum(i, comb.size - 1)] == qc).all()):
        raise RuntimeError("UB: a counted read's UMI is not in the UMI table")
    return t[i, 3]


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
        """The cellsnp-lite files in outdir; tags: ReadBarcodes.resolve's (iread, cb, ub)."""
        import cupy as cp

        o = self.opt
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        t_iread, t_cb, t_ub = (cp.asarray(x) for x in tags)
        if self.parts:
            site, k2, k1, base = (cp.asarray(np.concatenate([x[k] for x in self.parts])) for k in range(4))
        else:
            site = k2 = k1 = base = cp.zeros(0, dtype=cp.uint64)
        self.parts = []
        site, base = site.astype(cp.int64), base.astype(cp.int64)
        if site.size:
            iread = (k2 >> cp.uint64(32)).astype(cp.uint32)
            j = cp.minimum(cp.searchsorted(t_iread, iread), max(t_iread.size - 1, 0))
            if not bool((t_iread[j] == iread).all()):
                raise RuntimeError("--soloSNPsites: a read without its barcode")
            cb, ub = t_cb[j], t_ub[j]
            del iread, j
        else:
            cb = ub = site
        # the cells: the barcode list, or every barcode with a read at a site
        if o.soloSNPbarcodes != "-":
            names = [x.strip() for x in _read_lines(o.soloSNPbarcodes) if x.strip()]
            if len(set(names)) != len(names):
                raise ValueError(f"--soloSNPbarcodes {o.soloSNPbarcodes}: duplicate barcodes")
            # barcode -> cell (names that are not a barcode of cbL bases match no read)
            vals, cells = [], []
            for i, nm in enumerate(names):
                v = _encode(nm, solo.cbL)
                if v is not None:
                    vals.append(v)
                    cells.append(i)
            vals = np.array(vals, dtype=np.int64)
            o2 = np.argsort(vals)
            d_vals, d_cells = cp.asarray(vals[o2]), cp.asarray(np.array(cells, dtype=np.int64)[o2])
            if d_vals.size:
                j = cp.minimum(cp.searchsorted(d_vals, cb), d_vals.size - 1)
                cell = cp.where((cb >= 0) & (d_vals[j] == cb), d_cells[j], -1)
            else:
                cell = cp.full(cb.size, -1, dtype=cp.int64)
        else:
            present = cp.unique(cb[cb >= 0])
            names = _decode(present.get().astype(np.uint64), solo.cbL)
            cell = cp.where(cb >= 0, cp.searchsorted(present, cp.maximum(cb, 0)), -1)
        nc = max(len(names), 1)
        k = cell >= 0
        site, cell, ub, k1, k2, base = site[k], cell[k], ub[k], k1[k], k2[k], base[k]
        # one count per (site, cell, UB): the first record in the sorted BAM (k1, then the read and its record)
        order = cp.lexsort(cp.stack([k2, k1, ub.astype(cp.uint64), cell.astype(cp.uint64), site.astype(cp.uint64)]))
        site, cell, ub, base = site[order], cell[order], ub[order], base[order]
        first = cp.ones(site.size, dtype=cp.bool_)
        first[1:] = (site[1:] != site[:-1]) | (cell[1:] != cell[:-1]) | (ub[1:] != ub[:-1])
        site, cell, base = site[first], cell[first], base[first]
        ns = self.n_sites
        bc = cp.zeros(ns * 5, dtype=cp.int64)
        cp.add.at(bc, site * 5 + base, 1)
        bc = bc.reshape(ns, 5).get()
        tc = bc.sum(axis=1)
        _, inf_alt = _infer_allele(bc)
        kept = (tc >= o.soloSNPminCOUNT) & (tc > 0) & ~(bc[np.arange(ns), inf_alt] < tc * o.soloSNPminMAF)
        ref = _base_code(self.sites["ref"])[self.order]
        alt = _base_code(self.sites["alt"])[self.order]
        inf_ref, inf_alt = _infer_allele(bc)
        no_ref = ref < 0
        ref = np.where(no_ref, inf_ref, ref).astype(np.int8)
        alt = np.where(no_ref, inf_alt, np.where(alt < 0, _infer_alt(bc, ref), alt)).astype(np.int8)
        # per (site, cell): AD, DP and OTH of the kept sites
        d_ref, d_alt, d_kept = cp.asarray(ref), cp.asarray(alt), cp.asarray(kept)
        sc = site * nc + cell
        is_alt = base == d_alt[site]
        is_ref = base == d_ref[site]
        k = d_kept[site]
        sc, is_alt, is_ref = sc[k], is_alt[k], is_ref[k]
        usc, inv = cp.unique(sc, return_inverse=True)
        AD = cp.bincount(inv, weights=is_alt.astype(cp.float64), minlength=usc.size).astype(cp.int64)
        DP = cp.bincount(inv, weights=(is_alt | is_ref).astype(cp.float64), minlength=usc.size).astype(cp.int64)
        OTH = cp.bincount(inv, minlength=usc.size).astype(cp.int64) - DP
        # the kept sites in input order, numbered from 0
        kept_rows = np.flatnonzero(kept)
        input_row = self.order[kept_rows]
        rank = np.argsort(input_row, kind="stable")
        new_index = np.zeros(ns, dtype=np.int64)
        new_index[kept_rows[rank]] = np.arange(kept_rows.size)
        st = cp.asarray(new_index)[usc // nc]
        ce = usc % nc
        o2 = cp.lexsort(cp.stack([ce, st]))
        st, ce, AD, DP, OTH = st[o2] + 1, ce[o2] + 1, AD[o2], DP[o2], OTH[o2]
        ks = kept_rows[rank]
        rows = input_row[rank]
        s_ad = bc[ks, alt[ks].astype(np.int64)]
        s_dp = s_ad + bc[ks, ref[ks].astype(np.int64)]
        letters = np.array(list("ACGTN"))
        sub = self.sites.iloc[rows]
        lines = (sub["chrom"].astype(str) + "\t" + sub["pos"].astype(str) + "\t.\t" + letters[ref[ks]] + "\t" +
                 letters[alt[ks]] + "\t.\tPASS\tAD=" + s_ad.astype(str) + ";DP=" + s_dp.astype(str) + ";OTH=" +
                 (tc[ks] - s_dp).astype(str))
        with open(outdir / "cellSNP.base.vcf", "w") as fh:
            fh.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
            fh.write("\n".join(lines) + ("\n" if len(lines) else ""))
        (outdir / "cellSNP.samples.tsv").write_text("".join(x + "\n" for x in names))
        for name, v in (("AD", AD), ("DP", DP), ("OTH", OTH)):
            nz = v > 0
            with open(outdir / f"cellSNP.tag.{name}.mtx", "wb") as fh:
                fh.write(b"%%MatrixMarket matrix coordinate integer general\n%\n")
                fh.write(f"{kept_rows.size}\t{len(names)}\t{int(nz.sum())}\n".encode())
                if bool(nz.any()):
                    fh.write(rows_text([st[nz], ce[nz], v[nz]], "\t"))
        return {"sites": self.n_sites_in, "sites_on_contigs": self.n_found, "sites_kept": int(kept_rows.size),
                "cells": len(names), **self.stats}
