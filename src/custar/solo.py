"""STARsolo (--soloType Droplet / CB_UMI_Simple, --soloFeatures Gene SJ GeneFull): the cell barcodes and UMIs of the
reads, their genes or junctions, then the UMIs collapsed per cell and feature into the matrices of Solo.out/, as STAR
2.7.2a."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import _kernels as K
from .align import BLOCK

BAR_STATS = ["nNinBarcode", "nUMIhomopolymer", "nTooMany", "nNoMatch"]
FEAT_STATS = ["nUnmapped", "nNoFeature", "nAmbigFeature", "nAmbigFeatureMultimap", "nTooMany", "nNoExactMatch",
              "nExactMatch", "nMatch", "nCellBarcodes", "nUMIs"]
NT = {c: i for i, c in enumerate("ACGT")}


def _encode(seq: str) -> int | None:
    v = 0
    for c in seq.upper():
        if c not in NT:
            return None
        v = (v << 2) | NT[c]
    return v


ROWS_TEXT_CHUNK = 1 << 24  # matrix rows formatted at once on the GPU
FEATURES = ["Gene", "SJ", "GeneFull"]  # ParametersSolo::featureNames, the featureType of each
MATRIX = {"Gene": 3, "SJ": 4, "GeneFull": 5}  # its matrix in --soloOutFileNames


class Solo:
    def __init__(self, opt, tr_db, gene_ids, gene_names, gdir=None):
        import cupy as cp

        if opt.soloType not in ("Droplet", "CB_UMI_Simple"):
            raise ValueError("--soloType: None, Droplet or CB_UMI_Simple")
        self.features = list(dict.fromkeys(opt.soloFeatures))
        if not set(self.features) <= set(FEATURES):
            raise ValueError("--soloFeatures: Gene, SJ, GeneFull")
        self.cbS, self.cbL = opt.soloCBstart, opt.soloCBlen
        self.umiS, self.umiL = opt.soloUMIstart, opt.soloUMIlen
        if self.umiL > 16 or self.cbL > 31:
            raise ValueError("--soloUMIlen at most 16, --soloCBlen at most 31")
        self.bL = self.cbL + self.umiL if opt.soloBarcodeReadLength == 1 else opt.soloBarcodeReadLength
        self.strand = {"Unstranded": -1, "Forward": 0, "Reverse": 1}[opt.soloStrand]
        cols = {"1MM_NotCollapsed": 0, "1MM_All": 1, "1MM_Directional": 2}
        self.dedup = [cols[x] for x in opt.soloUMIdedup]
        self.dedup_names = list(opt.soloUMIdedup)
        self.formats = set(opt.soloOutFormat)
        if not self.formats or not self.formats <= {"MTX", "h5ad"}:
            raise ValueError("--soloOutFormat: MTX (STAR's files), h5ad, or both")
        if "h5ad" in self.formats:  # (before the alignment, not at the end of the run)
            import importlib.util

            if not all(importlib.util.find_spec(m) for m in ("anndata", "h5py")):
                raise ValueError("--soloOutFormat h5ad: needs anndata and h5py (pip install 'custar[h5ad]')")
        self.out = list(opt.soloOutFileNames)
        if opt.soloCBwhitelist == "-":
            raise ValueError("--soloCBwhitelist is not defined (a file, or None)")
        self.wl_yes = opt.soloCBwhitelist != "None"
        wl = np.zeros(0, dtype=np.uint64)
        if self.wl_yes:
            data = Path(opt.soloCBwhitelist).read_bytes()
            raw = np.frombuffer(data, dtype=np.uint8)
            w = self.cbL + 1
            if raw.size % w == 0 and raw.size and (raw[self.cbL :: w] == 10).all():  # one barcode per line
                b = raw.reshape(-1, w)[:, : self.cbL]
            else:
                words = data.split()
                if any(len(x) != self.cbL for x in words):
                    raise ValueError(f"CB whitelist {opt.soloCBwhitelist}: barcodes of another length than {self.cbL}")
                b = np.frombuffer(b"".join(words), dtype=np.uint8).reshape(-1, self.cbL)
            lut = np.full(256, 4, dtype=np.uint64)
            for i, c in enumerate(b"ACGT"):
                lut[c] = i
                lut[c + 32] = i  # lower case
            codes = lut[b]
            keep = (codes < 4).all(axis=1)  # STAR skips the barcodes with other letters
            v = np.zeros(int(keep.sum()), dtype=np.uint64)
            for i in range(self.cbL):
                v = (v << np.uint64(2)) | codes[keep, i]
            wl = v
        wl = np.sort(wl)
        self.wl = wl[np.concatenate([[True], wl[1:] != wl[:-1]])] if wl.size else wl
        self.d_wl = cp.asarray(self.wl if self.wl.size else np.zeros(1, np.uint64))
        self.exact = cp.zeros(max(self.wl.size, 1), dtype=cp.uint32)
        self.bar_stats = cp.zeros(4, dtype=cp.uint64)
        self.tr = tr_db
        self.gene_ids, self.gene_names = gene_ids, gene_names
        # per feature: its stats, and the records (cb, f1, f2, umi) of exact and one-mismatch barcodes, and
        # (f1, f2, umi, cbs, quals) of several; f1 the gene (f2 0), or the junction's start and gap
        self.feat = {f: np.zeros(len(FEAT_STATS), dtype=np.int64) for f in [*self.features, "_ub"]}
        # ("_ub": Gene as STAR >= 2.7.3a classifies the reads, for the UB tag only, when it differs from 2.7.2a's)
        self.rec = {f: {"exact": [], "one": [], "multi": []} for f in [*self.features, "_ub"]}
        self.mult_nmax = opt.outSAMmultNmax
        self.qs_add = opt.outQSconversionAdd
        if "GeneFull" in self.features:
            self._gene_full(Path(gdir), len(gene_ids))
        # the feature whose UMI correction gives the UB tag (STAR >= 2.7.3a: the first of --soloFeatures)
        self.ub_feature = self.features[0]
        self.ub_table = None  # set by write(): rows (cb index, gene, umi, corrected umi), sorted
        self.ub_wl = None  # the barcodes indexed by the cb column of ub_table (the whitelist, or the UB feature's)
        self.ub_needed = False  # build ub_table (CB / UB tags, --soloSNPsites)
        self.ub_own = False  # the UB table from the "_ub" records
        self.exact_cnt = None

    def _gene_full(self, gdir: Path, n_ge: int) -> None:
        """Transcriptome's geneFull: the extent of each gene from exonGeTrInfo.tab, sorted by (start, end)."""
        import cupy as cp

        tok = (gdir / "exonGeTrInfo.tab").read_text().split()
        ex = np.array(tok[1:], dtype=np.uint64).reshape(int(tok[0]), 5)
        s = np.full(n_ge, np.iinfo(np.uint64).max, dtype=np.uint64)
        e = np.zeros(n_ge, dtype=np.uint64)
        st = np.zeros(n_ge, dtype=np.uint8)
        g = ex[:, 3].astype(np.int64)
        np.minimum.at(s, g, ex[:, 0])
        np.maximum.at(e, g, ex[:, 1])
        st[g] = ex[:, 2].astype(np.uint8)  # the last exon's
        order = np.lexsort((e, s))  # qsort on (start, end): glibc's mergesort, stable
        s, e, st = s[order], e[order], st[order]
        emax = np.maximum.accumulate(e)
        self.gf = tuple(cp.asarray(x) for x in (s, e, emax, order.astype(np.uint32), st))

    def add(self, al, batch_bc, nTr_of, allow: int) -> dict:
        """One batch: batch_bc holds the barcode reads (one per read of al). Returns the barcode of each read STARsolo
        saw (``rows``, the rows of al): ``match`` (-1 none, 0 exact, 1 one 1MM match, more: several), ``cb`` (the
        whitelist index for 0 and 1, the barcode itself without a whitelist), ``umi``, ``gene`` (the read's gene in
        the UB feature when it counts there, else -1), ``mapped``, and for the reads with several matches (``mm``,
        their positions in rows) the candidates ``mcb`` and their base qualities ``mq``."""
        import cupy as cp

        n = len(al.reads)
        lens = batch_bc.lengths
        if int(cp.count_nonzero(lens != self.bL)):
            raise ValueError(f"the barcode read length is not {self.bL} (--soloBarcodeReadLength)")
        from .align import struct_sizes

        ut = al.res.view(cp.int32).reshape(n, struct_sizes()["ReadRes"] // 4)[:, 0]
        # held for BySJout stage 2: not yet; chimeric reads of WithinBAM: never (no outputAlignments)
        rows = cp.flatnonzero((ut != -3) & (ut > -9)).astype(cp.int64)
        m = int(rows.size)
        match = cp.empty(m, dtype=cp.int32)
        cb = cp.empty(m, dtype=cp.int64)
        umi = cp.empty(m, dtype=cp.uint32)
        k3 = 3 * self.cbL
        mcb = cp.empty(m * k3, dtype=cp.int64)
        mq = cp.empty(m * k3, dtype=cp.uint8)
        K.kernel("solo_barcodes")(((m + BLOCK - 1) // BLOCK,), (BLOCK,),
                                  (np.int32(m), batch_bc.seqs, batch_bc.offsets.astype(cp.int64)[rows],
                                   lens.astype(cp.int32)[rows], batch_bc.quals, self.d_wl,
                                   np.uint64(self.wl.size if self.wl_yes else 0), np.int32(self.cbS),
                                   np.int32(self.cbL), np.int32(self.umiS), np.int32(self.umiL), match, cb, umi, mcb,
                                   mq, self.bar_stats, self.exact))
        grid = ((n + BLOCK - 1) // BLOCK,)
        ng = cp.zeros(n, dtype=cp.int32)
        gene = cp.zeros(n, dtype=cp.uint32)
        t = self.tr
        K.kernel("solo_genes")(grid, (BLOCK,),
                               (np.int32(n), al.res, al.slots.slotptr, al.reads.R0, al.reads.R2, al.reads.roff,
                                al.reads.Lread, al.reads.rlen0, al.reads.rlen1, t.trS, t.trE, t.trEmax, t.trExI,
                                t.trExN, t.trStr, t.exSE, t.exLenCum, t.trGene, np.uint32(t.n_tr), np.int32(allow),
                                np.int32(0), np.int32(self.strand), ng, gene))
        # the "_ub" records, for the UB tag only, when STAR >= 2.7.3a counts the UB feature otherwise than 2.7.2a:
        # it classifies the reads into genes with every alignment and no transcriptome ban, and converts the
        # qualities of the barcode reads (--outQSconversionAdd). ub_own: their genes, None for the UB feature's
        ub_own = None
        own_genes = self.ub_feature == "Gene" and (allow != 3 or self.mult_nmax >= 0)
        if self.ub_needed and (own_genes or self.qs_add):
            self.ub_own = True
        if self.ub_needed and own_genes:
            ng2 = cp.zeros(n, dtype=cp.int32)
            gene2 = cp.zeros(n, dtype=cp.uint32)
            K.kernel("solo_genes")(grid, (BLOCK,),
                                   (np.int32(n), al.res, al.slots.slotptr, al.reads.R0, al.reads.R2, al.reads.roff,
                                    al.reads.Lread, al.reads.rlen0, al.reads.rlen1, t.trS, t.trE, t.trEmax, t.trExI,
                                    t.trExN, t.trStr, t.exSE, t.exLenCum, t.trGene, np.uint32(t.n_tr), np.int32(3),
                                    np.int32(1), np.int32(self.strand), ng2, gene2))
            ub_own = (ng2[rows].get(), gene2[rows].get())
        match, cb, umi = match.get(), cb.get(), umi.get()
        ntr = nTr_of[rows].get()
        has = match >= 0
        ng_h, gene_h = ng[rows].get(), gene[rows].get()
        mm_rows = np.flatnonzero(has & (match > 1))  # the reads with several 1MM whitelist matches
        mcb_h = mq_h = None
        if mm_rows.size:
            mcb_h = mcb.reshape(m, k3)[cp.asarray(mm_rows)].get()
            mq_h = mq.reshape(m, k3)[cp.asarray(mm_rows)].get()

        ub_gene = np.full(m, -1, dtype=np.int64)
        fres = {}  # the genes of each feature
        for f in self.features + (["_ub"] if self.ub_own else []):
            st = self.feat[f]
            rec = self.rec[f]
            # SoloReadFeature::record, for the reads with a barcode
            st[0] += int((has & (ntr == 0)).sum())
            mapped = has & (ntr > 0)
            if f in ("Gene", "GeneFull", "_ub"):
                if f == "Gene":
                    fng, fgene = ng_h, gene_h
                elif f == "_ub":
                    fng, fgene = ub_own if ub_own is not None else fres[self.ub_feature]
                else:
                    g2 = cp.zeros(n, dtype=cp.int32)
                    ge2 = cp.zeros(n, dtype=cp.uint32)
                    K.kernel("solo_genefull")(grid, (BLOCK,), (np.int32(n), al.res, al.slots.slotptr, *self.gf,
                                                               np.int32(len(self.gene_ids)), np.int32(self.strand),
                                                               g2, ge2))
                    fng, fgene = g2[rows].get(), ge2[rows].get()
                fres[f] = (fng, fgene)
                st[1] += int((mapped & (fng == 0)).sum())
                st[2] += int((mapped & (fng > 1)).sum())
                st[3] += int((mapped & (fng > 1) & (ntr > 1)).sum())
                ok = mapped & (fng == 1)
                idx = np.flatnonzero(ok)
                f1 = fgene[idx].astype(np.int64)
                if f == ("_ub" if self.ub_own else self.ub_feature):
                    ub_gene[idx] = f1
                f2 = np.zeros(idx.size, dtype=np.int64)
                rd = idx
            else:  # SJ
                st[3] += int((mapped & (ntr > 1)).sum())
                single = mapped & (ntr == 1)
                st[2] += int((single & (ng_h > 1)).sum())
                nsj = cp.zeros(n, dtype=cp.uint32)
                annot = cp.zeros(n, dtype=cp.uint8)
                sj = cp.zeros(n * 2 * 19, dtype=cp.uint64)
                K.kernel("solo_sj")(grid, (BLOCK,), (np.int32(n), al.res, al.slots.slotptr, nsj, annot, sj))
                nsj_h, annot_h = nsj[rows].get().astype(np.int64), annot[rows].get().astype(bool)
                cand = single & (ng_h <= 1)
                nofeat = cand & ((nsj_h == 0) | (annot_h & (ng_h == 0)))
                st[1] += int(nofeat.sum())
                ok = cand & ~nofeat
                idx = np.flatnonzero(ok)
                cnt = nsj_h[idx]
                rd = np.repeat(idx, cnt)
                k = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                sjh = sj.reshape(n, 19, 2)[rows[cp.asarray(rd)], cp.asarray(k)].get() if rd.size else \
                    np.zeros((0, 2), np.uint64)
                f1 = sjh[:, 0].astype(np.int64)
                f2 = sjh[:, 1].astype(np.int64)
            mt = match[rd]
            e = mt == 0
            rec["exact"].append(np.stack([cb[rd][e], f1[e], f2[e], umi[rd][e].astype(np.int64)], axis=1))
            o = mt == 1
            rec["one"].append(np.stack([cb[rd][o], f1[o], f2[o], umi[rd][o].astype(np.int64)], axis=1))
            mr = np.flatnonzero(mt > 1)
            if mr.size:
                pos = np.searchsorted(mm_rows, rd[mr])
                rec["multi"].append((f1[mr], f2[mr], umi[rd[mr]].astype(np.int64), mcb_h[pos], mq_h[pos],
                                     match[rd[mr]].astype(np.int64)))
        return {"rows": rows, "match": match, "cb": cb, "umi": umi, "gene": ub_gene, "mm": mm_rows, "mcb": mcb_h,
                "mq": mq_h, "mapped": (ut[rows] == -1).get()}

    def write(self, out_prefix: str, sj=None, g=None) -> None:
        """sj: the junctions of SJ.out.tab (start, gap), for --soloFeatures SJ; g: the genome (their chromosomes in
        the .h5ad files)."""
        self._g = g
        exact_cnt = self.exact.get()[: self.wl.size].astype(np.int64)
        self.exact_cnt = exact_cnt
        d = Path(f"{out_prefix}{self.out[0]}")
        d.mkdir(parents=True, exist_ok=True)
        wls = {}
        for f in self.features:  # in the order of --soloFeatures
            wls[f] = self._write_feature(f, out_prefix, exact_cnt, sj)
        if self.ub_own:
            self._count_feature("_ub", exact_cnt, sj)  # (its UB table only)
        # barcodes.tsv: written by Gene, or by each feature when Gene is not counted (without a whitelist, each
        # feature's barcodes are those it recorded: the last one's stay)
        wl = wls["Gene"] if "Gene" in wls else wls[self.features[-1]]
        if "Gene" in self.features:
            with open(f"{out_prefix}{self.out[0]}{self.out[1]}", "w") as fh:
                for gid, gname in zip(self.gene_ids, self.gene_names, strict=True):
                    fh.write(f"{gid}\t{gname if gname else gid}\n")
        _write_barcodes(f"{out_prefix}{self.out[0]}{self.out[2]}", wl, self.cbL)

    def _count_feature(self, f: str, exact_cnt, sj):
        """One feature's records sorted and collapsed on the GPU: (entries (cb, feature, n0, n1, n2) on the host, its
        barcodes, the number of features); its stats added, and the UB table set for the UB feature."""
        import cupy as cp

        feat = self.feat[f]
        rec = self.rec[f]
        if f == "SJ":
            keys = (np.asarray(sj["start"], dtype=np.int64) << 32) | np.asarray(sj["gap"], dtype=np.int64)
            order = np.argsort(keys, kind="stable")
            sk, so = cp.asarray(keys[order]), cp.asarray(order.astype(np.int64))

            def resolve(f1, f2):  # binarySearch2 in P.sjAll: the junction's line in SJ.out.tab, or -1
                k = (cp.asarray(f1, dtype=cp.int64) << 32) | cp.asarray(f2, dtype=cp.int64)
                if not sk.size:
                    return cp.full(k.size, -1, dtype=cp.int64)
                i = cp.minimum(cp.searchsorted(sk, k), sk.size - 1)
                return cp.where(sk[i] == k, so[i], -1)
            n_feat = int(len(sj))
        else:
            def resolve(f1, f2):
                return cp.asarray(f1, dtype=cp.int64)
            n_feat = len(self.gene_ids)

        wl = self.wl
        if not self.wl_yes:
            # no whitelist (SoloFeature::processRecords): the barcodes of this feature's records, sorted
            u = [cp.unique(cp.asarray(x[:, 0])) for x in rec["exact"] if len(x)]
            wl = cp.unique(cp.concatenate(u)).get().astype(np.uint64) if u else np.zeros(0, np.uint64)
            del u
        # several 1MM matches: the one whose posterior passes cbMinP (float arithmetic as STAR)
        mrec, n_toomany = None, 0
        if rec["multi"]:
            f1, f2, u, cbs, qs, nm = (np.concatenate(x) for x in zip(*rec["multi"], strict=True))
            fe = resolve(f1, f2).get()
            k = fe >= 0  # (records of an unknown junction are skipped)
            fe, u, cbs, qs, nm = fe[k], u[k], cbs[k], qs[k].astype(np.int64), nm[k]
            if f == "_ub" and self.qs_add:  # (STAR >= 2.7.3a converts the barcode qualities too, in readLoad)
                qs = np.clip(qs + self.qs_add, 33, 126)
            best, accept = resolve_multi(cbs, qs, nm, exact_cnt)
            n_toomany = int((~accept).sum())  # nTooMany
            mrec = np.stack([best[accept], fe[accept], u[accept]], axis=1)
        want_table = self.ub_needed and f == ("_ub" if self.ub_own else self.ub_feature) and f != "SJ"
        d_exact = cp.asarray(exact_cnt) if exact_cnt.size else cp.zeros(1, cp.int64)
        d_wl = None if self.wl_yes else cp.asarray(wl.astype(np.int64))

        # the records of each batch as columns (cb, f1, f2, umi), by ranges of barcodes
        rows = {}
        for kind in ("exact", "one"):
            rows[kind] = KeyRows([tuple(x[:, c] for c in range(4)) for x in rec[kind]], 4)
            rec[kind].clear()
        rows["multi"] = KeyRows([tuple(mrec[:, c] for c in range(3))] if mrec is not None else [], 3)

        def count(lo, hi):
            """The records whose barcode (whitelist index, or the barcode itself without a whitelist) is in
            [lo, hi) (all: lo None), sorted and collapsed: (entries on the host, UB table or None, stats)."""
            def take(kind):  # (cb, f1, f2, umi) records -> (cb, feature, umi) on the GPU
                cb, f1, f2, umi = rows[kind].gpu(lo, hi)
                return cp.stack([cb.astype(cp.int64), resolve(f1, f2), umi.astype(cp.int64)], axis=1)

            st = np.zeros(len(FEAT_STATS), dtype=np.int64)
            ex = take("exact")
            if d_wl is not None:
                ex[:, 0] = cp.searchsorted(d_wl, ex[:, 0])
            ex = ex[ex[:, 1] >= 0]
            st[6] = len(ex)  # nExactMatch
            one = take("one")
            good = d_exact[one[:, 0]] > 0 if one.size else cp.zeros(0, cp.bool_)
            st[5] = int((~good).sum())  # nNoExactMatch
            one = one[good]
            recs = [ex, one[one[:, 1] >= 0]]
            del ex, one, good
            if mrec is not None:
                recs.append(cp.stack([c.astype(cp.int64) for c in rows["multi"].gpu(lo, hi)], axis=1))
            allr = cp.concatenate(recs)
            del recs
            st[7] = len(allr)  # nMatch
            if len(allr):
                allr = allr[cp.lexsort(cp.stack([allr[:, 2], allr[:, 1], allr[:, 0]]))]
            if want_table:
                e, table = _collapse(allr, self.umiL, correct=True)
            else:
                e, table = _collapse(allr, self.umiL), None  # (cb, feature, n0, n1, n2)
            del allr
            st[9] = int(e[:, 3].sum()) if len(e) else 0  # nUMIs
            st[8] = int(cp.unique(e[:, 0]).size) if len(e) else 0  # nCellBarcodes
            return e.get(), table, st

        # all the records at once, or in ranges of barcodes when they do not fit on the GPU (the ranges hold
        # disjoint cells, so their rows follow each other in the sorted order)
        parts = in_ranges(count, np.arange(wl.size, dtype=np.int64) if self.wl_yes else wl.astype(np.int64))
        rec["multi"] = []
        rows = None  # (the host records)
        entries = np.concatenate([x[0] for x in parts]) if len(parts) > 1 else parts[0][0]
        for x in parts:
            feat += x[2]
        feat[4] += n_toomany
        if want_table:
            self.ub_table = np.concatenate([x[1] for x in parts]) if len(parts) > 1 else parts[0][1]
            self.ub_wl = wl  # (without a whitelist, the table's cells index this feature's barcodes)
        del parts
        return entries, wl, n_feat

    def _write_feature(self, f: str, out_prefix: str, exact_cnt, sj) -> np.ndarray:
        """One feature's matrix and stats; returns its barcodes (the whitelist, or the recorded ones without)."""
        feat = self.feat[f]
        entries, wl, n_feat = self._count_feature(f, exact_cnt, sj)
        with open(f"{out_prefix}{self.out[0]}{f}.stats", "w") as fh:
            fh.write(f"{'Barcodes:' + chr(10):>50}")
            for name, v in zip(BAR_STATS, self.bar_stats.get(), strict=True):
                fh.write(f"{name:>50}{int(v):>15}\n")
            fh.write(f"{f:>50}:\n")  # setw(50) << featureName << ":\n"
            for name, v in zip(FEAT_STATS, feat, strict=True):
                fh.write(f"{name:>50}{int(v):>15}\n")
        if "MTX" in self.formats:
            with open(f"{out_prefix}{self.out[0]}{self.out[MATRIX[f]]}", "w") as fh:
                fh.write("%%MatrixMarket matrix coordinate integer general\n%\n")
                fh.write(f"{n_feat} {wl.size} {len(entries)}\n")
                if len(entries):
                    fh.flush()
                    for i in range(0, len(entries), ROWS_TEXT_CHUNK):  # (formatted on the GPU, a block at a time)
                        e = entries[i : i + ROWS_TEXT_CHUNK]
                        cols = [e[:, 1] + 1, e[:, 0] + 1] + [e[:, 2 + c] for c in self.dedup]
                        fh.buffer.write(rows_text(cols, " "))
        if "h5ad" in self.formats:
            self._write_h5ad(f, out_prefix, entries, wl, n_feat, sj)
        return wl

    def _write_h5ad(self, f: str, out_prefix: str, entries, wl: np.ndarray, n_feat: int, sj) -> None:
        """Solo.out/<feature>.h5ad: cells (the barcodes with a count) x features, X the counts of the first
        --soloUMIdedup, the others as layers (custar.h5ad)."""
        import cupy as cp
        import pandas as pd

        from .h5ad import write_h5ad

        cb = entries[:, 0]  # (sorted by barcode, then feature)
        new = np.ones(len(entries), dtype=bool)
        new[1:] = cb[1:] != cb[:-1]
        start = np.flatnonzero(new)
        cells = cb[start]
        indptr = np.append(start, len(entries)).astype(np.int64)
        obs = pd.DataFrame(index=pd.Index(decode(wl[cells], self.cbL), name="barcode"))
        if f == "SJ":
            g = self._g
            s0 = np.asarray(sj["start"], dtype=np.int64)
            chrom = np.asarray(g.chr_bin_host)[s0 >> g.gChrBinNbits].astype(np.int64)
            cs = np.asarray(g.chr_start, dtype=np.int64)[chrom]
            motif = np.asarray(sj["motif"], dtype=np.int64)
            names = np.asarray(g.chr_names, dtype=object)[chrom]
            start1, end1 = s0 + 1 - cs, s0 + np.asarray(sj["gap"], dtype=np.int64) - cs
            var = pd.DataFrame({"chrom": names, "start": start1, "end": end1,
                                "strand": np.where(motif == 0, 0, (motif + 1) % 2 + 1), "motif": motif,
                                "annotated": np.asarray(sj["annot"], dtype=np.int64)},
                               index=pd.Index([f"{c}:{a}-{b}" for c, a, b in zip(names, start1, end1, strict=True)],
                                              name="junction"))
        else:
            var = pd.DataFrame({"gene_symbols": [n if n else i for i, n in zip(self.gene_ids, self.gene_names,
                                                                                strict=True)],
                                "feature_types": "Gene Expression"},
                               index=pd.Index(list(self.gene_ids), name="gene_ids"))
        values = {name: cp.asarray(entries[:, 2 + c].astype(np.float32))
                  for name, c in zip(self.dedup_names, self.dedup, strict=True)}
        uns = {"custar": {"feature": f, "soloUMIdedup": self.dedup_names}}
        write_h5ad(f"{out_prefix}{self.out[0]}{f}.h5ad", indptr, cp.asarray(entries[:, 1].astype(np.int32)), values,
                   obs, var, uns)


MAX_RANGES = 1 << 16  # ranges of keys at most when the GPU runs out of memory


def in_ranges(count, space) -> list:
    """[count(None, None)], or, when the GPU runs out of memory, count(lo, hi) over ranges [lo, hi) of the sorted
    distinct keys of space: 4 times more ranges at each retry, down to one key per range."""
    import cupy as cp

    nparts = 1
    while True:
        try:
            if nparts == 1:
                return [count(None, None)]
            cut = [int(space[i * space.size // nparts]) for i in range(nparts)] + [np.iinfo(np.int64).max]
            return [count(cut[i], cut[i + 1]) for i in range(nparts)]
        except MemoryError:  # (CuPy's OutOfMemoryError, and the bad_alloc of its Thrust sorts)
            if nparts >= min(MAX_RANGES, space.size):
                raise
        cp.get_default_memory_pool().free_all_blocks()  # (out of the except: the failed arrays are released)
        nparts = min(nparts * 4, space.size)


class KeyRows:
    """Rows kept on the host per batch, as tuples of columns (the first one the key), sent to the GPU: all of them,
    or those whose key is in [lo, hi). For ranges, the batches are joined and sorted by the key once (the list of
    batches is emptied)."""

    def __init__(self, parts: list, ncol: int):
        self.parts, self.ncol, self.sorted = parts, ncol, None

    def gpu(self, lo, hi) -> tuple:
        import cupy as cp

        if lo is None and self.sorted is None:
            out = []
            for c in range(self.ncol):
                cols = [p[c] for p in self.parts]
                a = cp.empty(sum(len(x) for x in cols), dtype=cols[0].dtype if cols else np.int64)
                o = 0
                for x in cols:
                    a[o : o + len(x)] = cp.asarray(np.ascontiguousarray(x))
                    o += len(x)
                out.append(a)
            return tuple(out)
        if self.sorted is None:
            cols = [np.concatenate([p[c] for p in self.parts]) if self.parts else np.zeros(0, np.int64)
                    for c in range(self.ncol)]
            self.parts.clear()
            order = np.argsort(cols[0], kind="stable")
            self.sorted = [c[order] for c in cols]
            del cols, order
        i, j = (0, len(self.sorted[0])) if lo is None else np.searchsorted(self.sorted[0], [lo, hi])
        return tuple(cp.asarray(c[i:j]) for c in self.sorted)


_POW10 = np.array([math.pow(10.0, -q / 10.0) for q in range(34)])  # std::pow(10.0, -qin/10.0), qin 0..33


def resolve_multi(cbs, qs, nm, exact_cnt):
    """SoloReadFeature::inputRecords for the barcodes with several 1MM matches, all records at once: each
    candidate's weight cbReadCountExact * 10^(-q/10) as a float, summed in order; the best one is kept when it holds
    cbMinP (0.975) of the total."""
    n, k3 = cbs.shape
    ptot = np.zeros(n, dtype=np.float32)
    pmax = np.zeros(n, dtype=np.float32)
    best = np.zeros(n, dtype=np.int64)
    for j in range(k3):
        valid = j < nm
        c = np.where(valid, cbs[:, j], 0)
        e = np.where(valid, exact_cnt[c], 0)
        ok = valid & (e > 0)
        qin = np.clip(qs[:, j] - 33, 0, 33)
        pin = (e * _POW10[qin]).astype(np.float32)
        ptot = np.where(ok, ptot + pin, ptot).astype(np.float32)
        up = ok & (pin > pmax)
        best = np.where(up, c, best)
        pmax = np.where(up, pin, pmax)
    accept = (ptot > 0) & (pmax >= np.float32(0.975) * ptot)
    return best, accept


def rows_text(cols, sep: str) -> bytes:
    """Rows of non-negative integers (cupy arrays) as text, columns separated by sep (np.savetxt with %d), formatted
    on the GPU."""
    import cupy as cp

    cols = [cp.asarray(c).astype(cp.int64) for c in cols]
    n = int(cols[0].size)
    nds = []
    for c in cols:
        nd = cp.ones(n, dtype=cp.int64)
        for k in range(1, 19):
            nd += c >= 10**k
        nds.append(nd)
    line = sum(nds) + len(cols)
    pos = cp.cumsum(line) - line
    buf = cp.empty(int(line.sum()), dtype=cp.uint8)
    for i, (c, nd) in enumerate(zip(cols, nds, strict=True)):
        for k in range(int(nd.max())):
            sel = cp.flatnonzero(k < nd)
            buf[pos[sel] + k] = (48 + (c[sel] // 10 ** (nd[sel] - 1 - k)) % 10).astype(cp.uint8)
        buf[pos + nd] = ord("\n") if i == len(cols) - 1 else ord(sep)
        pos = pos + nd + 1
    return buf.get().tobytes()


def decode(values: np.ndarray, L: int) -> list[str]:
    """Barcodes (2 bits per base) as strings."""
    codes = np.empty((values.size, L), dtype=np.uint8)
    v = values.astype(np.uint64)
    for i in range(L - 1, -1, -1):
        codes[:, i] = (v & np.uint64(3)).astype(np.uint8)
        v >>= np.uint64(2)
    chars = np.frombuffer(b"ACGT", dtype=np.uint8)[codes]
    return [x.decode() for x in chars.view(f"S{L}").ravel()] if values.size else []


def _write_barcodes(path, wl: np.ndarray, L: int) -> None:
    codes = np.empty((wl.size, L), dtype=np.uint8)
    v = wl.copy()
    for i in range(L - 1, -1, -1):
        codes[:, i] = (v & np.uint64(3)).astype(np.uint8)
        v >>= np.uint64(2)
    chars = np.frombuffer(b"ACGT", dtype=np.uint8)[codes]
    lines = np.concatenate([chars, np.full((wl.size, 1), ord("\n"), dtype=np.uint8)], axis=1)
    Path(path).write_bytes(lines.tobytes())


def _collapse(r, umiL: int, correct: bool = False):
    """SoloFeature::collapseUMI over records sorted by (cb, gene, umi) (cupy, n x 3): per (cb, gene), the distinct
    UMIs (n0), the UMIs merged within 1 mismatch with the graph of colors (1MM_All, n1) and the directional count
    (n2), one thread per group (kernels/solo.cu). Returns the rows (cb, gene, n0, n1, n2) on the GPU.

    With ``correct``, also the table of the UB tag (STAR >= 2.7.3a): per distinct (cb, gene, umi), sorted, the UMI of
    its 1MM_All component with the most reads, as rows (cb, gene, umi, corrected umi), on the host."""
    import cupy as cp

    if not len(r):
        e = cp.zeros((0, 5), cp.int64)
        return (e, np.zeros((0, 4), np.int64)) if correct else e
    n = len(r)
    key_new = cp.ones(n, dtype=cp.bool_)
    key_new[1:] = (r[1:, 0] != r[:-1, 0]) | (r[1:, 1] != r[:-1, 1])
    gstart = cp.flatnonzero(key_new)
    u_new = key_new.copy()
    u_new[1:] |= r[1:, 2] != r[:-1, 2]
    del key_new
    us = cp.flatnonzero(u_new)
    del u_new
    ucount = cp.diff(cp.append(us, n))
    group_of_u = cp.searchsorted(gstart, us, side="right") - 1
    ng, nu = int(gstart.size), int(us.size)
    n0 = cp.bincount(group_of_u, minlength=ng)
    ustart = cp.searchsorted(group_of_u, cp.arange(ng))
    arr = cp.empty((nu, 3), dtype=cp.uint32)
    arr[:, 0] = r[us, 2].astype(cp.uint32)
    arr[:, 1] = ucount.astype(cp.uint32)
    arr[:, 2] = 0xFFFFFFFF
    del ucount
    d_uf = cp.empty(nu, dtype=cp.uint32)
    n1 = cp.empty(ng, dtype=cp.uint32)
    n2 = cp.empty(ng, dtype=cp.uint32)
    corr = (cp.empty(nu, dtype=cp.uint32), cp.empty(nu, dtype=cp.uint32), cp.empty(nu, dtype=cp.uint32),
            cp.empty(nu, dtype=cp.uint32)) if correct else (0, 0, 0, 0)
    K.kernel("solo_collapse")(((ng + 127) // 128,), (128,),
                              (np.uint64(ng), ustart.astype(cp.uint64), n0.astype(cp.uint32), arr.reshape(-1), d_uf,
                               np.uint32(umiL), n1, n2, *corr))
    del arr, d_uf
    out = cp.stack([r[gstart, 0], r[gstart, 1], n0.astype(cp.int64), n1.astype(cp.int64), n2.astype(cp.int64)],
                   axis=1)
    if not correct:
        return out
    # per distinct (cb, feature, umi): the corrected UMI, rows in the order of r's distinct UMIs
    u, c = corr[0], corr[1]
    order = cp.lexsort(cp.stack([u, group_of_u.astype(cp.uint32)]))
    table = cp.stack([r[us, 0], r[us, 1], u[order].astype(cp.int64), c[order].astype(cp.int64)], axis=1)
    return out, table.get()
