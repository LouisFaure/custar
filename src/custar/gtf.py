"""Annotations at the mapping step (--sjdbGTFfile, --sjdbFileChrStartEnd), as STAR 2.7.2a's loadGTF and
sjdbLoadFromStream: the junctions to insert into the genome, and the transcript and gene tables (exonInfo.tab,
transcriptInfo.tab, geneInfo.tab, exonGeTrInfo.tab, sjdbList.fromGTF.out.tab) written to <prefix>_STARgenome."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_junction_files(paths, priority: int = 10) -> dict:
    """sjdbLoadFromStream on each file: chr, start, end, strand (1/+, 2/-, else .)."""
    loci = {"chr": [], "start": [], "end": [], "str": [], "priority": []}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            f = line.split()
            if not f:
                continue
            s = f[3][0] if len(f) > 3 and f[3] else "."
            loci["chr"].append(f[0])
            loci["start"].append(int(f[1]))
            loci["end"].append(int(f[2]))
            loci["str"].append("+" if s in "1+" else "-" if s in "2-" else ".")
            loci["priority"].append(priority)
    return loci


def _attr(rest: str, names: list[str]) -> str:
    """The value of the last of names found in the attributes (separators replaced by spaces, as STAR)."""
    val = ""
    for a in names:
        i = rest.find(" " + a + " ")
        if i < 0:
            continue
        j = len(rest)
        k = i + len(a) + 1
        while k < j and rest[k] == " ":
            k += 1
        if k >= j:
            continue
        e = rest.find(" ", k)
        val = rest[k : e if e >= 0 else j]
    return val


def load_gtf(path, g, out_dir: Path, opt, priority: int = 20) -> dict:
    """loadGTF: the junctions of the transcripts (collapsed, with their genes), and the transcriptome tables in
    out_dir. g: the genome (chr_names, chr_start, chrBin)."""
    names = {n: i for i, n in enumerate(g.chr_names)}
    starts = [int(x) for x in g.chr_start]
    tr_num: dict[str, int] = {}
    ge_num: dict[str, int] = {}
    tr_ids, ge_ids, ge_attr = [], [], []
    tr_strand: list[int] = []
    rows = []  # trID, start, end, geneID
    feature = opt.sjdbGTFfeatureExon
    prefix = opt.sjdbGTFchrPrefix
    tag_tr, tag_ge = opt.sjdbGTFtagExonParentTranscript, opt.sjdbGTFtagExonParentGene
    tag_gn, tag_gt = list(opt.sjdbGTFtagExonParentGeneName), list(opt.sjdbGTFtagExonParentGeneType)
    with open(path) as fh:
        for line in fh:
            f = line.split(None, 8)
            if len(f) < 3 or f[0].startswith("#") or f[2] != feature:
                continue
            chr1 = f[0] if prefix == "-" else prefix + f[0]
            if chr1 not in names:
                continue
            ex1, ex2 = int(f[3]), int(f[4])
            str1 = f[6][0] if f[6] else "."
            rest = " " + (f[8] if len(f) > 8 else "").replace(";", " ").replace("=", " ").replace("\t", " ") \
                .replace('"', " ").rstrip("\n")
            tr = _attr(rest, [tag_tr])
            ge = _attr(rest, [tag_ge])
            gn = _attr(rest, tag_gn)
            gt = _attr(rest, tag_gt)
            if tr == "":
                tr = f"tr_{chr1}_{ex1}_{ex2}_{len(rows)}"
            if ge == "":
                ge = "MissingGeneID"
            if gn == "":
                gn = ge
            if gt == "":
                gt = "MissingGeneType"
            t = tr_num.setdefault(tr, len(tr_num))
            if t == len(tr_ids):
                tr_ids.append(tr)
                tr_strand.append(0)
            tr_strand[t] = 1 if str1 == "+" else 2 if str1 == "-" else 0
            gi = ge_num.setdefault(ge, len(ge_num))
            if gi == len(ge_ids):
                ge_ids.append(ge)
                ge_attr.append((gn, gt))
            c0 = starts[names[chr1]]
            rows.append((t, ex1 + c0 - 1, ex2 + c0 - 1, gi))
    if not rows:
        raise ValueError(f"--sjdbGTFfile {path}: no valid exon lines")
    ex = np.array(rows, dtype=np.int64)
    ex = ex[np.lexsort((ex[:, 1], ex[:, 0]))]  # qsort funCompareUint2 (trID, start); glibc's is stable
    strand = np.array(tr_strand, dtype=np.int64)
    n = len(ex)
    out_dir.mkdir(parents=True, exist_ok=True)
    # exon-gene table, sorted by (start, end, strand, gene, transcript)
    exge = np.stack([ex[:, 1], ex[:, 2], strand[ex[:, 0]], ex[:, 3], ex[:, 0]], axis=1)
    exge = exge[np.lexsort(exge.T[::-1])]
    (out_dir / "exonGeTrInfo.tab").write_text(f"{n}\n" + "".join(f"{a}\t{b}\t{c}\t{d}\t{e}\n" for a, b, c, d, e in
                                                                exge.tolist()))
    (out_dir / "geneInfo.tab").write_text(f"{len(ge_ids)}\n" + "".join(
        f"{gid}\t{a[0]}\t{a[1]}\n" for gid, a in zip(ge_ids, ge_attr, strict=True)))
    # exon-transcript table: transcript start and end (its first exon's start, its last exon's end in trID order)
    tid = ex[:, 0]
    new = np.ones(n, dtype=bool)
    new[1:] = tid[1:] != tid[:-1]
    first = np.flatnonzero(new)
    grp = np.cumsum(new) - 1
    last = np.append(first[1:], n) - 1
    trS = ex[first, 1][grp]
    trE = ex[last, 2][grp]
    extr = np.stack([trS, trE, tid, ex[:, 1], ex[:, 2], ex[:, 3]], axis=1)
    extr = extr[np.lexsort(extr[:, :5].T[::-1])]  # funCompareArrays<uint64,5>
    tr_lines, ex_lines = [], []
    trid = int(extr[0, 2])
    trex = 0
    trstart = int(extr[0, 0])
    trend = int(extr[0, 1])
    exlen = 0
    for iex in range(n + 1):
        if iex == n or int(extr[iex, 2]) != trid:
            p = extr[iex - 1]
            tr_lines.append(f"{tr_ids[trid]}\t{int(p[0])}\t{int(p[1])}\t{trend}\t{int(strand[trid])}\t{iex - trex}\t"
                            f"{trex}\t{int(p[5])}\n")
            if iex == n:
                break
            trid = int(extr[iex, 2])
            trstart = int(extr[iex, 0])
            trex = iex
            trend = max(trend, int(extr[iex - 1, 1]))
            exlen = 0
        s, e = int(extr[iex, 3]), int(extr[iex, 4])
        ex_lines.append(f"{s - trstart}\t{e - trstart}\t{exlen}\n")
        exlen += e - s + 1
    (out_dir / "transcriptInfo.tab").write_text(f"{len(tr_ids)}\n" + "".join(tr_lines))
    (out_dir / "exonInfo.tab").write_text(f"{n}\n" + "".join(ex_lines))
    # junctions between consecutive exons of a transcript
    same = ex[1:, 0] == ex[:-1, 0]
    ok = same & (ex[1:, 1] > ex[:-1, 2] + 1)  # overlapping or touching exons: skipped
    i = np.flatnonzero(ok) + 1
    sj = np.stack([ex[i - 1, 2] + 1, ex[i, 1] - 1, strand[ex[i, 0]], ex[i, 3] + 1], axis=1)
    sj = sj[np.lexsort((sj[:, 1], sj[:, 0]))]  # funCompareUint2 (start, end), stable
    loci = {"chr": [], "start": [], "end": [], "str": [], "priority": [], "gene": []}
    cs = np.array(starts, dtype=np.int64)
    for k, (s, e, st, gene) in enumerate(sj.tolist()):
        if k == 0 or s != sj[k - 1, 0] or e != sj[k - 1, 1] or st != sj[k - 1, 2]:
            c = int(np.searchsorted(cs, s, side="right")) - 1  # chrBin: the chromosome of s
            loci["chr"].append(g.chr_names[c])
            loci["start"].append(s + 1 - starts[c])
            loci["end"].append(e + 1 - starts[c])
            loci["str"].append(".+-"[st])
            loci["priority"].append(priority)
            loci["gene"].append({gene})
        else:
            loci["gene"][-1].add(gene)
    (out_dir / "sjdbList.fromGTF.out.tab").write_text("".join(
        f"{c}\t{s}\t{e}\t{st}\t{','.join(str(x) for x in sorted(gs))}\n"
        for c, s, e, st, gs in zip(loci["chr"], loci["start"], loci["end"], loci["str"], loci["gene"], strict=True)))
    del loci["gene"]
    return loci
