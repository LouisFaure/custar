"""Whole runs against STAR 2.7.2a on one thread: the BAM records, SJ.out.tab and Log.final.out."""

from __future__ import annotations

import pytest
from bamrecords import records
from conftest import DATA, has_ref, need, same_file

CASES = {
    "se_dense": ("star_chr19_dense", ["reads_se.fq"], "oracle_se_dense"),
    "pe_dense": ("star_chr19_dense", ["pe_1.fq", "pe_2.fq"], "oracle_pe_dense"),
    "se_sparse": ("star_chr19_sparse2", ["reads_se.fq"], "star_sparse_se"),
    "pe_sparse": ("star_chr19_sparse2", ["pe_1.fq", "pe_2.fq"], "star_sparse_pe"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_same_as_star(case, tmp_path, request):
    from custar.run import align_reads

    gdir, reads, ref = CASES[case]
    need(gdir, *reads, f"{ref}/Aligned.out.bam")
    g = request.getfixturevalue("chr19_sparse" if "sparse" in gdir else "chr19_dense")
    r2 = DATA / reads[1] if len(reads) > 1 else None
    align_reads(g, DATA / reads[0], f"{tmp_path}/", r2=r2, group_bases=3_000_000)  # several groups
    mine = records(tmp_path / "Aligned.out.bam")
    theirs = records(DATA / ref / "Aligned.out.bam")
    assert len(mine) == len(theirs)
    assert mine == theirs
    assert (tmp_path / "SJ.out.tab").read_text() == (DATA / ref / "SJ.out.tab").read_text()
    a = (tmp_path / "Log.final.out").read_text().splitlines()[5:]
    b = (DATA / ref / "Log.final.out").read_text().splitlines()[5:]
    assert a == b


@pytest.mark.parametrize("case", ["se", "pe"])
def test_sorted_by_coordinate(case, tmp_path, chr19_dense):
    from custar.run import align_reads

    reads = ["reads_se.fq"] if case == "se" else ["pe_1.fq", "pe_2.fq"]
    (ref,) = need(f"star_sorted_{case}/Aligned.sortedByCoord.out.bam")
    r2 = DATA / reads[1] if len(reads) > 1 else None
    align_reads(chr19_dense, DATA / reads[0], f"{tmp_path}/", r2=r2, group_bases=3_000_000, sorted_coord=True,
                unsorted=False)
    assert records(tmp_path / "Aligned.sortedByCoord.out.bam") == records(ref)


@pytest.mark.parametrize("case", ["se", "pe"])
def test_encode_options(case, tmp_path):
    """ENCODE-like options: EndToEnd, all attributes, XS, a read group, more loci, longer introns."""
    from custar.cli import main

    reads = ["reads_se.fq"] if case == "se" else ["pe_1.fq", "pe_2.fq"]
    gdir, ref = need("star_chr19_dense", f"star_encode_{case}/Aligned.out.bam")
    opts = (DATA / "encode_opts.txt").read_text().split()
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--groupBases", "3000000", *opts])
    assert records(tmp_path / "Aligned.out.bam") == records(ref)
    assert (tmp_path / "SJ.out.tab").read_text() == (DATA / f"star_encode_{case}" / "SJ.out.tab").read_text()
    a = (tmp_path / "Log.final.out").read_text().splitlines()[5:]
    b = (DATA / f"star_encode_{case}" / "Log.final.out").read_text().splitlines()[5:]
    assert a == b


@pytest.mark.parametrize("case", ["Within_se", "Within_pe", "WithinKeepPairs_pe"])
def test_unmapped_within(case, tmp_path):
    """--outSAMunmapped Within [KeepPairs], both BAM files at once (STAR's KeepPairs quirk in the sorted one)."""
    from custar.cli import main

    mode, kind = case.split("_")
    reads = ["reads_se.fq"] if kind == "se" else ["pe_1.fq", "pe_2.fq"]
    gdir, ref = need("star_chr19_dense", f"star_unm_{case}")
    um = ["Within", "KeepPairs"] if mode == "WithinKeepPairs" else ["Within"]
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--groupBases", "3000000", "--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate",
          "--outSAMunmapped", *um])
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam"]:
        assert records(tmp_path / f) == records(ref / f), f


@pytest.mark.parametrize("case", ["se", "pe"])
def test_by_sj_out(case, tmp_path):
    """--outFilterType BySJout, with unmapped reads, GeneCounts and both BAM files."""
    from custar.cli import main

    reads = ["reads_se.fq"] if case == "se" else ["pe_1.fq", "pe_2.fq"]
    gdir, ref = need("star_chr19_dense", f"star_bysj_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate", "--outFilterType", "BySJout",
          "--quantMode", "GeneCounts", "--outSAMunmapped", "Within", "--groupBases", "3000000"])
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam"]:
        assert records(tmp_path / f) == records(ref / f), f
    for f in ["SJ.out.tab", "ReadsPerGene.out.tab"]:
        assert (tmp_path / f).read_text() == (ref / f).read_text(), f
    assert (tmp_path / "Log.final.out").read_text().splitlines()[5:] == (ref / "Log.final.out").read_text().splitlines()[5:]


@pytest.mark.parametrize("case", ["nogtf_se", "gtf_se", "nogtf_pe", "gtf_pe"])
def test_two_pass(case, tmp_path):
    """--twopassMode Basic: the 1st pass junctions, the genome with them inserted (Genome, SA, SAindex byte for
    byte), and the outputs of the 2nd pass."""
    from custar.cli import main

    gtf, kind = case.split("_")
    gdir = "star_chr19_dense" if gtf == "gtf" else "star_chr19_nogtf"
    ref = f"star_2pass_{kind}" if gtf == "gtf" else f"star_2pass_nogtf_{kind}"
    reads = ["reads_se.fq"] if kind == "se" else ["pe_1.fq", "pe_2.fq"]
    gd, rd = need(gdir, ref)
    main(["--genomeDir", str(gd), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate", "--twopassMode", "Basic",
          "--sjdbInsertSave", "All", "--groupBases", "3000000"])
    for f in ["_STARpass1/SJ.out.tab", "_STARgenome/sjdbList.out.tab", "_STARgenome/sjdbInfo.txt",
              "_STARgenome/Genome", "_STARgenome/SA", "_STARgenome/SAindex", "SJ.out.tab"]:
        assert same_file(tmp_path / f, rd / f), f
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam"]:
        assert records(tmp_path / f) == records(rd / f), f
    assert (tmp_path / "Log.final.out").read_text().splitlines()[5:] == (rd / "Log.final.out").read_text().splitlines()[5:]


@pytest.mark.parametrize("case", ["se", "pe"])
def test_transcriptome_sam(case, tmp_path):
    """--quantMode TranscriptomeSAM GeneCounts, with the primary alignments drawn as STAR on one thread."""
    from custar.cli import main

    reads = ["reads_se.fq"] if case == "se" else ["pe_1.fq", "pe_2.fq"]
    gdir, ref = need("star_chr19_dense", f"star_trsam_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "None", "--quantMode", "TranscriptomeSAM", "GeneCounts",
          "--groupBases", "3000000"])
    assert records(tmp_path / "Aligned.toTranscriptome.out.bam") == records(ref / "Aligned.toTranscriptome.out.bam")
    assert (tmp_path / "ReadsPerGene.out.tab").read_text() == (ref / "ReadsPerGene.out.tab").read_text()


NOWL = ["--soloCBwhitelist", "None", "--soloFeatures", "Gene", "SJ", "GeneFull"]
ALL = ["--soloFeatures", "Gene", "SJ", "GeneFull", "--outSAMunmapped", "Within", "--outFilterType", "BySJout"]
MULT = ["--outSAMprimaryFlag", "AllBestScore", "--outSAMmultNmax", "2"]
# (GeneFull first: its UMIs give UB, as with GeneFull alone)
CBUB = {"gf_first": ("star2711b_cbub_gf", ["--soloFeatures", "GeneFull", "Gene", "--soloStrand", "Unstranded"]),
        # (the UB gene from every alignment, without the transcriptome ban, where 2.7.2a's Gene differs)
        "ts": ("star2711b_cbub_ts", ["--quantMode", "TranscriptomeSAM"]),
        "nowl_m1": ("star2711b_cbub_nowl_m1", ["--soloCBwhitelist", "None", "--outSAMmultNmax", "1"]),
        # (the qualities of the barcode reads converted too, as STAR >= 2.7.3a)
        "qs": ("star2711b_cbub_qs", ["--outQSconversionAdd", "-31"]),
        # (no read maps: the unmapped records with their tags)
        "nomap": ("star2711b_cbub_nomap", ["--outSAMunmapped", "Within"])}


def _solo_args(gdir, wl, tmp_path, reads=("reads_se.fq", "reads_bc.fq")):
    return ["--genomeDir", str(gdir), "--readFilesIn", *(str(DATA / r) for r in reads),
            "--outFileNamePrefix", f"{tmp_path}/", "--soloType", "Droplet", "--soloCBwhitelist", str(wl),
            "--soloUMIlen", "12", "--groupBases", "3000000"]


QC_READS = ("reads_se_qc.fq", "reads_bc_qc.fq")  # one read in 5 failed the filter (x:Y: in the name line)
READS = {"qc": QC_READS, "nomap": ("reads_nomap.fq", "reads_nomap_bc.fq")}  # (nomap: 20 reads of N bases)


@pytest.mark.parametrize("case", list(CBUB))
def test_solo_cbub(case, tmp_path):
    """--outSAMattributes CB UB, the cases test_solo does not cover: the UB feature listed first, the UB gene from
    every alignment, the converted barcode qualities, no mapped read."""
    from custar.cli import main

    ref, extra = CBUB[case]
    reads = READS.get(case, ("reads_se.fq", "reads_bc.fq"))
    gdir, wl, bam, *_ = need("star_chr19_dense", "wl_3M.txt", f"{ref}/Aligned.sortedByCoord.out.bam", *reads)
    main([*_solo_args(gdir, wl, tmp_path, reads), "--outSAMtype", "BAM", "SortedByCoordinate", "--outSAMattributes", "NH",
          "HI", "AS", "nM", "CB", "UB", *extra])
    assert records(tmp_path / "Aligned.sortedByCoord.out.bam") == records(bam)


def test_cr4_solo(tmp_path):
    """--clipAdapterType CellRanger4 (STAR 2.7.11b: the 5' TSO by opal's overlap alignment, the 3' polyA tail) with
    STARsolo: the sorted BAM of STAR 2.7.11b byte for byte, the clipped bases soft-clipped, CB / UB, unmapped reads."""
    from custar.cli import main

    gdir, wl, ref = need("star_chr19_dense", "wl_3M.txt", "star2711b_cr4_solo/Aligned.sortedByCoord.out.bam")
    main([*_solo_args(gdir, wl, tmp_path), "--outSAMtype", "BAM", "SortedByCoordinate", "--outSAMattributes", "NH",
          "HI", "AS", "nM", "NM", "MD", "CB", "UB", "--outSAMunmapped", "Within", "--clipAdapterType", "CellRanger4"])
    assert records(tmp_path / "Aligned.sortedByCoord.out.bam") == records(ref)
    assert (tmp_path / "SJ.out.tab").read_bytes() == (ref.parent / "SJ.out.tab").read_bytes()


def test_cr4_bysj(tmp_path):
    """--clipAdapterType CellRanger4 with --outFilterType BySJout: STAR 2.7.11b reads the held reads again from a file
    whose '+' line it takes as their 5' clip (43 bases); the sorted BAM of STAR 2.7.11b."""
    from custar.cli import main

    gdir, ref = need("star_chr19_dense", "star2711b_cr4_bysj/Aligned.sortedByCoord.out.bam")
    main(["--genomeDir", str(gdir), "--readFilesIn", str(DATA / "reads_se.fq"), "--outFileNamePrefix", f"{tmp_path}/",
          "--groupBases", "3000000", "--clipAdapterType", "CellRanger4", "--outFilterType", "BySJout",
          "--outSAMtype", "BAM", "SortedByCoordinate"])
    assert records(tmp_path / "Aligned.sortedByCoord.out.bam") == records(ref)
    assert (tmp_path / "SJ.out.tab").read_bytes() == (ref.parent / "SJ.out.tab").read_bytes()


@pytest.mark.parametrize("case", ["q", "sam"])
def test_cr4_outputs(case, tmp_path):
    """--clipAdapterType CellRanger4 alone: the BAM, transcriptome BAM, gene counts, SJ.out.tab and SAM of STAR
    2.7.11b."""
    from custar.cli import main

    gdir, ref = need("star_chr19_dense", f"star2711b_cr4_{case}")
    out = ["--outSAMtype", "BAM", "Unsorted", "--quantMode", "TranscriptomeSAM", "GeneCounts"] if case == "q" else \
        ["--outSAMtype", "SAM"]
    main(["--genomeDir", str(gdir), "--readFilesIn", str(DATA / "reads_se.fq"), "--outFileNamePrefix", f"{tmp_path}/",
          "--groupBases", "3000000", "--clipAdapterType", "CellRanger4", *out])
    if case == "q":
        for f in ["Aligned.out.bam", "Aligned.toTranscriptome.out.bam"]:
            assert records(tmp_path / f) == records(ref / f), f
        for f in ["ReadsPerGene.out.tab", "SJ.out.tab"]:
            assert same_file(tmp_path / f, ref / f), f
    else:
        mine = [x for x in (tmp_path / "Aligned.out.sam").read_text().splitlines() if not x.startswith("@")]
        theirs = [x for x in (ref / "Aligned.out.sam").read_text().splitlines() if not x.startswith("@")]
        assert mine == theirs


SNP_FILES = ["cellSNP.base.vcf", "cellSNP.samples.tsv", "cellSNP.tag.AD.mtx", "cellSNP.tag.DP.mtx",
             "cellSNP.tag.OTH.mtx"]


SNP = {"maf": ("star2711b_cbub/cellsnp_maf", ["--soloSNPminMAF", "0.05"]),
       "mapq0": ("star2711b_cbub/cellsnp_mapq0", ["--soloSNPminMAPQ", "0"])}


# One custar run checked against each reference of its options: STAR 2.7.2a (the matrices and stats of Solo.out,
# SJ.out.tab, the unsorted BAM), STAR 2.7.11b (the sorted BAM with CB / UB) and cellsnp-lite (cubam) on that BAM.
SOLO = {  # case: (options, STAR 2.7.2a, STAR 2.7.11b, cellsnp-lite)
    "gene": (["--soloFeatures", "Gene"], "star_solo_Gene", "star2711b_cbub", "star2711b_cbub/cellsnp"),
    "all": (["--soloFeatures", "Gene", "SJ", "GeneFull", "--soloUMIdedup", "1MM_All", "1MM_Directional",
             "--outFilterType", "BySJout", "--outSAMunmapped", "Within", "--soloOutFormat", "MTX", "h5ad"],
            "star_solo_all", "star2711b_cbub_all", None),
    "gf": (["--soloFeatures", "GeneFull", "--soloStrand", "Unstranded", "--soloOutFormat", "h5ad"], "star_solo_gf",
           "star2711b_cbub_gf", None),
    "nowl": (NOWL, "star_solo_nowl", "star2711b_cbub_nowl", "star2711b_cbub_nowl/cellsnp"),
    "mult": ([*MULT, "--soloSNPminMAPQ", "1"], None, "star2711b_cbub_mult", "star2711b_cbub_mult/cellsnp_mapq1"),
    "qc": ([], None, "star2711b_cbub_qc", "star2711b_cbub_qc/cellsnp"),
}


def _values(args, name):
    """The values of an option in a list of arguments ([] when absent)."""
    if name not in args:
        return []
    out = []
    for x in args[args.index(name) + 1 :]:
        if x.startswith("--"):
            break
        out.append(x)
    return out


@pytest.mark.parametrize("case", list(SOLO))
def test_solo(case, tmp_path, monkeypatch):
    """STARsolo (--soloType Droplet, 10x v3 barcodes of 16 + 12 bases), one run per group of options:
    - the matrices, stats, SJ.out.tab and unsorted BAM of STAR 2.7.2a: Gene, SJ and GeneFull, with BySJout and
      several --soloUMIdedup, unstranded, without a whitelist;
    - .h5ad matrices (--soloOutFormat h5ad, chunks of 1 KiB here: many of them): the counts of STAR's matrices, the
      other --soloUMIdedup as layers, no .mtx with h5ad alone;
    - the sorted BAM of STAR 2.7.11b with CB / UB (barcode and corrected UMI), unmapped reads and BySJout's held
      reads too, without a whitelist, multimappers, reads that failed the filter;
    - --soloSNPsites: the allele counts of cellsnp-lite (cubam) on that BAM, for a barcode list (some barcodes
      absent) and sites with and without the chr prefix, some skipped (multi-allelic, indels); multimappers with a
      low --soloSNPminMAPQ (their primary records: each of the best with AllBestScore, at most --outSAMmultNmax)."""
    import anndata as ad
    import numpy as np

    from custar import h5ad
    from custar.cli import main

    monkeypatch.setattr(h5ad, "CHUNK_BYTES", 1024)
    extra, r272, r2711, rsnp = SOLO[case]
    reads = READS.get(case, ("reads_se.fq", "reads_bc.fq"))
    gdir, wl, sites, bcs, *_ = need("star_chr19_dense", "wl_3M.txt", "chr19_sites.vcf", "snp_barcodes.txt", *reads,
                                    *[r for r in (r272, r2711, rsnp) if r])
    args = [*_solo_args(gdir, wl, tmp_path, reads), "--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate",
            "--outSAMattributes", "NH", "HI", "AS", "nM", "CB", "UB", *extra]
    if rsnp:
        args += ["--soloSNPsites", str(sites), "--soloSNPbarcodes", str(bcs), "--soloSNPminCOUNT", "2"]
    main(args)
    out = tmp_path / "Solo.out"
    if r272:
        ref = DATA / r272
        formats = _values(extra, "--soloOutFormat") or ["MTX"]
        for f in sorted(p.name for p in (ref / "Solo.out").iterdir()):
            if f.endswith(".mtx") and "MTX" not in formats:
                assert not (out / f).exists(), f
            else:
                assert same_file(out / f, ref / "Solo.out" / f), f
        assert same_file(tmp_path / "SJ.out.tab", ref / "SJ.out.tab")
        if (ref / "Aligned.out.bam").exists():
            assert records(tmp_path / "Aligned.out.bam") == records(ref / "Aligned.out.bam")
        if "h5ad" in formats:
            index = {b: i for i, b in enumerate((ref / "Solo.out/barcodes.tsv").read_text().split())}
            sj = [x.split()[:3] for x in (ref / "SJ.out.tab").read_text().splitlines()]
            layers = _values(extra, "--soloUMIdedup")[1:]
            mtx = {"Gene": "matrix.mtx", "SJ": "matrixSJ.mtx", "GeneFull": "matrixGeneFull.mtx"}
            for f in _values(extra, "--soloFeatures"):
                a = ad.read_h5ad(out / f"{f}.h5ad")
                cells = np.array([index[b] for b in a.obs_names])
                x = a.X.tocoo()
                cols = [(x.col + 1).tolist(), (cells[x.row] + 1).tolist(), x.data.astype(int).tolist()]
                cols += [a.layers[name].tocoo().data.astype(int).tolist() for name in layers]
                mine = sorted(zip(*cols, strict=True))
                theirs = sorted(tuple(int(v) for v in r.split()) for r in
                                (ref / "Solo.out" / mtx[f]).read_text().splitlines()[3:])
                assert mine == theirs, f
                if f == "SJ":
                    assert list(a.var_names) == [f"{c}:{s}-{e}" for c, s, e in sj]
                else:
                    g = ref / "Solo.out/genes.tsv"  # (STAR writes it with Gene only: the same annotation)
                    genes = (g if g.exists() else DATA / "star_solo_Gene/Solo.out/genes.tsv").read_text().splitlines()
                    assert list(a.var_names) == [r.split("\t")[0] for r in genes]
    if r2711:
        assert records(tmp_path / "Aligned.sortedByCoord.out.bam") == \
            records(DATA / r2711 / "Aligned.sortedByCoord.out.bam")
    if rsnp:
        for f in SNP_FILES:
            assert same_file(out / "SNP" / f, DATA / rsnp / f), f


@pytest.mark.parametrize("case", list(SNP))
def test_solo_snp(case, tmp_path):
    """--soloSNPsites without a BAM, other filters: --soloSNPminMAF, and multimappers with --soloSNPminMAPQ 0 (their
    primary record)."""
    from custar.cli import main

    ref, extra = SNP[case]
    gdir, wl, sites, bcs, ref = need("star_chr19_dense", "wl_3M.txt", "chr19_sites.vcf", "snp_barcodes.txt", ref)
    main([*_solo_args(gdir, wl, tmp_path), "--outSAMtype", "None", "--soloSNPsites", str(sites), "--soloSNPbarcodes",
          str(bcs), "--soloSNPminCOUNT", "2", *extra])
    for f in SNP_FILES:
        assert (tmp_path / "Solo.out/SNP" / f).read_bytes() == (ref / f).read_bytes(), f


def test_solo_snp_all_cells(tmp_path):
    """Without --soloSNPbarcodes, the cells are the barcodes with a read at a site: the same files as with that list."""
    from custar.cli import main

    gdir, wl, sites = need("star_chr19_dense", "wl_3M.txt", "chr19_sites.vcf")
    a, b = tmp_path / "a", tmp_path / "b"
    main([*_solo_args(gdir, wl, a), "--outSAMtype", "None", "--soloSNPsites", str(sites), "--soloSNPminCOUNT", "2"])
    cells = (a / "Solo.out/SNP/cellSNP.samples.tsv").read_text().split()
    assert cells and cells == sorted(cells)
    main([*_solo_args(gdir, wl, b), "--outSAMtype", "None", "--soloSNPsites", str(sites), "--soloSNPminCOUNT", "2",
          "--soloSNPbarcodes", str(a / "Solo.out/SNP/cellSNP.samples.tsv")])
    for f in SNP_FILES:
        assert (a / "Solo.out/SNP" / f).read_bytes() == (b / "Solo.out/SNP" / f).read_bytes(), f


def test_solo_snp_sites_off_contig(tmp_path):
    """Sites past the end of their contig, or at position 0, have no reads (as in cellsnp-lite): the same files."""
    from custar.cli import main

    gdir, wl, sites, bcs, ref = need("star_chr19_dense", "wl_3M.txt", "chr19_sites.vcf", "snp_barcodes.txt",
                                     "star2711b_cbub/cellsnp")
    n = int((gdir / "chrNameLength.txt").read_text().split()[1])
    vcf = tmp_path / "sites.vcf"
    vcf.write_text(sites.read_text() + "".join(f"chr19\t{p}\t.\tA\tG\n" for p in (0, n + 1, n + 500, 10 * n)))
    main([*_solo_args(gdir, wl, tmp_path), "--outSAMtype", "None", "--soloSNPsites", str(vcf), "--soloSNPbarcodes",
          str(bcs), "--soloSNPminCOUNT", "2"])
    for f in SNP_FILES:
        assert (tmp_path / "Solo.out/SNP" / f).read_bytes() == (ref / f).read_bytes(), f


@pytest.mark.slow
def test_solo_collapse_in_ranges(tmp_path, monkeypatch):
    """When the records of a feature do not fit on the GPU, they are collapsed in ranges of barcodes: the same
    matrices, stats and CB / UB tags (a GPU of a few records here)."""
    import cupy as cp

    from custar import solo
    from custar.cli import main

    gdir, wl, ref = need("star_chr19_dense", "wl_3M.txt", "star2711b_cbub_all/Aligned.sortedByCoord.out.bam")
    full = solo._collapse
    refused, done = [], []

    def small_gpu(r, *a, **k):
        if len(r) > 3000:
            refused.append(len(r))
            raise cp.cuda.memory.OutOfMemoryError(len(r), 0)
        done.append(len(r))
        return full(r, *a, **k)

    monkeypatch.setattr(solo, "_collapse", small_gpu)
    main([*_solo_args(gdir, wl, tmp_path), "--outSAMtype", "BAM", "SortedByCoordinate", "--outSAMattributes", "NH",
          "HI", "AS", "nM", "CB", "UB", *ALL])
    assert refused and len(done) > 3  # (each feature in several ranges)
    assert records(tmp_path / "Aligned.sortedByCoord.out.bam") == records(ref)
    mine = tmp_path / "Solo.out"
    other = tmp_path / "whole"
    monkeypatch.setattr(solo, "_collapse", full)
    main([*_solo_args(gdir, wl, other), "--outSAMtype", "None", *ALL])
    for f in ["matrix.mtx", "matrixSJ.mtx", "matrixGeneFull.mtx", "barcodes.tsv", "Gene.stats", "SJ.stats",
              "GeneFull.stats"]:
        assert (mine / f).read_bytes() == (other / "Solo.out" / f).read_bytes(), f


@pytest.mark.slow
def test_solo_small_gpu(tmp_path, monkeypatch):
    """A GPU that holds 2000 records at once: STARsolo's records collapsed in ranges of barcodes, the allele counts
    in ranges of sites, the CB / UB of the reads resolved in slices, the matrix rows formatted in blocks. The sorted
    BAM of STAR 2.7.11b and the files of cubam's cellsnp-lite."""
    import cupy as cp

    from custar import alleles, solo
    from custar.cli import main

    gdir, wl, sites, bcs, ref = need("star_chr19_dense", "wl_3M.txt", "chr19_sites.vcf", "snp_barcodes.txt",
                                     "star2711b_cbub")
    gpu = solo.KeyRows.gpu
    refused = []

    def small(self, lo, hi):
        out = gpu(self, lo, hi)
        if len(out[0]) > 2000:
            refused.append(len(out[0]))
            raise cp.cuda.memory.OutOfMemoryError(len(out[0]), 0)
        return out

    monkeypatch.setattr(solo.KeyRows, "gpu", small)
    monkeypatch.setattr(alleles, "RESOLVE_SLICE", 997)
    monkeypatch.setattr(solo, "ROWS_TEXT_CHUNK", 1000)
    main([*_solo_args(gdir, wl, tmp_path), "--outSAMtype", "BAM", "SortedByCoordinate", "--outSAMattributes", "NH",
          "HI", "AS", "nM", "CB", "UB", "--soloSNPsites", str(sites), "--soloSNPbarcodes", str(bcs),
          "--soloSNPminCOUNT", "2"])
    assert refused
    assert records(tmp_path / "Aligned.sortedByCoord.out.bam") == records(ref / "Aligned.sortedByCoord.out.bam")
    for f in SNP_FILES:
        assert (tmp_path / "Solo.out/SNP" / f).read_bytes() == (ref / "cellsnp" / f).read_bytes(), f


def test_solo_snp_barcodes_refused(tmp_path):
    """A '-' in --soloSNPbarcodes (cellsnp-lite would count the reads without a barcode there) is refused before
    the alignment."""
    from custar.cli import main

    gdir, wl, sites = need("star_chr19_dense", "wl_3M.txt", "chr19_sites.vcf")
    bcs = tmp_path / "cells.txt"
    bcs.write_text("AAACCCAAGAAACACT\n-\n")
    with pytest.raises(ValueError, match="'-' is not a barcode"):
        main([*_solo_args(gdir, wl, tmp_path), "--outSAMtype", "None", "--soloSNPsites", str(sites),
              "--soloSNPbarcodes", str(bcs)])
    assert not (tmp_path / "Log.final.out").exists()


def test_solo_options_refused():
    """--outSAMattributes None / Standard / All take no other attribute (STAR writes no CB / UB after them),
    CellRanger4 clipping takes no --clip5pNbases (STAR 2.7.11b drops those bases from the 3' end), and --soloType
    accepts Droplet and CB_UMI_Simple only."""
    import inspect

    from custar.cli import option_sections, parse
    from custar.options import StarOptions, cr4_adapter, solo_tags
    from custar.run import align_reads
    from custar.solo import Solo

    assert solo_tags(StarOptions(outSAMattributes=("NH", "CB", "UB")))
    for first in ("None", "Standard", "All"):
        assert not solo_tags(StarOptions(outSAMattributes=(first, "CB", "UB")))
    with pytest.raises(ValueError, match="clip5pNbases"):
        cr4_adapter(StarOptions(clipAdapterType="CellRanger4", clip5pNbases=(5,)))
    with pytest.raises(ValueError, match="clip3pAdapterSeq"):  # (STAR: one value at most)
        cr4_adapter(StarOptions(clipAdapterType="CellRanger4", clip3pAdapterSeq=("-", "-")))
    run, opt = parse(["--genomeDir", "g", "--readFilesIn", "r1.fq", "r2.fq", "--soloType", "CB_UMI_Simple",
                      "--outBAMcompression", "6"])
    assert opt.soloType == "CB_UMI_Simple"
    assert run["outBAMcompression"] == 6
    assert run["groupBases"] == inspect.signature(align_reads).parameters["group_bases"].default == 50_000_000
    marks = {name: mark for _, rows in option_sections() for name, mark in rows}
    assert marks["outBAMcompression"] == ""
    with pytest.raises(ValueError, match="CB_UMI_Simple"):
        Solo(StarOptions(soloType="CB_UMI_Complex"), None, [], [])


@pytest.mark.parametrize("case", ["se", "pe"])
def test_output_options(case, tmp_path):
    """--outSAMflagOR/AND, --outSAMtlen 2, --outSAMmode NoQS, --outSAMmultNmax, --outSAMprimaryFlag AllBestScore,
    --readMapNumber, with both quantModes."""
    from custar.cli import main

    reads = ["reads_se.fq"] if case == "se" else ["pe_1.fq", "pe_2.fq"]
    gdir, ref = need("star_chr19_dense", f"star_misc_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate", "--groupBases", "3000000",
          *(DATA / "misc_opts.txt").read_text().split()])
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam", "Aligned.toTranscriptome.out.bam"]:
        assert records(tmp_path / f) == records(ref / f), f
    for f in ["SJ.out.tab", "ReadsPerGene.out.tab"]:
        assert (tmp_path / f).read_text() == (ref / f).read_text(), f


@pytest.mark.parametrize("case", ["se", "pe"])
def test_several_files(case, tmp_path):
    """Comma-separated read files, a read group each, with BySJout (held reads from both files), TranscriptomeSAM and
    the unmapped reads (they go into the transcriptome BAM too)."""
    from custar.cli import main

    if case == "se":
        reads = [f"{DATA / 'se_a.fq'},{DATA / 'se_b.fq'}"]
    else:
        reads = [f"{DATA / 'pe_a_1.fq'},{DATA / 'pe_b_1.fq'}", f"{DATA / 'pe_a_2.fq'},{DATA / 'pe_b_2.fq'}"]
    gdir, ref = need("star_chr19_dense", f"star_multi_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *reads, "--outFileNamePrefix", f"{tmp_path}/", "--outSAMtype",
          "BAM", "Unsorted", "SortedByCoordinate", "--outSAMattrRGline", "ID:lane1", "SM:s", ",", "ID:lane2", "SM:s",
          "--outFilterType", "BySJout", "--quantMode", "TranscriptomeSAM", "--outSAMunmapped", "Within",
          "--groupBases", "3000000"])
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam", "Aligned.toTranscriptome.out.bam"]:
        assert records(tmp_path / f) == records(ref / f), f


def test_solo_several_files(tmp_path):
    """STARsolo with comma-separated read files, a read group each, and BySJout: the held reads keep the read group of
    their file when the cDNA reads are split from the barcode reads (no STAR reference: each record's RG is checked
    against the file its read is in)."""
    import struct

    from custar.cli import main

    gdir, wl = need("star_chr19_dense", "wl_3M.txt")
    files = {}
    for src in ["reads_se.fq", "reads_bc.fq"]:
        lines = (DATA / src).read_text().splitlines(keepends=True)
        half = len(lines) // 8 * 4
        for part, chunk in (("a", lines[:half]), ("b", lines[half:])):
            p = tmp_path / f"{part}_{src}"
            p.write_text("".join(chunk))
            files.setdefault(src, []).append(str(p))
    lines = (DATA / "reads_se.fq").read_text().splitlines()
    half = len(lines) // 8 * 4
    lane = {x.split()[0][1:].encode(): b"lane1" if i < half else b"lane2" for i, x in enumerate(lines) if i % 4 == 0}
    out = tmp_path / "out"
    main(["--genomeDir", str(gdir), "--readFilesIn", ",".join(files["reads_se.fq"]), ",".join(files["reads_bc.fq"]),
          "--outFileNamePrefix", f"{out}/", "--soloType", "Droplet", "--soloCBwhitelist", str(wl), "--soloUMIlen",
          "12", "--outSAMtype", "BAM", "Unsorted", "--outSAMunmapped", "Within", "--outFilterType", "BySJout",
          "--outSAMattrRGline", "ID:lane1", "SM:s", ",", "ID:lane2", "SM:s", "--groupBases", "3000000"])
    seen = {b"lane1": 0, b"lane2": 0}
    for r in records(out / "Aligned.out.bam"):
        ln, ncig, lseq = r[12], struct.unpack_from("<H", r, 16)[0], struct.unpack_from("<i", r, 20)[0]
        name = r[36:36 + ln - 1]
        aux = r[36 + ln + 4 * ncig + (lseq + 1) // 2 + lseq:]
        rg = aux[aux.index(b"RGZ") + 3:].split(b"\0")[0]
        assert rg == lane[name], name
        seen[rg] += 1
    assert min(seen.values()) > 0


@pytest.mark.parametrize("case", ["se", "pe", "solo"])
def test_unmapped_fastx(case, tmp_path):
    """--outReadsUnmapped Fastx: Unmapped.out.mate1/2, with the held reads of BySJout (pairs) and the barcode reads of
    STARsolo."""
    from custar.cli import main

    reads = {"se": ["reads_se.fq"], "pe": ["pe_1.fq", "pe_2.fq"], "solo": ["reads_se.fq", "reads_bc.fq"]}[case]
    extra = {"se": [], "pe": ["--outFilterType", "BySJout"],
             "solo": ["--soloType", "Droplet", "--soloCBwhitelist", str(DATA / "wl_3M.txt"), "--soloUMIlen", "12"]}[case]
    gdir, ref = need("star_chr19_dense", f"star_fastx_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "None", "--outReadsUnmapped", "Fastx", "--groupBases", "3000000", *extra])
    for f in ["Unmapped.out.mate1", "Unmapped.out.mate2"]:
        assert (tmp_path / f).exists() == (ref / f).exists(), f
        if has_ref(ref / f):
            assert same_file(tmp_path / f, ref / f), f


@pytest.mark.parametrize("case", ["se", "pe", "encode_pe", "misc_pe", "misc_se"])
def test_sam(case, tmp_path):
    """--outSAMtype SAM: STAR's SAM writer (outputTranscriptSAM), with the unmapped reads, BySJout, the ENCODE
    attributes, and the flag/tlen/NoQS/KeepPairs options it treats unlike the BAM writer."""
    from custar.cli import main

    reads = ["reads_se.fq"] if case.endswith("se") else ["pe_1.fq", "pe_2.fq"]
    extra = {"se": ["--outSAMunmapped", "Within", "--outFilterType", "BySJout"],
             "pe": ["--outSAMunmapped", "Within", "--outFilterType", "BySJout"],
             "encode_pe": (DATA / "encode_opts.txt").read_text().split(),
             "misc_pe": (DATA / "misc_opts.txt").read_text().replace("TranscriptomeSAM", "").split()
             + ["--outSAMunmapped", "Within", "KeepPairs"],
             "misc_se": (DATA / "misc_opts.txt").read_text().replace("TranscriptomeSAM", "").split()
             + ["--outSAMunmapped", "Within"]}[case]
    gdir, ref = need("star_chr19_dense", f"star_sam_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "SAM", "--groupBases", "3000000", *extra])

    def body(p):
        return [x for x in p.read_bytes().split(b"\n") if not x.startswith(b"@")]

    assert body(tmp_path / "Aligned.out.sam") == body(ref / "Aligned.out.sam")


@pytest.mark.parametrize("case", ["se", "pe"])
def test_read_id_number(case, tmp_path):
    """--outSAMreadID Number in every output that names the reads (BySJout: the held reads keep their number)."""
    from custar.cli import main

    reads = ["reads_se.fq"] if case == "se" else ["pe_1.fq", "pe_2.fq"]
    gdir, ref = need("star_chr19_dense", f"star_readid_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "--outSAMreadID", "Number", "--outSAMunmapped", "Within",
          "--outFilterType", "BySJout", "--outReadsUnmapped", "Fastx", "--quantMode", "TranscriptomeSAM",
          "--groupBases", "3000000"])
    for f in ["Aligned.out.bam", "Aligned.toTranscriptome.out.bam"]:
        assert records(tmp_path / f) == records(ref / f), f
    for f in ["Unmapped.out.mate1", "Unmapped.out.mate2"]:
        if has_ref(ref / f):
            assert same_file(tmp_path / f, ref / f), f


CLIP = {"se": "--clip5pNbases 3 --clip3pNbases 5 --clip3pAdapterSeq AAAAAAAAAAAA --clip3pAdapterMMp 0.1 "
              "--clip3pAfterAdapterNbases 2",
        "pe": "--clip5pNbases 2 4 --clip3pNbases 0 3 --clip3pAdapterSeq AGATCGGAAGAGC CTGTCTCTTATACAC "
              "--clip3pAdapterMMp 0.1 0.2 --clip3pAfterAdapterNbases 1"}


@pytest.mark.parametrize("case", ["se", "pe"])
def test_clipping(case, tmp_path):
    """--clip5pNbases, --clip3pNbases, --clip3pAdapterSeq/MMp, --clip3pAfterAdapterNbases (per mate): the clipped
    bases are soft-clipped in the genome and transcriptome BAMs."""
    from custar.cli import main

    reads = ["reads_se.fq"] if case == "se" else ["pe_1.fq", "pe_2.fq"]
    gdir, ref = need("star_chr19_dense", f"star_clip_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "--outSAMunmapped", "Within", "--outSAMattributes", "All",
          "--quantMode", "TranscriptomeSAM", "GeneCounts", "--groupBases", "3000000", *CLIP[case].split()])
    for f in ["Aligned.out.bam", "Aligned.toTranscriptome.out.bam"]:
        assert records(tmp_path / f) == records(ref / f), f
    for f in ["SJ.out.tab", "ReadsPerGene.out.tab"]:
        assert (tmp_path / f).read_text() == (ref / f).read_text(), f


@pytest.mark.parametrize("case", ["se", "pe", "nmax_se"])
def test_random_order(case, tmp_path):
    """--outMultimapperOrder Random: STAR's shuffles of the multimappers and the transcriptome primaries draw from
    one generator, in read order (BySJout: the held reads draw again in the second stage)."""
    from custar.cli import main

    reads = ["pe_1.fq", "pe_2.fq"] if case == "pe" else ["reads_se.fq"]
    if case == "nmax_se":
        extra = ["--outSAMmultNmax", "2", "--outSAMprimaryFlag", "AllBestScore"]
    else:
        extra = ["--runRNGseed", "777", "--quantMode", "TranscriptomeSAM", "--outSAMunmapped", "Within",
                 "--outFilterType", "BySJout"]
    gdir, ref = need("star_chr19_dense", f"star_random_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "--outMultimapperOrder", "Random", "--groupBases",
          "3000000", *extra])
    for f in ["Aligned.out.bam", "Aligned.toTranscriptome.out.bam"]:
        if has_ref(ref / f):
            assert records(tmp_path / f) == records(ref / f), f


CHIM = ("--chimSegmentMin 12 --chimJunctionOverhangMin 12 --chimScoreJunctionNonGTAG -4 --alignSJstitchMismatchNmax "
        "5 -1 5 5 --chimSegmentReadGapMax 3")


@pytest.mark.parametrize("case", ["se", "pe", "pechim", "fmt1"])
def test_chimeric(case, tmp_path):
    """Chimeric detection (chimericDetectionOld): Chimeric.out.junction, and the main outputs, which change too (STAR
    keeps every transcript of a window when it looks for chimeras)."""
    from custar.cli import main

    reads = {"se": ["reads_se.fq"], "pe": ["pe_1.fq", "pe_2.fq"], "pechim": ["pechim_1.fq", "pechim_2.fq"],
             "fmt1": ["reads_se.fq"]}[case]
    if case == "fmt1":
        extra = ["--outSAMtype", "None", "--chimSegmentMin", "15", "--chimOutJunctionFormat", "1", "--outFilterType",
                 "BySJout"]
    else:
        extra = ["--outSAMtype", "BAM", "Unsorted", *CHIM.split()]
        if case != "se":
            extra += ["--outSAMattrRGline", "ID:grp1", "SM:s"]
    gdir, ref = need("star_chr19_dense", f"star_chim_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--groupBases", "3000000", *extra])

    def body(p):  # the first comment line holds the command line
        return [x for x in p.read_text().splitlines() if not x.startswith("# 2.7.2a")]

    assert body(tmp_path / "Chimeric.out.junction") == body(ref / "Chimeric.out.junction")
    if case != "fmt1":
        assert records(tmp_path / "Aligned.out.bam") == records(ref / "Aligned.out.bam")
    assert (tmp_path / "SJ.out.tab").read_text() == (ref / "SJ.out.tab").read_text()


ARRIBA = ("--chimSegmentMin 10 --chimJunctionOverhangMin 10 --chimScoreMin 1 --chimScoreDropMax 30 "
          "--chimScoreJunctionNonGTAG 0 --chimScoreSeparation 1 --alignSJstitchMismatchNmax 5 -1 5 5 "
          "--chimSegmentReadGapMax 3")


@pytest.mark.parametrize("case", ["se", "pe"])
def test_chimeric_within_bam(case, tmp_path):
    """--chimOutType WithinBAM (SoftClip for single reads, HardClip and Junctions for pairs): the chimeric records
    (0x800, SA tags) replace the read's other outputs, in both BAM files."""
    from custar.cli import main

    reads = ["reads_se.fq"] if case == "se" else ["pechim_1.fq", "pechim_2.fq"]
    if case == "se":
        extra = ["--chimOutType", "WithinBAM", "SoftClip"]
    else:
        extra = ["--chimOutType", "WithinBAM", "HardClip", "Junctions", "--outSAMattributes", "NH", "HI", "AS", "nM",
                 "ch"]
    gdir, ref = need("star_chr19_dense", f"star_chimbam_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate", "--outSAMunmapped", "Within",
          "--quantMode", "GeneCounts", "--groupBases", "3000000", *extra, *ARRIBA.split()])
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam"]:
        assert records(tmp_path / f) == records(ref / f), f
    for f in ["SJ.out.tab", "ReadsPerGene.out.tab", "Chimeric.out.junction"]:
        if has_ref(ref / f):
            assert (tmp_path / f).read_text() == (ref / f).read_text(), f


@pytest.mark.parametrize("case", ["se", "pe"])
def test_chimeric_sam(case, tmp_path):
    """--chimOutType SeparateSAMold: Chimeric.out.sam (STAR's SAM writer on the two chimeric parts)."""
    from custar.cli import main

    reads = ["reads_se.fq"] if case == "se" else ["pechim_1.fq", "pechim_2.fq"]
    extra = (["--chimOutType", "SeparateSAMold", "Junctions"] if case == "se" else
             ["--chimOutType", "SeparateSAMold", "--outSAMattrRGline", "ID:g", "SM:s"])
    gdir, ref = need("star_chr19_dense", f"star_chimsam_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "None", "--outSAMattributes", "All", "--groupBases", "3000000", *extra,
          *CHIM.split()])

    def body(p):
        return [x for x in p.read_text().splitlines() if not x.startswith("@")]

    assert body(tmp_path / "Chimeric.out.sam") == body(ref / "Chimeric.out.sam")


FUSION = ("--chimSegmentMin 12 --chimJunctionOverhangMin 8 --chimOutJunctionFormat 1 --alignSJDBoverhangMin 10 "
          "--alignMatesGapMax 100000 --alignIntronMax 100000 --alignSJstitchMismatchNmax 5 -1 5 5 "
          "--chimMultimapScoreRange 3 --chimScoreJunctionNonGTAG -4 --chimMultimapNmax 20 --chimNonchimScoreDropMin 10 "
          "--alignInsertionFlush Right --alignSplicedMateMapLminOverLmate 0 --alignSplicedMateMapLmin 30")


@pytest.mark.parametrize("case", ["se", "pe", "pe_ranges"])
def test_chimeric_mult(case, tmp_path, monkeypatch):
    """--chimMultimapNmax > 0 (chimericDetectionMult, STAR-Fusion's options): the 20 columns of
    Chimeric.out.junction (_ranges: the pairs in ranges of 1 MiB, hundreds of them with thousands of transcripts in
    one of their own; the single reads' ranges add nothing to that and took a minute)."""
    from custar import align
    from custar.cli import main

    case, _, ranges = case.partition("_")
    if ranges:
        monkeypatch.setattr(align, "CHIM_MULT_BYTES", 1 << 20)

    reads = ["reads_se.fq"] if case == "se" else ["pechim_1.fq", "pechim_2.fq"]
    extra = [] if case == "se" else ["--outSAMattrRGline", "ID:GRPundef"]
    gdir, ref = need("star_chr19_dense", f"star_chimmult_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "--groupBases", "3000000", *FUSION.split(), *extra])

    def body(p):
        return [x for x in p.read_text().splitlines() if not x.startswith("# 2.7.2a")]

    assert body(tmp_path / "Chimeric.out.junction") == body(ref / "Chimeric.out.junction")
    assert records(tmp_path / "Aligned.out.bam") == records(ref / "Aligned.out.bam")


@pytest.mark.parametrize("case", ["pe", "pechim"])
def test_pe_overlap(case, tmp_path):
    """--peOverlapNbasesMin: overlapping mates merged and mapped as one read, whose alignments replace the pair's."""
    from custar.cli import main

    gdir, ref = need("star_chr19_dense", f"star_peov_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", str(DATA / f"{case}_1.fq"), str(DATA / f"{case}_2.fq"),
          "--outFileNamePrefix", f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "--peOverlapNbasesMin", "12",
          "--peOverlapMMp", "0.1", "--outSAMunmapped", "Within", "--outSAMattributes", "All", "--groupBases", "3000000"])
    assert records(tmp_path / "Aligned.out.bam") == records(ref / "Aligned.out.bam")
    assert (tmp_path / "SJ.out.tab").read_text() == (ref / "SJ.out.tab").read_text()


def test_star_fusion_options(tmp_path):
    """STAR-Fusion's options: chimericDetectionMult with merged mates (PEmerged)."""
    from custar.cli import main

    gdir, ref = need("star_chr19_dense", "star_fusion_pechim")
    main(["--genomeDir", str(gdir), "--readFilesIn", str(DATA / "pechim_1.fq"), str(DATA / "pechim_2.fq"),
          "--outFileNamePrefix", f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "--groupBases", "3000000",
          *FUSION.split(), "--peOverlapNbasesMin", "12", "--peOverlapMMp", "0.1", "--outSAMattrRGline", "ID:GRPundef"])

    def body(p):
        return [x for x in p.read_text().splitlines() if not x.startswith("# 2.7.2a")]

    assert body(tmp_path / "Chimeric.out.junction") == body(ref / "Chimeric.out.junction")
    assert records(tmp_path / "Aligned.out.bam") == records(ref / "Aligned.out.bam")


def test_pe_overlap_within_bam(tmp_path):
    """chimericDetectionOld on merged mates (WithinBAM): the chimeric parts converted back to the pair."""
    from custar.cli import main

    gdir, ref = need("star_chr19_dense", "star_peovbam_pechim")
    main(["--genomeDir", str(gdir), "--readFilesIn", str(DATA / "pechim_1.fq"), str(DATA / "pechim_2.fq"),
          "--outFileNamePrefix", f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate",
          "--chimOutType", "WithinBAM", "SoftClip", *ARRIBA.split(), "--peOverlapNbasesMin", "10",
          "--groupBases", "3000000"])
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam"]:
        assert records(tmp_path / f) == records(ref / f), f


@pytest.mark.parametrize("case", ["sj", "Gene_SJ", "nowl2"])
def test_solo_features(case, tmp_path):
    """STARsolo's SJ and GeneFull features (matrixSJ.mtx, matrixGeneFull.mtx, their stats), alone or together."""
    from custar.cli import main

    extra = {"sj": ["--outSAMtype", "None", "--soloFeatures", "SJ", "--outFilterType", "BySJout"],
             "Gene_SJ": ["--outSAMtype", "BAM", "Unsorted", "--soloFeatures", "Gene", "SJ"],
             "nowl2": ["--outSAMtype", "None", "--soloFeatures", "GeneFull", "SJ"]}[case]
    wl = "None" if case.startswith("nowl") else str(DATA / "wl_3M.txt")
    gdir, ref = need("star_chr19_dense", f"star_solo_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", str(DATA / "reads_se.fq"), str(DATA / "reads_bc.fq"),
          "--outFileNamePrefix", f"{tmp_path}/", "--soloType", "Droplet", "--soloCBwhitelist", wl,
          "--soloUMIlen", "12", "--groupBases", "3000000", *extra])
    names = sorted(p.name for p in (ref / "Solo.out").iterdir())
    assert sorted(p.name for p in (tmp_path / "Solo.out").iterdir()) == names
    for f in names:
        assert (tmp_path / "Solo.out" / f).read_bytes() == (ref / "Solo.out" / f).read_bytes(), f


def test_quality_conversion(tmp_path):
    """--outQSconversionAdd (qualities shifted within 33..126 in every output) and --readFilesPrefix."""
    from custar.cli import main

    gdir, ref = need("star_chr19_dense", "star_qs_pe")
    main(["--genomeDir", str(gdir), "--readFilesPrefix", f"{DATA}/", "--readFilesIn", "pe_1.fq", "pe_2.fq",
          "--outFileNamePrefix", f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "--outQSconversionAdd", "-10",
          "--outSAMunmapped", "Within", "--outReadsUnmapped", "Fastx", "--quantMode", "TranscriptomeSAM",
          "--groupBases", "3000000"])
    for f in ["Aligned.out.bam", "Aligned.toTranscriptome.out.bam"]:
        assert records(tmp_path / f) == records(ref / f), f
    for f in ["Unmapped.out.mate1", "Unmapped.out.mate2"]:
        assert same_file(tmp_path / f, ref / f), f


@pytest.mark.parametrize("case", ["gtfmap_se", "gtfmap_pe", "sjfile_se", "gtf2pass_pe"])
def test_annotations_at_mapping(case, tmp_path):
    """--sjdbGTFfile and --sjdbFileChrStartEnd at the mapping step: the transcript tables of <prefix>_STARgenome, the
    junctions inserted into the genome, and the outputs (with two passes too)."""
    from custar.cli import main

    nogtf = case != "sjfile_se"
    reads = ["reads_se.fq"] if case.endswith("se") else ["pe_1.fq", "pe_2.fq"]
    extra = {"gtfmap_se": ["--sjdbGTFfile", str(DATA / "chr19.gtf"), "--quantMode", "GeneCounts", "TranscriptomeSAM"],
             "gtfmap_pe": ["--sjdbGTFfile", str(DATA / "chr19.gtf"), "--sjdbOverhang", "99", "--quantMode", "GeneCounts",
                           "TranscriptomeSAM"],
             "sjfile_se": ["--sjdbFileChrStartEnd", str(DATA / "sj_extra.tab")],
             "gtf2pass_pe": ["--sjdbGTFfile", str(DATA / "chr19.gtf"), "--twopassMode", "Basic", "--quantMode",
                             "GeneCounts"]}[case]
    gdir, ref = need("star_chr19_nogtf" if nogtf else "star_chr19_dense", f"star_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "--groupBases", "3000000", *extra])
    for f in ["Aligned.out.bam", "Aligned.toTranscriptome.out.bam"]:
        if has_ref(ref / f):
            assert records(tmp_path / f) == records(ref / f), f
    for f in ["SJ.out.tab", "ReadsPerGene.out.tab"] + [f"_STARgenome/{x}" for x in
              ["exonGeTrInfo.tab", "exonInfo.tab", "geneInfo.tab", "transcriptInfo.tab", "sjdbList.fromGTF.out.tab",
               "sjdbList.out.tab", "sjdbInfo.txt"]]:
        if has_ref(ref / f):
            assert same_file(tmp_path / f, ref / f), f


@pytest.mark.parametrize("case", ["se", "pe"])
def test_sam_input(case, tmp_path):
    """--readFilesType SAM SE|PE: records read back (reversed ones turned back), their attributes appended to the
    BAM, SAM, transcriptome and Fastx outputs, and kept by BySJout."""
    from custar.cli import main

    gdir, ref = need("star_chr19_dense", f"star_samin_{case}")
    if case == "se":
        extra = ["--outSAMtype", "BAM", "Unsorted", "--outReadsUnmapped", "Fastx", "--quantMode", "TranscriptomeSAM"]
    else:
        extra = ["--outSAMtype", "SAM", "--outFilterType", "BySJout"]
    main(["--genomeDir", str(gdir), "--readFilesIn", str(DATA / f"in_{case}.sam"), "--readFilesType", "SAM",
          case.upper(), "--outFileNamePrefix", f"{tmp_path}/", "--outSAMunmapped", "Within", "--groupBases", "3000000",
          *extra])
    if case == "se":
        for f in ["Aligned.out.bam", "Aligned.toTranscriptome.out.bam"]:
            assert records(tmp_path / f) == records(ref / f), f
        assert (tmp_path / "Unmapped.out.mate1").read_bytes() == (ref / "Unmapped.out.mate1").read_bytes()
    else:
        def body(p):
            return [x for x in p.read_text().splitlines() if not x.startswith("@")]

        assert body(tmp_path / "Aligned.out.sam") == body(ref / "Aligned.out.sam")
    assert (tmp_path / "SJ.out.tab").read_text() == (ref / "SJ.out.tab").read_text()


@pytest.mark.parametrize("case", ["pe", "se", "bam"])
def test_signal(case, tmp_path):
    """--outWigType (bedGraph / wiggle, read1_5p / read2, stranded or not, RPM or raw) after mapping, and
    --runMode inputAlignmentsFromBAM."""
    from custar.cli import main

    if case == "bam":
        gdir, ref = need("star_sorted_pe", "star_wigbam")
        main(["--runMode", "inputAlignmentsFromBAM", "--inputBAMfile", str(gdir / "Aligned.sortedByCoord.out.bam"),
              "--outWigType", "bedGraph", "read2", "--outWigNorm", "None", "--outWigReferencesPrefix", "chr1",
              "--outFileNamePrefix", f"{tmp_path}/"])
    else:
        gdir, ref = need("star_chr19_dense", f"star_wig_{case}")
        reads = ["pe_1.fq", "pe_2.fq"] if case == "pe" else ["reads_se.fq"]
        extra = ["--outWigType", "bedGraph"] if case == "pe" else \
            ["--outWigType", "wiggle", "read1_5p", "--outWigStrand", "Unstranded", "--outWigNorm", "None"]
        main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
              f"{tmp_path}/", "--outSAMtype", "BAM", "SortedByCoordinate", "--groupBases", "3000000", *extra])
    names = sorted(p.name for p in ref.iterdir() if p.name.startswith("Signal"))
    assert names
    for f in names:
        assert same_file(tmp_path / f, ref / f), f


@pytest.mark.parametrize("case", ["wasp_se", "wasp_pe", "var_pe", "waspchim_pe"])
def test_variants(case, tmp_path):
    """--varVCFfile (vA, vG) and --waspOutputMode SAMtag (vW): the allele combinations remapped; with merged mates
    (no variants), and with WithinBAM chimeras (the vW of the read before)."""
    from custar.cli import main

    reads = ["reads_se.fq"] if case == "wasp_se" else \
        ["pechim_1.fq", "pechim_2.fq"] if case == "waspchim_pe" else ["pe_1.fq", "pe_2.fq"]
    extra = {"wasp_se": ["--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate", "--varVCFfile",
                         str(DATA / "chr19_se.vcf"), "--waspOutputMode", "SAMtag", "--outSAMattributes", "NH", "HI",
                         "AS", "nM", "vA", "vG", "--quantMode", "TranscriptomeSAM"],
             "wasp_pe": ["--outSAMtype", "BAM", "Unsorted", "--varVCFfile", str(DATA / "chr19_pe.vcf"),
                         "--waspOutputMode", "SAMtag", "--outSAMattributes", "NH", "HI", "AS", "nM", "NM", "vA", "vG",
                         "vW", "--outSAMunmapped", "Within"],
             "var_pe": ["--outSAMtype", "BAM", "Unsorted", "--varVCFfile", str(DATA / "chr19_pe.vcf"),
                        "--outSAMattributes", "NH", "HI", "vG", "vA", "--peOverlapNbasesMin", "10"],
             "waspchim_pe": ["--outSAMtype", "BAM", "Unsorted", "--chimOutType", "WithinBAM", "SoftClip",
                             *ARRIBA.split(), "--varVCFfile", str(DATA / "chr19_pechim.vcf"), "--waspOutputMode",
                             "SAMtag", "--outSAMattributes", "NH", "HI", "AS", "nM", "vA", "vG"]}[case]
    gdir, ref = need("star_chr19_dense", f"star_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--groupBases", "3000000", *extra])
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam", "Aligned.toTranscriptome.out.bam"]:
        if has_ref(ref / f):
            assert records(tmp_path / f) == records(ref / f), f


@pytest.mark.parametrize("case", [("UniqueIdentical", "0", "UniqueIdentical"),
                                  ("UniqueIdenticalNotMulti", "0", "UniqueIdenticalNotMulti"),
                                  ("UniqueIdentical", "7", "m2")])
def test_remove_duplicates(case, tmp_path):
    """--runMode inputAlignmentsFromBAM --bamRemoveDuplicatesType: Processed.out.bam."""
    from custar.cli import main

    mode, nb, ref_name = case
    src, ref = need("star_sorted_pe", f"star_dedup_{ref_name}")
    main(["--runMode", "inputAlignmentsFromBAM", "--inputBAMfile", str(src / "Aligned.sortedByCoord.out.bam"),
          "--bamRemoveDuplicatesType", mode, "--bamRemoveDuplicatesMate2basesN", nb, "--outFileNamePrefix",
          f"{tmp_path}/"])
    assert records(tmp_path / "Processed.out.bam") == records(ref / "Processed.out.bam")


@pytest.mark.slow
@pytest.mark.parametrize("case", ["nogtf", "dense", "sparse2", "cons"])
def test_genome_generate(case, tmp_path):
    """--runMode genomeGenerate: the genome, suffix array, SAindex and annotation files of STAR, byte for byte."""
    from custar.cli import main

    _, ref = need("chr19.fa", f"star_chr19_{case}")
    args = ["--runMode", "genomeGenerate", "--genomeDir", str(tmp_path / "g"), "--genomeFastaFiles",
            str(DATA / "chr19.fa"), "--genomeSAindexNbases", "11"]
    if case == "cons":
        args += ["--genomeConsensusFile", str(DATA / "chr19_consensus.tab")]
    elif case != "nogtf":
        args += ["--sjdbGTFfile", str(DATA / "chr19.gtf"), "--sjdbOverhang", "100", "--genomeSAsparseD",
                 "2" if case == "sparse2" else "1"]
    main(args)
    for f in sorted(p.name.removesuffix(".md5") for p in ref.iterdir()):
        if f in ("Log.out", "genomeParameters.txt"):
            continue
        assert same_file(tmp_path / "g" / f, ref / f), f
    mine = (tmp_path / "g" / "genomeParameters.txt").read_text().splitlines()[1:]
    theirs = (ref / "genomeParameters.txt").read_text().splitlines()[1:]
    paths = ("genomeFastaFiles", "sjdbGTFfile", "### ")  # (as given on the command line)
    assert [x for x in mine if not x.startswith(paths)] == [x for x in theirs if not x.startswith(paths)]


def test_lift_over(tmp_path):
    """--runMode liftOver: the GTF lifted with a chain file, and the lines that cannot be."""
    from custar.cli import main

    _, ref = need("chr19.chain", "star_liftover")
    main(["--runMode", "liftOver", "--genomeChainFiles", str(DATA / "chr19.chain"), "--sjdbGTFfile",
          str(DATA / "chr19.gtf"), "--outFileNamePrefix", f"{tmp_path}/"])
    for f in ["GTFliftOver_1.gtf", "GTFliftOver_1.gtf.unlifted"]:
        assert same_file(tmp_path / f, ref / f), f


def _run_cli(args, stdout_path):
    """custar in a process of its own, its standard output into a file (--outStd)."""
    import subprocess
    import sys

    import cupy as cp

    cp.get_default_memory_pool().free_all_blocks()  # (the GPU memory this process keeps cached, for the child)
    with open(stdout_path, "wb") as out:
        subprocess.run([sys.executable, "-c", "import sys; from custar.cli import main; main(sys.argv[1:])", *args],
                       stdout=out, check=True)


def _same_header(a: str, b: str) -> None:
    """The headers line by line, but for STAR's @PG line and the command lines."""
    la, lb = a.splitlines(), b.splitlines()
    assert len(la) == len(lb)
    for x, y in zip(la, lb, strict=True):
        if x.startswith("@CO\tuser command line:"):
            assert y.startswith("@CO\tuser command line:")
        elif x.startswith("@PG\tID:custar"):
            assert y.startswith("@PG\tID:STAR")
        else:
            assert x == y


@pytest.mark.parametrize("case", ["sam", "sorted"])
def test_header_options(case, tmp_path):
    """--outSAMheaderHD/PG/CommentFile (STAR's header order, SO:coordinate added to a given @HD), a read group,
    --readNameSeparator, and the output on the standard output (--outStd SAM / BAM_SortedByCoordinate)."""
    from bamrecords import header

    gdir, ref = need("star_chr19_dense", f"star_hdr_{case}")
    hdr = ["--outSAMheaderHD", "@HD", "VN:1.6", "SO:unsorted", "--outSAMheaderPG", "@PG", "ID:prev", "PN:aligner",
           "--outSAMheaderCommentFile", str(DATA / "hdr_comments.txt"), "--outSAMattrRGline", "ID:g1", "SM:x"]
    if case == "sam":
        args = ["--readFilesIn", str(DATA / "reads_se.fq"), "--outSAMtype", "SAM", "--readNameSeparator", ":",
                "--outStd", "SAM"]
        out = "Aligned.out.sam"
    else:
        args = ["--readFilesIn", str(DATA / "pe_1.fq"), str(DATA / "pe_2.fq"), "--outSAMtype", "BAM",
                "SortedByCoordinate", "--outStd", "BAM_SortedByCoordinate"]
        out = "Aligned.sortedByCoord.out.bam"
    _run_cli(["--genomeDir", str(gdir), "--outFileNamePrefix", f"{tmp_path}/", "--groupBases", "3000000",
              *hdr, *args], tmp_path / "stdout")
    assert not (tmp_path / out).exists()
    if case == "sam":
        mine, theirs = (tmp_path / "stdout").read_text(), (ref / out).read_text()
        _same_header("".join(x + "\n" for x in mine.splitlines() if x.startswith("@")),
                     "".join(x + "\n" for x in theirs.splitlines() if x.startswith("@")))
        assert [x for x in mine.splitlines() if not x.startswith("@")] == \
            [x for x in theirs.splitlines() if not x.startswith("@")]
    else:
        _same_header(header(tmp_path / "stdout"), header(ref / out))
        assert records(tmp_path / "stdout") == records(ref / out)
    assert (tmp_path / "SJ.out.tab").read_text() == (ref / "SJ.out.tab").read_text()


def test_read_name_separator_none(tmp_path):
    """--readNameSeparator none: the names of the pairs with their /1 and /2, the BAM file on the standard output."""
    gdir, ref = need("star_chr19_dense", "star_namesep_pe")
    _run_cli(["--genomeDir", str(gdir), "--readFilesIn", str(DATA / "pe_1.fq"), str(DATA / "pe_2.fq"),
              "--outFileNamePrefix", f"{tmp_path}/", "--groupBases", "3000000", "--outSAMtype", "BAM", "Unsorted",
              "--readNameSeparator", "none", "--outStd", "BAM_Unsorted"], tmp_path / "stdout")
    assert records(tmp_path / "stdout") == records(ref / "Aligned.out.bam")


def test_two_pass_reads_n(tmp_path):
    """--twopass1readsN: the 1st pass on the first reads only."""
    from custar.cli import main

    gdir, ref = need("star_chr19_dense", "star_2pass1n_se")
    main(["--genomeDir", str(gdir), "--readFilesIn", str(DATA / "reads_se.fq"), "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "--twopassMode", "Basic", "--twopass1readsN", "20000",
          "--groupBases", "3000000"])
    for f in ["_STARpass1/SJ.out.tab", "SJ.out.tab"]:
        assert same_file(tmp_path / f, ref / f), f
    assert records(tmp_path / "Aligned.out.bam") == records(ref / "Aligned.out.bam")
    assert (tmp_path / "Log.final.out").read_text().splitlines()[5:] == \
        (ref / "Log.final.out").read_text().splitlines()[5:]


ADDSEQ = {
    "se": ("star_chr19_dense", ["reads_se.fq"], ["--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate"]),
    "nogtf_pe": ("star_chr19_nogtf", ["pe_1.fq", "pe_2.fq"], ["--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate"]),
    "keeponly_se": ("star_chr19_dense", ["reads_se.fq"],
                    ["--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate", "--outSAMunmapped", "Within",
                     "--outSAMfilter", "KeepOnlyAddedReferences"]),
    "keepall_pe": ("star_chr19_dense", ["pe_1.fq", "pe_2.fq"],
                   ["--outSAMtype", "BAM", "Unsorted", "--outSAMunmapped", "Within", "KeepPairs", "--quantMode",
                    "TranscriptomeSAM", "GeneCounts", "--outSAMfilter", "KeepAllAddedReferences"]),
    "2pass_se": ("star_chr19_dense", ["reads_se.fq"],
                 ["--outSAMtype", "BAM", "Unsorted", "--twopassMode", "Basic", "--sjdbInsertSave", "All"]),
}


@pytest.mark.parametrize("case", list(ADDSEQ))
def test_added_sequences(case, tmp_path):
    """--genomeFastaFiles at the mapping step (the sequences inserted into the loaded genome, its SA and SAindex),
    with --outSAMfilter, the transcriptome, and the 2-pass genome built on it (byte for byte)."""
    from bamrecords import header

    from custar.cli import main

    gname, reads, opts = ADDSEQ[case]
    gdir, ref = need(gname, f"star_addseq_{case}")
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--groupBases", "3000000", "--genomeFastaFiles", str(DATA / "extra1.fa"),
          str(DATA / "extra2.fa"), *opts])
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam", "Aligned.toTranscriptome.out.bam"]:
        if has_ref(ref / f):
            assert records(tmp_path / f) == records(ref / f), f
    _same_header(header(tmp_path / "Aligned.out.bam"), header(ref / "Aligned.out.bam"))
    for f in ["SJ.out.tab", "ReadsPerGene.out.tab", "_STARpass1/SJ.out.tab", "_STARgenome/sjdbList.out.tab",
              "_STARgenome/Genome", "_STARgenome/SA", "_STARgenome/SAindex"]:
        if has_ref(ref / f):
            assert same_file(tmp_path / f, ref / f), f
    assert (tmp_path / "Log.final.out").read_text().splitlines()[5:] == \
        (ref / "Log.final.out").read_text().splitlines()[5:]


PACKED = {
    "se_dense": ("star_chr19_dense", ["reads_se.fq"], "oracle_se_dense", []),
    "pe_sparse": ("star_chr19_sparse2", ["pe_1.fq", "pe_2.fq"], "star_sparse_pe", []),
    "2pass_pe": ("star_chr19_dense", ["pe_1.fq", "pe_2.fq"], "star_2pass_pe",
                 ["--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate", "--twopassMode", "Basic",
                  "--sjdbInsertSave", "All"]),
    "addseq_se": ("star_chr19_dense", ["reads_se.fq"], "star_addseq_se",
                  ["--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate", "--genomeFastaFiles",
                   str(DATA / "extra1.fa"), str(DATA / "extra2.fa")]),
    "chimbam_pe": ("star_chr19_dense", ["pechim_1.fq", "pechim_2.fq"], "star_chimbam_pe",
                   ["--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate", "--outSAMunmapped", "Within",
                    "--quantMode", "GeneCounts", "--chimOutType", "WithinBAM", "HardClip", "Junctions",
                    "--outSAMattributes", "NH", "HI", "AS", "nM", "ch", *ARRIBA.split()]),
}


@pytest.mark.parametrize("case", list(PACKED))
def test_packed_genome(case, tmp_path):
    """--genomePacked: the genome as 2 bits per base on the GPU gives STAR's outputs (also when junctions or
    sequences are inserted into it, which unpacks and packs it again)."""
    from custar.cli import main

    gname, reads, ref, opts = PACKED[case]
    gdir, rd = need(gname, ref)
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--groupBases", "3000000", "--genomePacked", *opts])
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam"]:
        if has_ref(rd / f) and (tmp_path / f).exists():
            assert records(tmp_path / f) == records(rd / f), f
    for f in ["SJ.out.tab", "Chimeric.out.junction", "_STARgenome/Genome", "_STARgenome/SA", "_STARgenome/SAindex"]:
        if has_ref(rd / f):
            assert same_file(tmp_path / f, rd / f), f


def test_two_pass_from_stdin(tmp_path):
    """--twopassMode Basic with the reads on the standard input (read twice: custar copies them once first)."""
    import subprocess
    import sys

    gdir, ref = need("star_chr19_dense", "star_2pass_se")
    with open(DATA / "reads_se.fq", "rb") as fh:
        subprocess.run([sys.executable, "-c", "import sys; from custar.cli import main; main(sys.argv[1:])",
                        "--genomeDir", str(gdir), "--readFilesIn", "-", "--outFileNamePrefix", f"{tmp_path}/",
                        "--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate", "--twopassMode", "Basic",
                        "--sjdbInsertSave", "All", "--groupBases", "3000000"], stdin=fh, check=True)
    assert not (tmp_path / "_STARtmp").exists()
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam"]:
        assert records(tmp_path / f) == records(ref / f), f
    for f in ["_STARpass1/SJ.out.tab", "SJ.out.tab", "_STARgenome/SA"]:
        assert same_file(tmp_path / f, ref / f), f


@pytest.mark.slow
@pytest.mark.parametrize("gib, split", [(2, True), (6, False)])
def test_groups_split_when_out_of_gpu_memory(gib, split, tmp_path):
    """The CuPy pool capped in a process of its own (the 4 Mb group of pairs stitches in one chunk without a cap): in
    6 GiB the group stitches in chunks (about 6); in 2 GiB its packed transcripts do not fit with the rest, and it is
    aligned in pieces of its reads. The same output either way."""
    import subprocess
    import sys

    gdir, ref = need("star_chr19_dense", "star_bysj_pe")
    code = (f"import sys, cupy as cp; cp.get_default_memory_pool().set_limit(size={gib} * 2**30); "
            "from custar.cli import main; main(sys.argv[1:])")
    p = subprocess.run([sys.executable, "-c", code, "--genomeDir", str(gdir), "--readFilesIn", str(DATA / "pe_1.fq"),
                        str(DATA / "pe_2.fq"), "--outFileNamePrefix", f"{tmp_path}/", "--outSAMtype", "BAM",
                        "Unsorted", "SortedByCoordinate", "--outFilterType", "BySJout", "--quantMode", "GeneCounts",
                        "--outSAMunmapped", "Within"], capture_output=True, text=True, check=True)
    assert ("did not fit in GPU memory" in p.stderr) == split
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam"]:
        assert records(tmp_path / f) == records(ref / f), f
    for f in ["SJ.out.tab", "ReadsPerGene.out.tab"]:
        assert (tmp_path / f).read_text() == (ref / f).read_text(), f


@pytest.mark.slow
def test_groups_split_when_a_launch_runs_out_of_memory(tmp_path, monkeypatch, capsys):
    """A kernel launch without room (CUDA's error, not CuPy's) splits the group too, in both passes of --twopassMode
    Basic: the same 1st pass junctions, genome and output as STAR (align_batch fails on more than 16000 mates: a
    group of 3 Mb holds about 30000)."""
    import cupy as cp

    from custar import run
    from custar.cli import main

    real = run.align_batch

    def align_batch(g, codes, offsets, lengths, *a, **k):
        if lengths.size > 16000:
            raise cp.cuda.driver.CUDADriverError(2)  # CUDA_ERROR_OUT_OF_MEMORY
        return real(g, codes, offsets, lengths, *a, **k)

    monkeypatch.setattr(run, "align_batch", align_batch)
    gd, rd = need("star_chr19_dense", "star_2pass_pe")
    main(["--genomeDir", str(gd), "--readFilesIn", str(DATA / "pe_1.fq"), str(DATA / "pe_2.fq"), "--outFileNamePrefix",
          f"{tmp_path}/", "--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate", "--twopassMode", "Basic",
          "--sjdbInsertSave", "All", "--groupBases", "3000000"])
    assert capsys.readouterr().err.count("did not fit in GPU memory") >= 2  # (each pass)
    for f in ["_STARpass1/SJ.out.tab", "_STARgenome/sjdbList.out.tab", "_STARgenome/Genome", "_STARgenome/SA",
              "_STARgenome/SAindex", "SJ.out.tab"]:
        assert same_file(tmp_path / f, rd / f), f
    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam"]:
        assert records(tmp_path / f) == records(rd / f), f


@pytest.mark.slow
@pytest.mark.parametrize("case", ["pe", "se", "chimbam", "chimmult", "peov", "wasp"])
def test_stitching_in_chunks(case, tmp_path, monkeypatch):
    """Stitching in many chunks of reads (the room for transcripts of each chunk, then packed) gives STAR's output:
    single-end and paired reads, chimeric detection (old and Mult), merged mates, WASP (its remapping stitches in
    chunks too)."""
    from custar import align
    from custar.cli import main

    monkeypatch.setattr(align, "STITCH_CHUNK_BYTES", 2048 << 20)  # a few chunks per group (512 MiB: 4x more, as good)
    chunks = [0]
    real = align.stitch

    def stitch(*a, **k):
        chunks[0] += k.get("read_range") is not None
        return real(*a, **k)

    monkeypatch.setattr(align, "stitch", stitch)
    pe, pechim = ["pe_1.fq", "pe_2.fq"], ["pechim_1.fq", "pechim_2.fq"]
    reads, ref, opts = {
        "pe": (pe, "oracle_pe_dense", ["--outSAMtype", "BAM", "Unsorted"]),
        "se": (["reads_se.fq"], "oracle_se_dense", ["--outSAMtype", "BAM", "Unsorted"]),
        "chimbam": (pechim, "star_chimbam_pe",
                    ["--outSAMtype", "BAM", "Unsorted", "SortedByCoordinate", "--outSAMunmapped", "Within",
                     "--quantMode", "GeneCounts", "--chimOutType", "WithinBAM", "HardClip", "Junctions",
                     "--outSAMattributes", "NH", "HI", "AS", "nM", "ch", *ARRIBA.split()]),
        "chimmult": (pechim, "star_chimmult_pe",
                     ["--outSAMtype", "BAM", "Unsorted", *FUSION.split(), "--outSAMattrRGline", "ID:GRPundef"]),
        "peov": (pechim, "star_peov_pechim",
                 ["--outSAMtype", "BAM", "Unsorted", "--peOverlapNbasesMin", "12", "--peOverlapMMp", "0.1",
                  "--outSAMunmapped", "Within", "--outSAMattributes", "All"]),
        "wasp": (pe, "star_wasp_pe",
                 ["--outSAMtype", "BAM", "Unsorted", "--varVCFfile", str(DATA / "chr19_pe.vcf"), "--waspOutputMode",
                  "SAMtag", "--outSAMattributes", "NH", "HI", "AS", "nM", "NM", "vA", "vG", "vW",
                  "--outSAMunmapped", "Within"]),
    }[case]
    gdir, rd = need("star_chr19_dense", ref)
    main(["--genomeDir", str(gdir), "--readFilesIn", *[str(DATA / r) for r in reads], "--outFileNamePrefix",
          f"{tmp_path}/", "--groupBases", "3000000", *opts])
    assert chunks[0] >= 2

    def body(p):
        return [x for x in p.read_text().splitlines() if not x.startswith("# 2.7.2a")]

    for f in ["Aligned.out.bam", "Aligned.sortedByCoord.out.bam"]:
        if has_ref(rd / f):
            assert records(tmp_path / f) == records(rd / f), f
    for f in ["SJ.out.tab", "Chimeric.out.junction", "ReadsPerGene.out.tab"]:
        if has_ref(rd / f):
            assert body(tmp_path / f) == body(rd / f), f


def test_stitch_budget():
    """The stitching budget: a quarter of what the pool's limit leaves (and of the GPU's free memory without a
    limit), the caller's own buffer counted in, and nothing when nothing is left (no floor)."""
    import cupy as cp

    from custar import align

    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    free = cp.cuda.runtime.memGetInfo()[0]
    assert 0 < align._stitch_budget(release=True) <= free * align.STITCH_FREE_SHARE
    held = cp.empty(64 << 20, cp.uint8)
    try:
        pool.free_all_blocks()
        pool.set_limit(size=pool.total_bytes() + (100 << 20))
        assert align._stitch_budget(release=True) == 25 << 20
        assert align._stitch_budget(release=True, own=held.nbytes) == (100 + 64) * (1 << 20) // 4
        pool.free_all_blocks()
        pool.set_limit(size=pool.total_bytes())
        assert align._stitch_budget(release=True) == 0
    finally:
        pool.set_limit(size=0)
        del held


def test_bgzf_blocks_on_the_host():
    """The writer's fallback when the GPU has no room for nvCOMP's buffers: zlib on the host, the same blocks of the
    same data as on the GPU (stored blocks included)."""
    import gzip

    import cupy as cp
    import numpy as np

    from custar.bamout import bgzf_blocks, bgzf_blocks_host

    def isizes(b):
        out, i = [], 0
        while i < len(b):
            s = int.from_bytes(b[i + 16 : i + 18], "little") + 1
            out.append(int.from_bytes(b[i + s - 4 : i + s], "little"))
            i += s
        return out

    rng = np.random.default_rng(0)
    for n in (1, 65280, 65281, 300000):
        d = np.concatenate([rng.integers(0, 4, n // 2, dtype=np.uint8), rng.integers(0, 256, n - n // 2, np.uint8)])
        host = bgzf_blocks_host(d, 2)
        gpu = bgzf_blocks(cp.asarray(d), 2).get().tobytes()
        assert gzip.decompress(host) == d.tobytes() == gzip.decompress(gpu)
        assert isizes(host) == isizes(gpu)


def test_bam_writer_without_gpu_room(tmp_path, monkeypatch):
    """The writer when the GPU has no room to compress: the pool out of memory, a kernel launch out of memory, or
    nvCOMP failing (its allocations) take the piece to zlib on the host; a full pool for the incomplete block's
    bytes too. The file holds the bytes written, in order."""
    import gzip

    import cupy as cp
    import numpy as np

    from custar import bamout
    from custar.bamout import BamWriter

    real, calls = bamout.bgzf_blocks, [0]
    errors = [None, cp.cuda.memory.OutOfMemoryError(1 << 30, 0, 0), cp.cuda.driver.CUDADriverError(2),
              RuntimeError("nvCOMP Deflate compression failed on some chunks")]

    def flaky(data, level):
        e = errors[calls[0] % len(errors)]
        calls[0] += 1
        if e is not None:
            raise e
        return real(data, level)

    monkeypatch.setattr(bamout, "PIECE_BYTES", 4 * 65280)
    monkeypatch.setattr(bamout, "bgzf_blocks", flaky)
    rng = np.random.default_rng(1)
    parts = [rng.integers(0, 8, int(n), dtype=np.uint8) for n in (17, 65280, 3, 900_001, 65279, 2_000_000, 1)]
    with BamWriter(tmp_path / "a.bam") as w:
        for p in parts:
            w.write(cp.asarray(p))
    assert calls[0] >= 8  # (each kind twice)
    assert gzip.decompress((tmp_path / "a.bam").read_bytes()) == b"".join(p.tobytes() for p in parts)

    monkeypatch.setattr(bamout, "bgzf_blocks", real)
    pool = cp.get_default_memory_pool()
    d = [cp.asarray(p) for p in parts]
    cp.cuda.Device().synchronize()
    w = BamWriter(tmp_path / "b.bam")
    pool.free_all_blocks()
    pool.set_limit(size=pool.used_bytes())  # nothing more for the writer
    try:
        for x in d:
            w.write(x)
        w.close()
    finally:
        pool.set_limit(size=0)
    assert gzip.decompress((tmp_path / "b.bam").read_bytes()) == b"".join(p.tobytes() for p in parts)


def test_bam_writer_keeps_short_writes(tmp_path):
    """Bytes shorter than a BGZF block (the header) wait in the writer, copied on its stream: the writer is done with
    the caller's bytes before it lets them go, even while its stream is late (busy here; under another process's
    work on a shared GPU), and the caller's next arrays reuse their memory at once."""
    import gzip

    import cupy as cp
    import numpy as np

    from custar.bamout import BamWriter

    spin = cp.RawKernel(r"""extern "C" __global__ void spin(long long n) {
        long long t0 = clock64(); while (clock64() - t0 < n) {} }""", "spin")
    head = np.frombuffer(b"BAM\x01" + bytes(range(256)) * 40, np.uint8)
    cp.arange(100, dtype=cp.uint8)[3:].copy()  # (the copy kernel loaded: a module load would wait for the stream)
    cp.cuda.Device().synchronize()
    w = BamWriter(tmp_path / "x.bam")
    with w._stream:
        spin((1,), (1,), (np.int64(2_000_000_000),))  # about a second
    d = cp.asarray(head)
    w.write(d)
    del d
    w._q.join()
    cp.zeros(head.size, cp.uint8)  # the block of d, if the writer gave it back
    w.close()
    assert gzip.decompress((tmp_path / "x.bam").read_bytes()) == head.tobytes()
