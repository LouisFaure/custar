"""Reads to BAM: STAR's mapping (--runMode alignReads) on the GPU, group by group."""

from __future__ import annotations

import os
import shutil
import stat
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from . import _kernels as K
from .align import BLOCK, StitchTooBig, align_batch, prepare, wasp_types
from .bamout import BamWriter
from .chimeric import junction_lines, sam_lines
from .fastq import ReadBatch, read_groups, separators, trim_names
from .genome import Genome
from .junctions import collapse, filter_sj, read_junctions, write_sj
from .logs import Stats
from .options import StarOptions, derived, quant_modes, rg_lines, unmapped_mode
from .output import bam_header, bam_records, rg_table, sam_header, unmapped_fastx
from .quant import GeneCounts, TranscriptomeSAM, star_rng, uniform
from .sortbam import SortedRecords


def align_reads(
    genome: str | Path | Genome,
    r1: str | Path,
    out_prefix: str | Path,
    r2: str | Path | None = None,
    opt: StarOptions | None = None,
    group_bases: int = 50_000_000,
    level: int = 1,
    command_line: str = "",
    verbose: bool = False,
    sorted_coord: bool = False,
    unsorted: bool = True,
    sam: bool = False,
    genome_fasta: list | None = None,
    suffix_max: int = -1,
    genome_packed: bool = False,
) -> dict:
    """Align reads (pairs when r2 is given) and write, as STAR 2.7.2a: ``<out_prefix>Aligned.out.bam`` (the
    records in input order, as STAR writes them with --runThreadN 1; ``unsorted``),
    ``Aligned.sortedByCoord.out.bam`` (``sorted_coord``), ``Aligned.out.sam`` (``sam``, the records of the unsorted
    BAM as STAR's SAM output writes them), ``SJ.out.tab``, ``Log.final.out`` and, with
    --quantMode GeneCounts, ``ReadsPerGene.out.tab``.

    With --outFilterType BySJout, the reads with an unannotated junction are held, then aligned again once the
    junctions of all the reads are known, keeping only the alignments whose unannotated junctions passed the filters
    of SJ.out.tab; their records come after the others, as in STAR."""
    import cupy as cp

    stats = Stats()
    opt = opt or StarOptions()
    Path(f"{out_prefix}x").parent.mkdir(parents=True, exist_ok=True)
    if opt.outFilterType not in ("Normal", "BySJout"):
        raise ValueError("--outFilterType: Normal or BySJout")
    from .options import cr4_adapter

    cr4_adapter(opt)  # (the clipping options checked before the genome is loaded)
    by_sj = opt.outFilterType == "BySJout"
    t0 = time.perf_counter()
    sam_in = _sam_input(opt)
    two = r2 is not None or sam_in == "PE"  # two mates per read in the input
    if cr4_adapter(opt) is not None and two and opt.soloType == "None":
        raise ValueError("--clipAdapterType CellRanger4: single reads only")
    spool = None
    if opt.twopassMode == "Basic":  # the reads are read twice: pipes, standard input and URLs copied once first
        r1, r2, spool = _spool_inputs(r1, r2, Path(f"{out_prefix}_STARtmp"))
    groups = _read_files(r1, r2, group_bases, sam_in)
    # (STARsolo reads both files as pairs, then aligns the first alone)
    g = genome if isinstance(genome, Genome) else Genome.load(genome, packed=genome_packed)
    if opt.outSAMfilter[0] != "None" and not genome_fasta:
        raise ValueError("--outSAMfilter KeepOnlyAddedReferences OR KeepAllAddedReferences options can only be used "
                         "if references are added on-the-fly with --genomeFastaFiles")
    if genome_fasta:  # Genome::insertSequences: the extra sequences after the chromosomes
        from .addseq import insert_sequences

        if isinstance(genome, Genome):
            raise ValueError("--genomeFastaFiles at the mapping step: give the genome directory (the genome changes)")
        insert_sequences(g, [str(x) for x in genome_fasta], opt, suffix_max)
    if opt.twopassMode not in ("None", "Basic"):
        raise ValueError("--twopassMode: None or Basic")
    if opt.twopass1readsN != -1 and opt.twopassMode == "None":
        raise ValueError("--twopass1readsN is defined, but --twopassMode is not defined")
    if opt.twopassMode != "None" and opt.twopass1readsN == 0:
        raise ValueError("--twopass1readsN = 0 in the 2-pass mode")
    if opt.varVCFfile != "-":  # Variation: the SNPs, on the GPU for the kernels
        import cupy as cp

        from .vcf import load_vcf

        loci, nts = load_vcf(opt.varVCFfile, g.chr_names, g.chr_start)
        g.snp = (cp.asarray(loci), cp.asarray(nts.reshape(-1)))
    wasp_on = opt.waspOutputMode == "SAMtag"
    wasp_last = [-1]  # the waspType of the last read that went through waspMap (chimeric records of WithinBAM)
    gtf = opt.sjdbGTFfile != "-"
    loci = None  # sjdbLoci: the junctions inserted at the 1st pass (and again with the 2nd pass ones)
    tr_dir = Path(f"{out_prefix}_STARgenome") if gtf else g.dir  # Transcriptome's trInfoDir
    if gtf or opt.sjdbFileChrStartEnd[0] != "-":  # sjdbInsert.pass1: annotations inserted before mapping
        loci = _insert_annotations(g, opt, out_prefix)
    if opt.twopassMode == "Basic":
        _two_pass_insert(g, r1, r2, opt, group_bases, out_prefix, solo_mode=opt.soloType != "None", loci=loci)
    prepare(g, opt, stage=1 if by_sj else 0)
    gh = g.host_view()
    t_load = time.perf_counter() - t0
    stats.time_start_map = time.time()
    solo = None
    if opt.soloType != "None":
        from .solo import Solo

        t = time.perf_counter()
        tdb = TranscriptomeSAM(tr_dir, opt)
        solo = Solo(opt, tdb, tdb.gene_ids, tdb.gene_names, tr_dir)
        t_solo_init = time.perf_counter() - t
        if r2 is None:
            raise ValueError("STARsolo: --readFilesIn cDNA_read barcode_read")
    from .options import solo_tags

    want_tags = solo_tags(opt)
    snp = rbc = None
    if want_tags or opt.soloSNPsites != "-":
        from .alleles import CellSNP, ReadBarcodes

        what = "--outSAMattributes CB UB" if want_tags else "--soloSNPsites"
        if solo is None:
            raise ValueError(f"{what}: needs STARsolo (--soloType Droplet or CB_UMI_Simple)")
        if solo.ub_feature == "SJ":
            raise ValueError(f"{what}: the first of --soloFeatures is Gene or GeneFull (its UMIs give the UB tag)")
        if opt.soloUMIdedup[0] != "1MM_All":
            raise ValueError(f"{what}: the UB tag follows --soloUMIdedup 1MM_All (the first one given)")
        if want_tags and not sorted_coord:
            raise ValueError("--outSAMattributes CB UB: only in the sorted BAM (--outSAMtype BAM SortedByCoordinate)")
        if opt.soloSNPsites != "-":
            if opt.soloSNPminMAPQ < 0 or opt.soloSNPminLEN < 0:
                raise ValueError("--soloSNPminMAPQ, --soloSNPminLEN: 0 or more")
            snp = CellSNP(opt, g.chr_names, g.chr_start, g.chr_length)
        rbc = ReadBarcodes(solo, unmapped=unmapped_mode(opt) > 0)
        solo.ub_needed = True
    paired = two and solo is None
    tm = {"wait_reads": 0.0, "align": 0.0, "records": 0.0, "write": 0.0, "stats": 0.0}
    rgs = rg_lines(opt)
    n_files = len(str(r1).split(","))
    if len(rgs) > 1 and len(rgs) != n_files:
        raise ValueError(f"--outSAMattrRGline: {len(rgs)} read groups for {n_files} read files")
    rg_ids = [x.split("\t")[1][3:].encode() for x in rgs] or [b""]
    rg_ids = rg_ids * n_files if len(rg_ids) == 1 else rg_ids
    rg_tab = rg_table(rg_ids)
    um = unmapped_mode(opt)
    gc = GeneCounts(tr_dir) if "GeneCounts" in quant_modes(opt) else None
    ts = TranscriptomeSAM(tr_dir, opt) if "TranscriptomeSAM" in quant_modes(opt) else None
    srt = SortedRecords() if sorted_coord else None
    if opt.outMultimapperOrder not in ("Old_2.4", "Random"):
        raise ValueError("--outMultimapperOrder: Old_2.4 or Random")
    rng = star_rng(opt) if opt.outMultimapperOrder == "Random" else None
    sjs, sj1, held = [], [], []
    n_reads = 0

    def process(batch, w, wq) -> None:
        nonlocal n_reads
        rg_id = rg_tab
        bc = None
        if solo is not None:  # the cDNA reads align alone, the barcode reads go to STARsolo
            whole = batch  # BySJout holds the reads with their barcode reads
            batch, bc = _split_mates(batch)
        t = time.perf_counter()
        al = _align(g, batch, paired, opt, chim=chim and stage < 2, held=stage == 2)
        if verbose:
            cp.cuda.Device().synchronize()
        tm["align"] += time.perf_counter() - t
        if by_sj and stage == 1:
            sj1.append(read_junctions(al))  # every mapped read, held or not
            h = _hold(al)
            if h.size:
                held.append(_subset(whole, h, True) if solo is not None else _subset(batch, h, paired))
        # (after the hold: the held reads draw for their shuffle, not for quantTranscriptome)
        u_tr = _random_order(al, rng, ts is not None, opt.outFilterMultimapNmax) if rng is not None else None
        wasp = None
        if wasp_on:
            wt = wasp_types(al, g, opt)
            wasp = (wt, _stale_wasp(al, wt, wasp_last))
        t = time.perf_counter()
        recs = keys = srecs = None
        if srt is not None:
            srecs, keys = bam_records(al, batch, paired, sort_keys=True, rg=rg_id, unmapped=um, both=w is not None,
                                      mult_nmax=opt.outSAMmultNmax, chrs=chr_tab, wasp=wasp)
        if w is not None:
            # KeepPairs adds records to the unsorted BAM only
            recs = srecs if srecs is not None and um != 2 else bam_records(al, batch, paired, rg=rg_id, unmapped=um,
                                                                            mult_nmax=opt.outSAMmultNmax,
                                                                            chrs=chr_tab, wasp=wasp)
        if verbose:
            cp.cuda.Device().synchronize()
        tm["records"] += time.perf_counter() - t
        t = time.perf_counter()
        if w is not None:
            w.write(recs)
        if sw is not None:
            sw.write(bam_records(al, batch, paired, rg=rg_id, unmapped=um, mult_nmax=opt.outSAMmultNmax,
                                 sam=True, chrs=chr_tab).get().tobytes())
        if srt is not None:
            srt.add(srecs, keys)
        tm["write"] += time.perf_counter() - t
        t = time.perf_counter()
        stats.add(al)
        if cj is not None:
            cj.write(junction_lines(al, batch, paired, chr_tab, rg_tab, bool(rgs)))
        if cs is not None:
            cs.write(sam_lines(al, batch, paired, rg_tab, chr_tab))
        sjs.append(read_junctions(al))
        if gc is not None:
            gc.add(al)
        if ts is not None:
            um_recs = bam_records(al, batch, paired, rg=rg_id, unmapped=um, only_unmapped=True) if um else None
            wq.write(ts.records(al, batch, paired, rg_id, um_recs, u_tr, wasp[0] if wasp is not None else None))
        if fx is not None:
            fx[0].write(unmapped_fastx(al, batch, paired, 0, bc if solo is not None else None))
            if paired:
                fx[1].write(unmapped_fastx(al, batch, paired, 1))
            elif solo is not None:
                fx[1].write(unmapped_fastx(al, batch, paired, 2, bc))
        if solo is not None:
            from .align import struct_sizes

            nTr = al.res.view(cp.uint32).reshape(len(al.reads), struct_sizes()["ReadRes"] // 4)[:, 1]
            info = solo.add(al, bc, nTr, ts.allow if ts is not None else 3)
            if rbc is not None:
                ids = (batch.read_ids.astype(cp.int64) if batch.read_ids is not None else
                       batch.first_id + cp.arange(len(al.reads), dtype=cp.int64))
                has = snp.add(al, info, ids, batch.filt) if snp is not None else None
                rbc.add(info, ids, keep=None if want_tags else has)
        tm["stats"] += time.perf_counter() - t
        n_reads += len(al.reads)

    max_reads = [0]  # reads (pairs) aligned at once at most, 0: a whole group; set when a group does not fit

    def run_batch(batch, w, wq) -> None:
        _in_pieces(batch, two, lambda b: process(b, w, wq), max_reads)

    if opt.outSAMreadID not in ("Standard", "Number"):
        raise ValueError("--outSAMreadID: Standard or Number")
    chim = opt.chimSegmentMin > 0
    if chim:
        types = set(opt.chimOutType)
        if not types <= {"Junctions", "SeparateSAMold", "WithinBAM", "HardClip", "SoftClip"}:
            raise ValueError("--chimOutType: Junctions, SeparateSAMold, WithinBAM [HardClip|SoftClip]")
        if opt.chimMultimapNmax > 0 and types != {"Junctions"}:
            raise ValueError("--chimMultimapNmax > 0 (chimericDetectionMult) only works with --chimOutType Junctions")
        if "WithinBAM" in types and not (unsorted or sorted_coord):
            raise ValueError("--chimOutType WithinBAM requires BAM output (--outSAMtype BAM ...)")
        if not set(opt.chimOutJunctionFormat) <= {0, 1}:
            raise ValueError("--chimOutJunctionFormat: 0 or 1")
        if solo is not None:
            raise ValueError("chimeric detection with STARsolo: not supported")
        if opt.clipAdapterType != "Hamming":
            raise ValueError("chimeric detection with --clipAdapterType CellRanger4: not supported")
    if sam and opt.varVCFfile != "-" and ({13, 14, 15} & set(derived(opt)["attr"])):
        raise ValueError("vA, vG and vW are BAM attributes (STAR's SAM output has none)")
    if opt.waspOutputMode == "SAMtag" and not (unsorted or sorted_coord):
        raise ValueError("--waspOutputMode requires BAM output")
    if opt.outWigType[0] != "None" and not sorted_coord:
        raise ValueError("--outWigType requires --outSAMtype BAM SortedByCoordinate")
    if opt.outReadsUnmapped not in ("None", "Fastx"):
        raise ValueError("--outReadsUnmapped: None or Fastx")
    std = {"Log": None, "SAM": "Aligned.out.sam", "BAM_Unsorted": "Aligned.out.bam",
           "BAM_SortedByCoordinate": "Aligned.sortedByCoord.out.bam", "BAM_Quant": "Aligned.toTranscriptome.out.bam"}
    if opt.outStd not in std:
        raise ValueError("--outStd: Log, SAM, BAM_Unsorted, BAM_SortedByCoordinate or BAM_Quant")
    if opt.outStd == "BAM_SortedByCoordinate" and opt.outWigType[0] != "None":
        raise ValueError("--outWigType reads Aligned.sortedByCoord.out.bam: not with --outStd BAM_SortedByCoordinate")

    sep = separators(opt.readNameSeparator)

    def dest(name: str) -> str:  # --outStd: that output to the standard output
        return "/dev/stdout" if std[opt.outStd] == name else f"{out_prefix}{name}"

    with ExitStack() as stack:
        fx = None
        if opt.outReadsUnmapped == "Fastx":
            fx = [stack.enter_context(open(f"{out_prefix}Unmapped.out.mate{i}", "wb")) for i in (1, 2)
                  if i == 1 or two]
        chr_tab = rg_table([x.encode() for x in g.chr_names])
        cj = cs = None
        if chim and "Junctions" in opt.chimOutType:
            cj = stack.enter_context(open(f"{out_prefix}Chimeric.out.junction", "wb"))
            if opt.chimMultimapNmax > 0:  # the column names (ParametersChimeric::initialize)
                cj.write(b"chr_donorA\tbrkpt_donorA\tstrand_donorA\tchr_acceptorB\tbrkpt_acceptorB\t"
                         b"strand_acceptorB\tjunction_type\trepeat_left_lenA\trepeat_right_lenB\tread_name\t"
                         b"start_alnA\tcigar_alnA\tstart_alnB\tcigar_alnB\tnum_chim_aln\tmax_poss_aln_score\t"
                         b"non_chim_aln_score\tthis_chim_aln_score\tbestall_chim_aln_score\tPEmerged_bool\t"
                         b"readgrp\n")
        if chim and "SeparateSAMold" in opt.chimOutType:
            cs = stack.enter_context(open(f"{out_prefix}Chimeric.out.sam", "wb"))
            cs.write(sam_header(g, command_line, rg=rgs, opt=opt).encode())
        sw = None
        if sam:
            sw = stack.enter_context(open(dest("Aligned.out.sam"), "wb"))
            sw.write(sam_header(g, command_line, rg=rgs, opt=opt).encode())
        w = None
        if unsorted:
            w = stack.enter_context(BamWriter(Path(dest("Aligned.out.bam")), level=level))
            w.write(bam_header(g, sam_header(g, command_line, rg=rgs, opt=opt)))
        wq = None
        if ts is not None:
            wq = stack.enter_context(BamWriter(Path(dest("Aligned.toTranscriptome.out.bam")), level=level))
            wq.write(ts.header(rgs))
        stage = 1 if by_sj else 0
        it = iter(_limit(groups, opt.readMapNumber, two))
        while True:
            t = time.perf_counter()
            batch = next(it, None)
            tm["wait_reads"] += time.perf_counter() - t
            if batch is None:
                break
            if opt.outSAMreadID == "Number":
                _number_names(batch, two)
            elif sep:
                batch.name_lengths = trim_names(batch.names, batch.name_offsets, batch.name_lengths, sep)
            if opt.outQSconversionAdd:
                _convert_quals(batch, opt.outQSconversionAdd, every=2 if solo is not None else 1)
            run_batch(batch, w, wq)
            del batch
        if by_sj:
            # stage 2: the novel junctions that pass the filters of SJ.out.tab, then the held reads again
            s1 = filter_sj(collapse(np.concatenate(sj1)) if sj1 else np.zeros(0, dtype=_sj_dtype()), opt)
            novel = s1[s1["annot"] == 0] if s1.size else s1
            starts = novel["start"].astype(np.uint64) if novel.size else np.zeros(0, np.uint64)
            ends = starts + novel["gap"].astype(np.uint64) - np.uint64(1) if novel.size else starts
            novel_dev = (cp.asarray(starts if starts.size else np.zeros(1, np.uint64)),
                         cp.asarray(ends if ends.size else np.zeros(1, np.uint64)))
            if not starts.size:
                novel_dev = (novel_dev[0][:0], novel_dev[1][:0])
            prepare(g, opt, stage=2, novel=novel_dev)
            stage = 2
            for batch in _held_batches(held, paired or solo is not None, group_bases):
                run_batch(batch, w, wq)
            held.clear()
        if cj is not None and 1 in opt.chimOutJunctionFormat:  # Stats::writeLines
            cj.write(f"# 2.7.2a   {command_line}\n# Nreads {stats['readN']}\tNreadsUnique {stats['mappedReadsU']}\t"
                     f"NreadsMulti {stats['mappedReadsM']}\n".encode())
    sj = collapse(np.concatenate(sjs)) if sjs else np.zeros(0, dtype=_sj_dtype())
    # in the second stage of BySJout, STAR writes the junctions without the filters on the distance to others
    sj_out = filter_sj(sj, opt, distance=not by_sj)  # also P.sjAll, the junctions of STARsolo's SJ feature
    write_sj(f"{out_prefix}SJ.out.tab", sj_out, gh)
    with open(f"{out_prefix}Log.final.out", "w") as f:
        f.write(stats.report())
    if gc is not None:
        gc.write(f"{out_prefix}ReadsPerGene.out.tab", int(stats.acc[22]))
    g = None  # (the genome off the GPU: room for STARsolo's counts and the sort)
    cp.get_default_memory_pool().free_all_blocks()
    cbub = None
    if solo is not None:  # (before the sorted BAM: its CB / UB tags come from STARsolo's counts)
        t = time.perf_counter()
        solo.write(str(out_prefix), sj_out, gh)
        tm["solo_write"] = time.perf_counter() - t
        if rbc is not None:
            t = time.perf_counter()
            tags = rbc.resolve(solo, opt.outQSconversionAdd)
            solo.ub_table = None
            if snp is not None:
                summary_snp = snp.write(f"{out_prefix}{solo.out[0]}SNP", tags, solo)
                if verbose:
                    print({"soloSNP": summary_snp}, file=sys.stderr)
            if want_tags:
                cbub = (*tags, solo.cbL, solo.umiL)
            del tags
            tm["solo_snp"] = time.perf_counter() - t
    if srt is not None:
        t = time.perf_counter()
        with BamWriter(Path(dest("Aligned.sortedByCoord.out.bam")), level=level) as ws:
            ws.write(bam_header(gh, sam_header(gh, command_line, sorted_coord=True, rg=rgs, opt=opt)))
            srt.write(ws, cbub=cbub)
        tm["sort"] = time.perf_counter() - t
    if opt.outWigType[0] != "None":  # signalFromBAM on the sorted BAM
        from .signal import signal_from_bam

        signal_from_bam(f"{out_prefix}Aligned.sortedByCoord.out.bam", str(out_prefix), opt)
    summary = {"reads": n_reads, "load_s": t_load, "total_s": time.perf_counter() - t0, **tm}
    if solo is not None:
        summary["solo_init"] = t_solo_init
    if spool is not None:
        shutil.rmtree(spool, ignore_errors=True)
    if verbose:  # (STAR's log goes to Log.std.out when an output takes the standard output)
        print(summary, file=sys.stdout if opt.outStd == "Log" else sys.stderr)
    return summary


def _sj_dtype():
    from .junctions import SJ_DTYPE

    return SJ_DTYPE


def _hold(al):
    """BySJout stage 1: mark the mapped reads with an unannotated junction (unmapType -3); their indices."""
    import cupy as cp

    n = len(al.reads)
    flags = cp.zeros(n, dtype=cp.uint32)
    K.kernel("hold_reads")(((n + BLOCK - 1) // BLOCK,), (BLOCK,), (np.int32(n), al.res, al.slots.slotptr, flags))
    return cp.flatnonzero(flags)


def _random_order(al, rng, quant: bool, nmax: int):
    """--outMultimapperOrder Random: rngMultOrder's draws in read order (each read: its shuffle in multMapSelect,
    then, with TranscriptomeSAM, the primary of quantTranscriptome), the multimappers shuffled with them. Returns the
    draws for the transcriptome primaries (or None)."""
    import cupy as cp

    from .align import _scan

    n = len(al.reads)
    r32 = al.res.view(cp.int32).reshape(n, al.res_bytes // 4)
    ut, ntr, nw, nbest = r32[:, 0], r32[:, 1].astype(cp.int64), r32[:, 2], r32[:, -1].astype(cp.int64)
    shuffled = (nw > 0) & (ntr > 1) & (ntr <= nmax)
    d = cp.where(shuffled, cp.maximum(nbest - 1, 0) + cp.maximum(ntr - nbest - 1, 0), 0)
    q = (ut == -1).astype(cp.int64) if quant else cp.zeros(n, dtype=cp.int64)
    off = _scan(d + q)
    total = int(off[-1])
    draws = cp.asarray(uniform(rng, total)) if total else cp.zeros(1, dtype=cp.float64)
    K.kernel("mult_shuffle")(((n + BLOCK - 1) // BLOCK,), (BLOCK,), (np.int32(n), al.res, draws, off))
    if not quant:
        return None
    calls = cp.flatnonzero(ut == -1)
    return draws[(off[:-1].astype(cp.int64) + d)[calls]] if calls.size else cp.zeros(0, dtype=cp.float64)


def _stale_wasp(al, wt, last: list):
    """The vW of WithinBAM's chimeric records: STAR writes them before waspMap, so with the waspType of the last
    read before them that went through waspMap (last[0] carries it from batch to batch)."""
    import cupy as cp

    n = len(al.reads)
    ut = al.res.view(cp.int32).reshape(n, al.res_bytes // 4)[:, 0]
    src = (ut > -9).get()  # the reads that went through waspMap
    w = wt.get()
    idx = np.where(src, np.arange(n), -1)
    lastidx = np.maximum.accumulate(idx)
    prev = np.concatenate([[-1], lastidx[:-1]])
    out = np.where(prev >= 0, w[np.maximum(prev, 0)], last[0]).astype(np.int32)
    if (lastidx >= 0).any():
        last[0] = int(w[lastidx[-1]])
    return cp.asarray(out)


def _convert_quals(batch, add: int, every: int = 1) -> None:
    """--outQSconversionAdd (readLoad): the qualities shifted by add, within 33..126; every: convert one row in
    every (STARsolo: the cDNA reads, not the barcode reads)."""
    import cupy as cp

    rows = cp.arange(0, len(batch.lengths), every)
    ln = batch.lengths[rows].astype(cp.int64)
    off = batch.offsets[rows].astype(cp.int64)
    start = cp.cumsum(ln) - ln
    idx = cp.repeat(off - start, ln) + cp.arange(int(ln.sum()))
    q = batch.quals[idx].astype(cp.int32) + add
    batch.quals[idx] = cp.clip(q, 33, 126).astype(cp.uint8)


def _number_names(batch, paired: bool) -> None:
    """--outSAMreadID Number: the reads are named by their number in the input, from 1 (both mates the same)."""
    import cupy as cp

    k = 2 if paired else 1
    n = len(batch.lengths) // k
    ids = (batch.read_ids.astype(cp.uint64) if batch.read_ids is not None else
           cp.uint64(batch.first_id // k) + cp.arange(n, dtype=cp.uint64)) + cp.uint64(1)
    buf = cp.empty((n, 20), dtype=cp.uint8)
    x = ids.copy()
    for j in range(20):
        buf[:, 19 - j] = (x % 10).astype(cp.uint8) + 48
        x //= 10
    nd = cp.ones(n, dtype=cp.int32)
    for j in range(1, 20):
        nd += (ids >= cp.uint64(10**j)).astype(cp.int32)
    off = cp.arange(n, dtype=cp.int64) * 20 + 20 - nd
    batch.names = buf.reshape(-1)
    batch.name_offsets = cp.repeat(off, k)
    batch.name_lengths = cp.repeat(nd, k)


MIN_PIECE_READS = 1000  # smaller pieces of a group save no GPU memory that matters


class _TooBig(Exception):
    """A group of reads did not fit in GPU memory (before anything was written for it)."""


def _align(g, batch, paired: bool, opt, **kw):
    """align_batch on a batch, the GPU running out of memory raised as _TooBig (nothing done for the batch yet: it
    can be split)."""
    import cupy as cp

    try:
        return align_batch(g, batch.codes, batch.offsets, batch.lengths, paired, opt, seqs=batch.seqs, **kw)
    except (cp.cuda.memory.OutOfMemoryError, StitchTooBig) as e:
        raise _TooBig from e
    except cp.cuda.driver.CUDADriverError as e:  # a kernel launch without room for its local memory
        if "OUT_OF_MEMORY" not in str(e):
            raise
        raise _TooBig from e


def _in_pieces(batch, two: bool, work, max_reads: list) -> None:
    """work(batch), in pieces of at most max_reads[0] reads (pairs together; two: the batch's mates alternate) once
    work raised _TooBig: the output is the same, the groups only smaller. The pieces wait in host memory and go to
    the GPU one at a time."""
    import gc

    import cupy as cp

    k = 2 if two else 1
    todo = [batch]
    del batch
    retried = False
    while todo:
        b = todo.pop()
        if isinstance(b, dict):  # a piece
            (b,) = _held_batches([b], two, 1 << 62)
        n = len(b) // k
        if max_reads[0] and n > max_reads[0]:  # (the pieces queued before the limit came down)
            todo.extend(reversed(_pieces(b, -(-n // max_reads[0]), two)))
            continue
        try:
            work(b)
            retried = False
            continue
        except _TooBig:
            pass
        # out of the handler, the failed attempt's arrays are gone with its traceback: their blocks can go back
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        if not retried:  # once more with the memory pool's free blocks given back
            retried = True
            todo.append(b)
            continue
        retried = False
        if n // 2 < MIN_PIECE_READS:
            raise MemoryError(f"custar: not enough GPU memory, even for {n} reads at a time (the index, "
                              "or the buffers, take it: see the GPU memory section of the docs)")
        if max_reads[0] != n // 2:
            max_reads[0] = n // 2
            print(f"custar: a group of reads did not fit in GPU memory: aligning {max_reads[0]} reads at a "
                  "time from here", file=sys.stderr)
        todo.append(b)


def _pieces(batch, k: int, pairs: bool) -> list:
    """The batch as k pieces of consecutive reads (pairs together), in host memory, with their read indices."""
    import cupy as cp

    n = len(batch) // (2 if pairs else 1)
    edges = [n * i // k for i in range(k + 1)]
    return [_subset(batch, cp.arange(a, b, dtype=cp.int64), pairs)
            for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


def _subset(batch, reads, paired: bool) -> dict:
    """The FASTQ records of some reads of a batch (both mates of pairs), in host memory, with their read index."""
    import cupy as cp

    k = 2 if paired else 1
    rows = (reads[:, None] * k + cp.arange(k)[None, :]).reshape(-1)

    def spans(data, off, ln):
        ln = ln.astype(cp.int64)
        o = cp.cumsum(ln) - ln
        total = int(ln.sum())
        who = cp.repeat(cp.arange(rows.size, dtype=cp.int64), ln)
        idx = off[who] + (cp.arange(total, dtype=cp.int64) - o[who])
        return data[idx].get(), ln.get()

    off = batch.offsets.astype(cp.int64)[rows]
    lens = batch.lengths[rows]
    codes, ln = spans(batch.codes, off, lens)
    seqs, _ = spans(batch.seqs, off, lens)
    quals, _ = spans(batch.quals, off, lens)
    names, nln = spans(batch.names, batch.name_offsets.astype(cp.int64)[rows], batch.name_lengths[rows])
    extra = {}
    for key in ("extra_text", "extra_bam"):  # SAM input's attributes
        x = getattr(batch, key, None)
        if x is not None:
            extra[key], extra[key + "_len"] = spans(x[0], x[1].astype(cp.int64)[rows], x[2][rows])
    ids = batch.read_ids[reads] if batch.read_ids is not None else cp.uint64(batch.first_id // k) + reads
    fi = batch.file_indices[reads] if getattr(batch, "file_indices", None) is not None else \
        cp.full(reads.size, batch.file_index, dtype=cp.uint32)
    return {"codes": codes, "seqs": seqs, "quals": quals, "lens": ln, "names": names, "nlens": nln,
            "filt": batch.filt[rows].get(), "ids": ids.astype(cp.uint64).get(), "files": fi.get(), **extra}


def _held_batches(held: list, paired: bool, group_bases: int):
    """The held reads as ReadBatch groups of about group_bases bases, in input order."""
    import cupy as cp

    if not held:
        return
    k = 2 if paired else 1
    cat = {key: np.concatenate([h[key] for h in held]) for key in held[0]}
    lens, nlens = cat["lens"], cat["nlens"]
    off = np.concatenate([[0], np.cumsum(lens)])
    noff = np.concatenate([[0], np.cumsum(nlens)])
    n_reads = len(cat["ids"])
    per_read = lens.reshape(n_reads, k).sum(axis=1)
    cum = np.cumsum(per_read)
    a = 0
    while a < n_reads:
        z = int(np.searchsorted(cum, (cum[a - 1] if a else 0) + group_bases, side="left")) + 1
        z = min(max(z, a + 1), n_reads)
        r0, r1 = a * k, z * k
        b0, b1 = int(off[r0]), int(off[r1])
        n0, n1 = int(noff[r0]), int(noff[r1])
        ex = {}
        for key in ("extra_text", "extra_bam"):
            if key in cat:
                xl = cat[key + "_len"]
                xo = np.concatenate([[0], np.cumsum(xl)])
                x0, x1 = int(xo[r0]), int(xo[r1])
                ex[key] = (cp.asarray(cat[key][x0:x1] if x1 > x0 else np.zeros(1, np.uint8)),
                           cp.asarray(xo[r0:r1] - x0), cp.asarray(xl[r0:r1].astype(np.int32)))
        yield ReadBatch(
            codes=cp.asarray(cat["codes"][b0:b1]),
            quals=cp.asarray(cat["quals"][b0:b1]),
            offsets=cp.asarray(off[r0:r1] - b0),
            lengths=cp.asarray(lens[r0:r1].astype(np.int32)),
            names=cp.asarray(cat["names"][n0:n1]),
            name_offsets=cp.asarray(noff[r0:r1] - n0),
            name_lengths=cp.asarray(nlens[r0:r1].astype(np.int32)),
            first_id=0,
            seqs=cp.asarray(cat["seqs"][b0:b1]),
            filt=cp.asarray(cat["filt"][r0:r1]),
            read_ids=cp.asarray(cat["ids"][a:z]),
            file_indices=cp.asarray(cat["files"][a:z]),
            **ex,
        )
        a = z


def _insert_annotations(g, opt, out_prefix) -> dict:
    """sjdbInsertJunctions at the 1st pass: the genome's junctions, those of --sjdbFileChrStartEnd and of
    --sjdbGTFfile (whose transcript and gene tables go to <prefix>_STARgenome), inserted into the genome."""
    import cupy as cp

    from .gtf import load_gtf, load_junction_files
    from .insert import insert_junctions, load_junctions

    out = Path(f"{out_prefix}_STARgenome")
    out.mkdir(parents=True, exist_ok=True)
    loci = {"chr": [], "start": [], "end": [], "str": [], "priority": []}
    if g.sjdbN > 0:
        loci = load_junctions(g.dir / "sjdbList.out.tab", 30)
    if opt.sjdbFileChrStartEnd[0] != "-":
        f = load_junction_files(opt.sjdbFileChrStartEnd, 10)
        loci = {k: loci[k] + f[k] for k in loci}
    if opt.sjdbGTFfile != "-":
        f = load_gtf(opt.sjdbGTFfile, g.host_view(), out, opt, 20)
        loci = {k: loci[k] + f[k] for k in loci}
    overhang = g.sjdbOverhang if g.sjdbOverhang > 0 else opt.sjdbOverhang
    prepare(g, opt, stage=0)  # the insertion's kernels read the genome from constant memory
    cp.get_default_memory_pool().free_all_blocks()
    insert_junctions(g, loci, overhang, out, save_all=opt.sjdbInsertSave == "All")
    return loci


def _two_pass_insert(g, r1, r2, opt, group_bases, out_prefix, solo_mode: bool = False, loci=None) -> None:
    """--twopassMode Basic: the 1st pass (junctions and statistics only, in <prefix>_STARpass1), then its junctions
    inserted into the genome with the genome's own (sjdbInsertJunctions, saved in <prefix>_STARgenome)."""
    from .insert import insert_junctions, load_junctions

    prepare(g, opt, stage=0)
    sam_in = _sam_input(opt)
    paired = (r2 is not None or sam_in == "PE") and not solo_mode
    stats = Stats()
    sjs = []
    # --twopass1readsN: the reads of the 1st pass (uint in STAR: -1 for all), at most --readMapNumber
    n1 = [x for x in (opt.twopass1readsN, opt.readMapNumber) if x >= 0]
    two = r2 is not None or sam_in == "PE"  # (counted in pairs for STARsolo too)

    def work(batch):
        if solo_mode:
            batch = _split_mates(batch)[0]
        al = _align(g, batch, paired, opt)
        stats.add(al)
        sjs.append(read_junctions(al))

    max_reads = [0]
    for batch in _limit(_read_files(r1, r2, group_bases, sam_in), min(n1) if n1 else -1, two):
        _in_pieces(batch, two, work, max_reads)
        del batch
    gh = g.host_view()
    d1 = Path(f"{out_prefix}_STARpass1")
    d1.mkdir(parents=True, exist_ok=True)
    sj = collapse(np.concatenate(sjs)) if sjs else np.zeros(0, dtype=_sj_dtype())
    write_sj(d1 / "SJ.out.tab", filter_sj(sj, opt), gh)
    (d1 / "Log.final.out").write_text(stats.report())
    if loci is None:  # (sjdbLoci keeps the junctions inserted at the 1st pass)
        loci = {"chr": [], "start": [], "end": [], "str": [], "priority": []}
        if g.sjdbN > 0:
            loci = load_junctions(g.dir / "sjdbList.out.tab", 30)
    p1 = load_junctions(d1 / "SJ.out.tab", 0)
    loci = {k: loci[k] + p1[k] for k in loci}
    overhang = g.sjdbOverhang if g.sjdbOverhang > 0 else opt.sjdbOverhang
    import cupy as cp

    cp.get_default_memory_pool().free_all_blocks()
    insert_junctions(g, loci, overhang, Path(f"{out_prefix}_STARgenome"), save_all=opt.sjdbInsertSave == "All")


def _split_mates(batch):
    """A batch of pairs (mates alternate) as the batch of the first mates and the batch of the second ones."""
    import cupy as cp

    def half(k):
        return ReadBatch(
            codes=batch.codes, quals=batch.quals, offsets=batch.offsets[k::2], lengths=batch.lengths[k::2],
            names=batch.names, name_offsets=batch.name_offsets[k::2], name_lengths=batch.name_lengths[k::2],
            first_id=batch.first_id // 2, seqs=batch.seqs,
            filt=cp.ascontiguousarray(batch.filt[k::2]) if batch.filt is not None else None,  # (kernels read it flat)
            read_ids=batch.read_ids, file_index=batch.file_index, file_indices=batch.file_indices)
    return half(0), half(1)


def _limit(groups, n: int, pairs: bool):
    """--readMapNumber: the first n reads (pairs) only; -1 for all."""
    if n < 0:
        yield from groups
        return
    k = 2 if pairs else 1
    seen = 0
    for b in groups:
        m = len(b) // k
        if seen + m <= n:
            seen += m
            yield b
            if seen == n:
                return
            continue
        keep = (n - seen) * k
        if keep > 0:
            yield ReadBatch(codes=b.codes, quals=b.quals, offsets=b.offsets[:keep], lengths=b.lengths[:keep],
                            names=b.names, name_offsets=b.name_offsets[:keep], name_lengths=b.name_lengths[:keep],
                            first_id=b.first_id, seqs=b.seqs, filt=b.filt[:keep] if b.filt is not None else None,
                            read_ids=b.read_ids[: keep // k] if b.read_ids is not None else None,
                            file_index=b.file_index,
                            file_indices=b.file_indices[: keep // k] if b.file_indices is not None else None)
        return


def _sam_input(opt) -> str | None:
    """--readFilesType SAM SE|PE: "SE" or "PE"; None for FASTQ/FASTA input."""
    t = list(opt.readFilesType)
    if t == ["Fastx"]:
        return None
    if t[0] == "SAM" and len(t) == 2 and t[1] in ("SE", "PE"):
        return t[1]
    raise ValueError("--readFilesType: Fastx, or SAM SE / SAM PE")


def _rereadable(path: str) -> bool:
    """A regular file (read again from the start for the 2nd pass); not a pipe, standard input or a URL."""
    if path == "-" or path.startswith(("http://", "https://", "ftp://")):
        return False
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except OSError:
        return True  # (the reader reports a missing file)


def _spool_inputs(r1, r2, tmp: Path):
    """--twopassMode Basic reads the input twice: the files that cannot be read again (pipes, standard input,
    http/https/ftp URLs) copied as they are (compressed or not) into tmp; the new r1, r2, and tmp when used."""
    import urllib.request

    used = False

    def one(path: str, k: int) -> str:
        nonlocal used
        if _rereadable(path):
            return path
        used = True
        tmp.mkdir(parents=True, exist_ok=True)
        out = tmp / f"reads{k}"
        if path == "-":
            src = sys.stdin.buffer
        elif path.startswith(("http://", "https://", "ftp://")):
            src = urllib.request.urlopen(path, timeout=300)  # noqa: S310  (the schemes are checked above)
        else:
            src = open(path, "rb")  # noqa: SIM115  (closed below)
        with open(out, "wb") as fo:
            shutil.copyfileobj(src, fo, 1 << 22)
        if src is not sys.stdin.buffer:
            src.close()
        return str(out)

    k = 0
    lists = []
    for r in (r1, r2):
        if r is None:
            lists.append(None)
            continue
        names = []
        for x in str(r).split(","):
            names.append(one(x, k))
            k += 1
        lists.append(",".join(names))
    return lists[0], lists[1], tmp if used else None


def _read_files(r1, r2, group_bases: int, sam_in: str | None = None):
    """The groups of reads of comma-separated files, one file (pair) after the other: the read index goes on from one
    file to the next, and each batch knows its file (for its read group)."""
    if sam_in is not None:
        from .saminput import read_sam_groups

        yield from read_sam_groups(str(r1).split(","), sam_in == "PE", group_bases)
        return
    f1 = str(r1).split(",")
    f2 = str(r2).split(",") if r2 is not None else [None] * len(f1)
    if len(f1) != len(f2):
        raise ValueError(f"--readFilesIn: {len(f1)} files for read 1 and {len(f2)} for read 2")
    k = 1 if r2 is None else 2
    base = 0
    for i, (a, b) in enumerate(zip(f1, f2, strict=True)):
        n = 0
        for batch in read_groups(a, b, chunk_size=group_bases, group_bases=group_bases):
            batch.first_id += base * k
            batch.file_index = i
            n = (batch.first_id // k - base) + len(batch) // k
            yield batch
        base += n
