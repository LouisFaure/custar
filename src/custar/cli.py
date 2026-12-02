"""custar: STAR's command line (--runMode alignReads), for the options custar follows."""

from __future__ import annotations

import dataclasses
import sys

from .options import StarOptions

USAGE = """custar --genomeDir DIR --readFilesIn R1.fq[.gz] [R2.fq[.gz]] [--outFileNamePrefix PREFIX] [STAR options]
custar --runMode genomeGenerate --genomeDir DIR --genomeFastaFiles genome.fa [--sjdbGTFfile genes.gtf] [...]
custar --runMode inputAlignmentsFromBAM --inputBAMfile sorted.bam --outWigType ... | --bamRemoveDuplicatesType ...
custar --runMode liftOver --genomeChainFiles file.chain --sjdbGTFfile genes.gtf

STAR 2.7.2a on the GPU, with the same output: the alignments (BAM or SAM), SJ.out.tab, Log.final.out, and the
other outputs of STAR's options (quantification, STARsolo, chimeric alignments, signal, ...); the genome index
(Genome, SA, SAindex) as STAR builds it.

custar options:
  --groupBases N        bases aligned at once on the GPU (default 50000000): smaller takes less GPU memory
  --genomePacked        keep the genome as 2 bits per base on the GPU (4x less memory for it; the same results)
  --verbose             print the time of each step

Options of later STAR versions (the output of STAR 2.7.11b):
  --clipAdapterType CellRanger4 [--clip5pAdapterSeq SEQ]
                        clip the 5' TSO (10x by default) and the 3' polyA tail of single reads, as Cell Ranger 4+

custar extensions of STARsolo (--soloType Droplet or CB_UMI_Simple):
  --soloOutFormat MTX|h5ad ...
                        MTX: STAR's matrix files (default); h5ad: Solo.out/<feature>.h5ad (cells x features,
                        compressed on the GPU; needs custar[h5ad]); both together write both
  --outSAMattributes ... CB UB
                        the cell barcode and corrected UMI in the sorted BAM, as STAR >= 2.7.3a
  --soloSNPsites VCF    per-cell allele counts at these sites, as cellsnp-lite (mode 1a, --UMItag UB) on the
                        sorted BAM, without the BAM: Solo.out/SNP/ (cellSNP.base.vcf, samples, AD/DP/OTH)
  --soloSNPbarcodes F   the cells, one barcode per line (default: every barcode with a read at a site)
  --soloSNPminCOUNT N   --soloSNPminMAF F  --soloSNPminMAPQ N  --soloSNPminLEN N
                        cellsnp-lite's --minCOUNT (20), --minMAF (0), --minMAPQ (20), --minLEN (30);
                        a --soloSNPminMAPQ of 3 or less counts multimappers (their primary records)

STAR's options, by the sections of STAR's parametersDefault
({ignored_note}):

{star}
"""

# options of STAR that only tune the CPU run
IGNORED = {"runThreadN": "*", "readFilesCommand": "*", "genomeLoad": "*", "outTmpDir": "*", "limitBAMsortRAM": "*",
           "outBAMsortingThreadN": "*", "outBAMsortingBinsN": "*",
           "outSAMorder": "*",
           # buffers, limits and run settings with no effect on the output
           "limitGenomeGenerateRAM": "*", "genomeFileSizes": "*", "limitIObufferSize": "*",
           "limitOutSAMoneReadBytes": "*",
           "quantTranscriptomeBAMcompression": "*", "outTmpKeep": "*", "runDirPerm": "*", "sysShell": "*",
           "readMatesLengthsIn": "*", "limitNreadsSoft": "*",
           # used only by STAR's long-read build
           "winReadCoverageRelativeMin": "*", "winReadCoverageBasesMin": "*",
           # supported at STAR's defaults only
           "limitOutSJcollapsed": "*", "limitOutSJoneRead": "*",
           "outSJtype": ["Standard"], "parametersFiles": ["-"]}


def _fields() -> dict:
    return {f.name: f for f in dataclasses.fields(StarOptions)}


def _convert(name: str, values: list[str], default):
    if isinstance(default, tuple):
        if default and isinstance(default[0], int):
            return tuple(int(v) for v in values)
        if default and isinstance(default[0], float):
            return tuple(float(v) for v in values)
        return tuple(values)
    if len(values) != 1:
        raise ValueError(f"--{name} takes one value")
    if isinstance(default, bool):
        return values[0].lower() in ("1", "true", "yes")
    if isinstance(default, int):
        return int(values[0])
    if isinstance(default, float):
        return float(values[0])
    return values[0]


def parse(argv: list[str]) -> tuple[dict, StarOptions]:
    """The run arguments (genomeDir, readFilesIn, ...) and the StarOptions of a STAR-like command line."""
    groups: list[tuple[str, list[str]]] = []
    for a in argv:
        if a.startswith("--") and len(a) > 2 and not a[2].isdigit():
            groups.append((a[2:], []))
        elif groups:
            groups[-1][1].append(a)
        else:
            raise ValueError(f"unexpected argument {a!r}")
    run = {"genomeDir": None, "readFilesIn": None, "readFilesPrefix": "-", "runMode": "alignReads", "inputBAMfile": "-",
           "outFileNamePrefix": "./", "outSAMtype": ["BAM", "Unsorted"], "genomeFastaFiles": [],
           "genomeSAindexNbases": 14, "genomeChrBinNbits": 18, "genomeSAsparseD": 1, "genomeSuffixLengthMax": -1,
           "limitSjdbInsertNsj": 1000000, "genomeConsensusFile": "-", "genomeChainFiles": [],
           "groupBases": 50_000_000, "verbose": False, "outBAMcompression": 1,
           "genomePacked": False}
    fields = _fields()
    kw = {}
    for name, vals in groups:
        if name in ("genomeDir", "outFileNamePrefix", "readFilesPrefix", "runMode", "inputBAMfile",
                    "genomeConsensusFile"):
            run[name] = vals[0]
        elif name in ("readFilesIn", "outSAMtype", "genomeFastaFiles", "genomeChainFiles"):
            run[name] = vals
        elif name in ("genomeSAindexNbases", "genomeChrBinNbits", "genomeSAsparseD", "genomeSuffixLengthMax",
                      "limitSjdbInsertNsj", "groupBases"):
            run[name] = int(vals[0])
        elif name in ("verbose", "genomePacked"):
            run[name] = True
        elif name == "outBAMcompression":
            run[name] = max(1, min(9, int(vals[0]))) if vals and int(vals[0]) > 0 else 1
        elif name in fields:
            kw[name] = _convert(name, vals, fields[name].default)
        elif name in IGNORED:
            allowed = IGNORED[name]
            if allowed != "*" and vals != allowed:
                raise ValueError(f"--{name} {' '.join(vals)}: not supported yet (only {' '.join(allowed)})")
        else:
            raise ValueError(f"--{name}: not supported yet")
    if run["runMode"] not in ("alignReads", "inputAlignmentsFromBAM", "genomeGenerate", "liftOver"):
        raise ValueError("--runMode: alignReads, genomeGenerate, inputAlignmentsFromBAM or liftOver")
    if run["runMode"] in ("inputAlignmentsFromBAM", "liftOver"):
        return run, StarOptions(**kw)
    if run["runMode"] == "genomeGenerate":
        if not run["genomeDir"] or not run["genomeFastaFiles"]:
            raise ValueError("--runMode genomeGenerate needs --genomeDir and --genomeFastaFiles")
        run["sjdbOverhangSet"] = "sjdbOverhang" in kw
        return run, StarOptions(**kw)
    if not run["genomeDir"] or not run["readFilesIn"]:
        raise ValueError("--genomeDir and --readFilesIn are required")
    if kw.get("readFilesType", ("Fastx",))[0] == "SAM" and len(run["readFilesIn"]) != 1:
        raise ValueError("--readFilesType SAM: one --readFilesIn (comma-separated SAM files)")
    if len(run["readFilesIn"]) > 2:
        raise ValueError("--readFilesIn: read 1 [read 2], each a file or comma-separated files")
    return run, StarOptions(**kw)


# the options of a run (custar.cli.parse), besides the StarOptions fields
RUN_OPTIONS = {"genomeDir", "readFilesIn", "readFilesPrefix", "runMode", "inputBAMfile", "outFileNamePrefix",
               "outSAMtype", "outBAMcompression", "genomeFastaFiles", "genomeSAindexNbases", "genomeChrBinNbits",
               "genomeSAsparseD", "genomeSuffixLengthMax", "limitSjdbInsertNsj", "genomeConsensusFile",
               "genomeChainFiles"}


def option_sections() -> list[tuple[str, list[tuple[str, str]]]]:
    """STAR's options by section: (name, "" when custar follows it, "*" when it has no effect, "default" when only
    STAR's default value is supported)."""
    from .star_options import SECTIONS

    out = []
    for title, names in SECTIONS:
        rows = []
        for n in names:
            ig = IGNORED.get(n)
            rows.append((n, "" if ig is None else ("*" if ig == "*" else "default")))
        out.append((title, rows))
    return out


def help_text(width: int | None = None) -> str:
    """What custar --help prints: STAR's options by section, wrapped to the terminal (at most 100 columns)."""
    import shutil
    import textwrap

    width = width or min(100, shutil.get_terminal_size((100, 24)).columns)
    blocks = []
    for title, rows in option_sections():
        words = [f"--{n}" + ("*" if m == "*" else "+" if m == "default" else "") for n, m in rows]
        blocks.append(textwrap.fill(" ".join(words), width=width, initial_indent="    ", subsequent_indent="    ",
                                    break_on_hyphens=False))
        blocks[-1] = f"  {title}:\n" + blocks[-1]
    note = "*: accepted, no effect on the output; +: STAR's default value only"
    return USAGE.format(star="\n".join(blocks), ignored_note=note)


def main(argv: list[str] | None = None) -> None:
    """Run custar with a STAR command line (``argv``, the arguments after the program name; ``sys.argv`` when
    None), as the ``custar`` command does."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(help_text(), end="")
        return
    try:
        run, opt = parse(argv)
    except ValueError as e:
        sys.exit(f"custar: {e}")
    if run["runMode"] == "liftOver":
        from pathlib import Path

        from .liftover import lift_gtf

        if not run["genomeChainFiles"] or opt.sjdbGTFfile == "-":
            sys.exit("custar: --runMode liftOver needs --genomeChainFiles and --sjdbGTFfile")
        Path(f"{run['outFileNamePrefix']}x").parent.mkdir(parents=True, exist_ok=True)
        lift_gtf(opt.sjdbGTFfile, run["genomeChainFiles"][0], run["outFileNamePrefix"])  # (STAR: the first file)
        return
    if run["runMode"] == "genomeGenerate":
        from .genomegen import genome_generate

        annot = opt.sjdbGTFfile != "-" or opt.sjdbFileChrStartEnd[0] != "-"
        if not annot and run["sjdbOverhangSet"] and opt.sjdbOverhang > 0:
            sys.exit("custar: do not give --sjdbOverhang > 0 for a genome without annotations")
        genome_generate(run["genomeDir"], run["genomeFastaFiles"], opt, command_line="custar " + " ".join(argv),
                        sa_index_nbases=run["genomeSAindexNbases"], chr_bin_bits=run["genomeChrBinNbits"],
                        sparse_d=run["genomeSAsparseD"], suffix_max=run["genomeSuffixLengthMax"],
                        sjdb_overhang=opt.sjdbOverhang, limit_sjdb_insert=run["limitSjdbInsertNsj"],
                        consensus=run["genomeConsensusFile"])
        return
    if run["runMode"] == "inputAlignmentsFromBAM":  # the signal of a sorted BAM file
        from pathlib import Path

        from .signal import signal_from_bam

        if run["inputBAMfile"] == "-":
            sys.exit("custar: --runMode inputAlignmentsFromBAM needs --inputBAMfile")
        Path(f"{run['outFileNamePrefix']}x").parent.mkdir(parents=True, exist_ok=True)
        if opt.outWigType[0] != "None":  # (Parameters: the signal, else the duplicates)
            signal_from_bam(run["inputBAMfile"], run["outFileNamePrefix"], opt)
        elif opt.bamRemoveDuplicatesType != "-":
            from .dedup import remove_duplicates

            remove_duplicates(run["inputBAMfile"], f"{run['outFileNamePrefix']}Processed.out.bam", opt,
                              level=run["outBAMcompression"])
        else:
            sys.exit("custar: --runMode inputAlignmentsFromBAM needs --outWigType or --bamRemoveDuplicatesType")
        return
    kinds = [x.lower() for x in run["outSAMtype"]]
    if kinds == ["none"]:
        kinds = ["bam"]
    elif kinds == ["sam"]:
        pass
    elif len(kinds) < 2 or kinds[0] != "bam" or not set(kinds[1:]) <= {"unsorted", "sortedbycoordinate"}:
        sys.exit("custar: --outSAMtype BAM Unsorted, BAM SortedByCoordinate, BAM Unsorted SortedByCoordinate, SAM or "
                 "None")
    from .run import align_reads

    r = run["readFilesIn"]
    if run["readFilesPrefix"] != "-":  # prepended to each read file
        r = [",".join(run["readFilesPrefix"] + x for x in f.split(",")) for f in r]
    align_reads(run["genomeDir"], r[0], run["outFileNamePrefix"], r2=r[1] if len(r) > 1 else None, opt=opt,
                group_bases=run["groupBases"], level=run["outBAMcompression"],
                command_line="custar " + " ".join(argv), verbose=run["verbose"],
                unsorted="unsorted" in kinds, sorted_coord="sortedbycoordinate" in kinds, sam=kinds == ["sam"],
                genome_fasta=[x for x in run["genomeFastaFiles"] if x != "-"], suffix_max=run["genomeSuffixLengthMax"],
                genome_packed=run["genomePacked"])


if __name__ == "__main__":
    main()
