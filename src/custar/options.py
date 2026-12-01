"""The options of STAR that custar follows, with STAR 2.7.2a's defaults (parametersDefault)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StarOptions:
    # seeds
    seedSearchStartLmax: int = 50
    seedSearchStartLmaxOverLread: float = 1.0
    seedSearchLmax: int = 0
    seedMultimapNmax: int = 10000
    seedPerReadNmax: int = 1000
    seedPerWindowNmax: int = 50
    seedNoneLociPerWindow: int = 10
    seedSplitMin: int = 12
    minLmap: int = 5  # Parameters.cpp, not an option
    maxNsplit: int = 10
    # windows
    winAnchorMultimapNmax: int = 50
    winBinNbits: int = 16
    winAnchorDistNbins: int = 9
    winFlankNbins: int = 4
    # alignment
    alignIntronMin: int = 21
    alignIntronMax: int = 0
    alignMatesGapMax: int = 0
    alignSJoverhangMin: int = 5
    alignSJDBoverhangMin: int = 3
    alignSplicedMateMapLmin: int = 0
    alignSplicedMateMapLminOverLmate: float = 0.66
    alignSJstitchMismatchNmax: tuple = (0, -1, 0, 0)
    alignWindowsPerReadNmax: int = 10000
    alignTranscriptsPerWindowNmax: int = 100
    alignTranscriptsPerReadNmax: int = 10000
    alignEndsProtrude: int = 0
    # filters
    outFilterMultimapScoreRange: int = 1
    outFilterMultimapNmax: int = 10
    outFilterMismatchNmax: int = 10
    outFilterMismatchNoverLmax: float = 0.3
    outFilterMismatchNoverReadLmax: float = 1.0
    outFilterScoreMin: int = 0
    outFilterScoreMinOverLread: float = 0.66
    outFilterMatchNmin: int = 0
    outFilterMatchNminOverLread: float = 0.66
    # scores
    scoreGap: int = 0
    scoreGapNoncan: int = -8
    scoreGapGCAG: int = -4
    scoreGapATAC: int = -8
    scoreGenomicLengthLog2scale: float = -0.25
    scoreDelOpen: int = -2
    scoreDelBase: int = -2
    scoreInsOpen: int = -2
    scoreInsBase: int = -2
    scoreStitchSJshift: int = 1
    sjdbScore: int = 2
    # output
    outSAMmapqUnique: int = 255
    outSAMflagOR: int = 0
    outSAMflagAND: int = 65535
    outSAMtlen: int = 1
    outSAMmode: str = "Full"
    outSAMmultNmax: int = -1
    outSAMprimaryFlag: str = "OneBestScore"
    readMapNumber: int = -1
    outReadsUnmapped: str = "None"
    outSAMreadID: str = "Standard"
    outQSconversionAdd: int = 0
    readFilesType: tuple = ("Fastx",)
    readNameSeparator: tuple = ("/",)
    twopass1readsN: int = -1
    outSAMheaderHD: tuple = ("-",)
    outSAMheaderPG: tuple = ("-",)
    outSAMheaderCommentFile: str = "-"
    outStd: str = "Log"
    outSAMfilter: tuple = ("None",)
    # signal output
    outWigType: tuple = ("None",)
    outWigStrand: str = "Stranded"
    outWigReferencesPrefix: str = "-"
    outWigNorm: str = "RPM"
    # duplicates (--runMode inputAlignmentsFromBAM)
    bamRemoveDuplicatesType: str = "-"
    bamRemoveDuplicatesMate2basesN: int = 0
    # variants
    varVCFfile: str = "-"
    waspOutputMode: str = "None"
    # annotations inserted at the mapping step
    sjdbGTFfile: str = "-"
    sjdbFileChrStartEnd: tuple = ("-",)
    sjdbGTFchrPrefix: str = "-"
    sjdbGTFfeatureExon: str = "exon"
    sjdbGTFtagExonParentTranscript: str = "transcript_id"
    sjdbGTFtagExonParentGene: str = "gene_id"
    sjdbGTFtagExonParentGeneName: tuple = ("gene_name",)
    sjdbGTFtagExonParentGeneType: tuple = ("gene_type", "gene_biotype")
    outMultimapperOrder: str = "Old_2.4"
    # merging of overlapping mates
    peOverlapNbasesMin: int = 0
    peOverlapMMp: float = 0.01
    # chimeric alignments
    chimSegmentMin: int = 0
    chimScoreMin: int = 0
    chimScoreDropMax: int = 20
    chimScoreSeparation: int = 10
    chimScoreJunctionNonGTAG: int = -1
    chimJunctionOverhangMin: int = 20
    chimSegmentReadGapMax: int = 0
    chimFilter: tuple = ("banGenomicN",)
    chimMainSegmentMultNmax: int = 10
    chimMultimapNmax: int = 0
    chimMultimapScoreRange: int = 1
    chimNonchimScoreDropMin: int = 20
    chimOutType: tuple = ("Junctions",)
    chimOutJunctionFormat: tuple = (0,)
    clip5pNbases: tuple = (0,)
    clip3pNbases: tuple = (0,)
    clip3pAfterAdapterNbases: tuple = (0,)
    clip3pAdapterSeq: tuple = ("-",)
    clip3pAdapterMMp: tuple = (0.1,)
    # STAR >= 2.7.9a: Hamming (2.7.2a's clipping), or CellRanger4 (5' TSO by opal, 3' polyA), with clip5pAdapterSeq
    clipAdapterType: str = "Hamming"
    clip5pAdapterSeq: tuple = ("-",)
    outSAMattrIHstart: int = 1
    outSAMstrandField: str = "None"
    outSJfilterReads: str = "All"
    outSAMattributes: tuple = ("Standard",)
    outSAMunmapped: tuple = ("None",)
    quantMode: tuple = ("-",)
    outFilterType: str = "Normal"
    twopassMode: str = "None"
    sjdbOverhang: int = 100
    sjdbInsertSave: str = "Basic"
    quantTranscriptomeBan: str = "IndelSoftclipSingleend"
    runRNGseed: int = 777
    soloType: str = "None"
    soloCBwhitelist: str = "-"
    soloCBstart: int = 1
    soloCBlen: int = 16
    soloUMIstart: int = 17
    soloUMIlen: int = 10
    soloBarcodeReadLength: int = 1
    soloStrand: str = "Forward"
    soloFeatures: tuple = ("Gene",)
    soloUMIdedup: tuple = ("1MM_All",)
    soloOutFileNames: tuple = ("Solo.out/", "genes.tsv", "barcodes.tsv", "matrix.mtx", "matrixSJ.mtx",
                               "matrixGeneFull.mtx")
    soloOutFormat: tuple = ("MTX",)  # custar: MTX (STAR's files), h5ad (Solo.out/<feature>.h5ad), or both
    # custar: per-cell allele counts at known sites, as cellsnp-lite on the sorted BAM (alleles.py)
    soloSNPsites: str = "-"
    soloSNPbarcodes: str = "-"
    soloSNPminCOUNT: int = 20
    soloSNPminMAF: float = 0.0
    soloSNPminMAPQ: int = 20
    soloSNPminLEN: int = 30
    outSAMattrRGline: tuple = ("-",)
    alignEndsType: str = "Local"
    outFilterIntronMotifs: str = "None"
    outFilterIntronStrands: str = "RemoveInconsistentStrands"
    alignInsertionFlush: str = "None"
    alignSoftClipAtReferenceEnds: str = "Yes"
    outSJfilterOverhangMin: tuple = (30, 12, 12, 12)
    outSJfilterCountUniqueMin: tuple = (3, 1, 1, 1)
    outSJfilterCountTotalMin: tuple = (3, 1, 1, 1)
    outSJfilterDistToOtherSJmin: tuple = (10, 0, 5, 10)
    outSJfilterIntronMaxVsReadN: tuple = (50000, 100000, 200000)


ATTR_CODES = {"NH": 1, "HI": 2, "AS": 3, "nM": 4, "NM": 5, "MD": 6, "jM": 7, "jI": 8, "XS": 9, "MC": 10, "ch": 11,
              "RG": 12, "vA": 13, "vG": 14, "vW": 15}
CR4_TSO = "AAGCAGTGGTATCAACGCAGAGTACATGGG"  # ParametersClip::initialize: the 10x TSO of --clipAdapterType CellRanger4


def cr4_adapter(opt: StarOptions):
    """The codes of the 5' adapter of --clipAdapterType CellRanger4 (None for Hamming), as ParametersClip checks it."""
    if opt.clipAdapterType == "Hamming":
        if any(x != "-" for x in opt.clip5pAdapterSeq):
            raise ValueError("--clip5pAdapterSeq is only supported with --clipAdapterType CellRanger4")
        return None
    if opt.clipAdapterType != "CellRanger4":
        raise ValueError(f"--clipAdapterType {opt.clipAdapterType}: Hamming or CellRanger4")
    if len(opt.clip3pAdapterSeq) > 1 or opt.clip3pAdapterSeq[0] != "-":
        raise ValueError("--clipAdapterType CellRanger4 uses fixed sequences for 3' polyA adapters: no "
                         "--clip3pAdapterSeq")
    if len(opt.clip5pAdapterSeq) > 1 and opt.clip5pAdapterSeq[1] != "-":
        raise ValueError("--clipAdapterType CellRanger4: only a 5' adapter for the 1st mate")
    seq = CR4_TSO if opt.clip5pAdapterSeq[0] == "-" else opt.clip5pAdapterSeq[0]
    if len(seq) > 64:
        raise ValueError("--clip5pAdapterSeq: at most 64 bases")
    if any(int(x) > 0 for x in opt.clip5pNbases):
        # (STAR 2.7.11b then drops the bases from the 3' end while it reports them clipped at the 5' end)
        raise ValueError("--clipAdapterType CellRanger4: no --clip5pNbases")
    return [{"A": 0, "C": 1, "G": 2, "T": 3}.get(c, 4) for c in seq.upper()]


SOLO_TAGS = ("CB", "UB")  # STAR >= 2.7.3a: STARsolo's barcode and corrected UMI, in the sorted BAM


def solo_tags(opt: StarOptions) -> bool:
    """--outSAMattributes asks for CB / UB (both are written, as STAR does). After None, Standard or All, STAR
    reads no other attribute."""
    a = list(opt.outSAMattributes)
    return bool(a) and a[0] not in ("None", "Standard", "All") and bool(set(a) & set(SOLO_TAGS))


END_TYPES = {  # alignEndsType.ext[imate][end], as bits imate*2+end
    "Local": 0, "EndToEnd": 0b1111, "Extend5pOfRead1": 0b0001, "Extend5pOfReads12": 0b0101, "Extend3pOfRead1": 0b0010,
}


def rg_lines(opt: StarOptions) -> list[str]:
    """The @RG header lines of --outSAMattrRGline (entries separated by a lone ',')."""
    words = list(opt.outSAMattrRGline)
    if not words or words[0] == "-":
        return []
    lines, cur = [], []
    for w in words:
        if w == ",":
            lines.append(cur)
            cur = []
        else:
            cur.append(w)
    lines.append(cur)
    for ln in lines:
        if not ln or not ln[0].startswith("ID:"):
            raise ValueError("--outSAMattrRGline: each read group starts with ID:xxx")
    return ["@RG\t" + "\t".join(ln) for ln in lines]


def quant_modes(opt: StarOptions) -> set:
    """--quantMode: the set of GeneCounts / TranscriptomeSAM asked for."""
    q = [x for x in opt.quantMode if x != "-"]
    for x in q:
        if x not in ("GeneCounts", "TranscriptomeSAM"):
            raise ValueError(f"--quantMode {x}: GeneCounts or TranscriptomeSAM")
    return set(q)


def unmapped_mode(opt: StarOptions) -> int:
    """--outSAMunmapped: 0 None, 1 Within, 2 Within KeepPairs."""
    u = tuple(opt.outSAMunmapped)
    modes = {("None",): 0, ("Within",): 1, ("Within", "KeepPairs"): 2}
    if u not in modes:
        raise ValueError("--outSAMunmapped: None, Within, or Within KeepPairs")
    return modes[u]


def _per_mate(v: tuple, name: str) -> list:
    """A per-mate option: one value for both mates, or one each (Parameters.cpp)."""
    if len(v) not in (1, 2):
        raise ValueError(f"--{name}: one value, or one per mate")
    return [v[0], v[0]] if len(v) == 1 else list(v)


def clip_params(opt: StarOptions) -> dict:
    """The clipping options per mate, for ParamsDev: clip5p/3p/3pAfterAdapter bases, the adapters (bytes of
    nucleotide codes, mate m at m * 256), their lengths and mismatch fractions."""
    ad = _per_mate(opt.clip3pAdapterSeq, "clip3pAdapterSeq")
    code = {"A": 0, "C": 1, "G": 2, "T": 3}
    buf = bytearray(512)
    lens = []
    for m, a in enumerate(ad):
        a = "" if a.startswith("-") else a
        if len(a) > 256:
            raise ValueError("--clip3pAdapterSeq: at most 256 bases")
        buf[m * 256 : m * 256 + len(a)] = bytes(code.get(c, 4) for c in a.upper())
        lens.append(len(a))
    mmp = _per_mate(opt.clip3pAdapterMMp, "clip3pAdapterMMp")
    return dict(clip5pNbases=_per_mate(opt.clip5pNbases, "clip5pNbases"),
                clip3pNbases=_per_mate(opt.clip3pNbases, "clip3pNbases"),
                clip3pAfterAdapterNbases=_per_mate(opt.clip3pAfterAdapterNbases, "clip3pAfterAdapterNbases"),
                clip3pAdapterLen=lens, clip3pAdapter=list(np.frombuffer(bytes(buf), dtype=np.uint64)),
                clip3pAdapterMMp0=float(mmp[0]), clip3pAdapterMMp1=float(mmp[1]))


def derived(opt: StarOptions) -> dict:
    """The values Parameters.cpp derives from the string options, for the kernels."""
    if opt.alignEndsType not in END_TYPES:
        raise ValueError(f"--alignEndsType {opt.alignEndsType}: Local, EndToEnd, Extend5pOfRead1, "
                         "Extend5pOfReads12 or Extend3pOfRead1")
    a = list(opt.outSAMattributes)
    names = {"None": [], "All": ["NH", "HI", "AS", "nM", "NM", "MD", "jM", "jI", "MC", "ch"],
             "Standard": ["NH", "HI", "AS", "nM"]}.get(a[0], a)
    strand_type = {"None": 0, "intronMotif": 1}.get(opt.outSAMstrandField)
    if strand_type is None:
        raise ValueError("--outSAMstrandField: None or intronMotif")
    codes = []
    for x in names:
        if x in SOLO_TAGS:  # appended to the sorted BAM's records at the end (alleles.py)
            continue
        if x not in ATTR_CODES:
            raise ValueError(f"--outSAMattributes: {x} is not supported")
        codes.append(ATTR_CODES[x])
        if x == "XS":
            strand_type = 1
    if rg_lines(opt) and ATTR_CODES["RG"] not in codes:
        codes.append(ATTR_CODES["RG"])
    if ATTR_CODES["RG"] in codes and not rg_lines(opt):
        raise ValueError("--outSAMattributes contains RG, but --outSAMattrRGline is not set")
    if strand_type == 1 and ATTR_CODES["XS"] not in codes:
        codes.append(ATTR_CODES["XS"])
    if opt.waspOutputMode not in ("None", "SAMtag"):
        raise ValueError("--waspOutputMode: None or SAMtag")
    wasp = opt.waspOutputMode == "SAMtag"
    if wasp and opt.varVCFfile == "-":
        raise ValueError("--waspOutputMode requires --varVCFfile")
    if opt.varVCFfile == "-" and (ATTR_CODES["vA"] in codes or ATTR_CODES["vG"] in codes):
        raise ValueError("--outSAMattributes contains vA/vG, but --varVCFfile is not set")
    if not wasp and ATTR_CODES["vW"] in codes:
        raise ValueError("--outSAMattributes contains vW, but --waspOutputMode is not set")
    if wasp and ATTR_CODES["vW"] not in codes:
        codes.append(ATTR_CODES["vW"])
    if opt.chimSegmentMin > 0 and "WithinBAM" in opt.chimOutType and ATTR_CODES["NM"] not in codes:
        codes.append(ATTR_CODES["NM"])  # ParametersChimeric::initialize: WithinBAM needs NM (the SA tags)
    if len(codes) > 16:
        raise ValueError("--outSAMattributes: at most 16 attributes")
    motifs = {"None": 0, "RemoveNoncanonical": 1, "RemoveNoncanonicalUnannotated": 2}.get(opt.outFilterIntronMotifs)
    if motifs is None:
        raise ValueError("--outFilterIntronMotifs: None, RemoveNoncanonical or RemoveNoncanonicalUnannotated")
    strands = {"None": 0, "RemoveInconsistentStrands": 1}.get(opt.outFilterIntronStrands)
    if strands is None:
        raise ValueError("--outFilterIntronStrands: None or RemoveInconsistentStrands")
    if opt.alignInsertionFlush not in ("None", "Right"):
        raise ValueError("--alignInsertionFlush: None or Right")
    if opt.alignSoftClipAtReferenceEnds not in ("Yes", "No"):
        raise ValueError("--alignSoftClipAtReferenceEnds: Yes or No")
    if opt.outSAMtlen not in (1, 2):
        raise ValueError("--outSAMtlen: 1 or 2")
    if opt.outSAMmode not in ("Full", "NoQS"):
        raise ValueError("--outSAMmode: Full or NoQS (None: use --outSAMtype None)")
    if opt.outSAMprimaryFlag not in ("OneBestScore", "AllBestScore"):
        raise ValueError("--outSAMprimaryFlag: OneBestScore or AllBestScore")
    sam_filter = {"None": 0, "KeepOnlyAddedReferences": 1, "KeepAllAddedReferences": 2}.get(opt.outSAMfilter[0])
    if sam_filter is None:
        raise ValueError("--outSAMfilter: None, KeepOnlyAddedReferences or KeepAllAddedReferences")
    return dict(
        outSAMfilter=sam_filter,
        outSAMflagOR=opt.outSAMflagOR, outSAMflagAND=opt.outSAMflagAND, outSAMtlen=opt.outSAMtlen,
        outSAMnoQS=int(opt.outSAMmode == "NoQS"), outSAMmultNmax=opt.outSAMmultNmax & 0xFFFFFFFFFFFFFFFF,
        primaryAllBest=int(opt.outSAMprimaryFlag == "AllBestScore"),
        outMultimapperRandom=int(opt.outMultimapperOrder == "Random"),
        chimFilterGenomicN=int("banGenomicN" in opt.chimFilter),
        chimOutBamHardClip=int("SoftClip" not in opt.chimOutType),
        alignEndsExt=END_TYPES[opt.alignEndsType],
        outSAMstrandFieldType=strand_type,
        outFilterIntronMotifsType=motifs,
        outFilterIntronStrandsType=strands,
        alignInsertionFlushRight=int(opt.alignInsertionFlush == "Right"),
        alignSoftClipAtReferenceEnds=int(opt.alignSoftClipAtReferenceEnds == "Yes"),
        nAttr=len(codes),
        attr=codes,
    )


def quant_attrs(opt: StarOptions) -> list[int]:
    """outSAMattrOrderQuant: NH HI, then RG, ch and MC as they come in --outSAMattributes, then RG for a read group."""
    a = list(opt.outSAMattributes)
    names = {"None": [], "All": ["NH", "HI", "AS", "nM", "NM", "MD", "jM", "jI", "MC", "ch"],
             "Standard": ["NH", "HI", "AS", "nM"]}.get(a[0], a)
    codes = [ATTR_CODES["NH"], ATTR_CODES["HI"]]
    for x in names:
        if x in ("RG", "ch", "MC"):
            codes.append(ATTR_CODES[x])
    if rg_lines(opt) and ATTR_CODES["RG"] not in codes:
        codes.append(ATTR_CODES["RG"])
    if opt.waspOutputMode == "SAMtag" and "vW" not in names:  # (only when Parameters adds vW itself)
        codes.append(ATTR_CODES["vW"])
    return codes
