"""STAR 2.7.2a's options by the sections of its parametersDefault file, for `custar --help` and the docs."""

SECTIONS = [
    ("Parameter Files", [
        "parametersFiles",
    ]),
    ("System", [
        "sysShell",
    ]),
    ("Run Parameters", [
        "runMode", "runThreadN", "runDirPerm", "runRNGseed",
    ]),
    ("Genome Parameters", [
        "genomeDir", "genomeLoad", "genomeFastaFiles", "genomeChainFiles", "genomeFileSizes", "genomeConsensusFile",
    ]),
    ("Genome Indexing Parameters", [
        "genomeChrBinNbits", "genomeSAindexNbases", "genomeSAsparseD", "genomeSuffixLengthMax",
    ]),
    ("Splice Junctions Database", [
        "sjdbFileChrStartEnd", "sjdbGTFfile", "sjdbGTFchrPrefix", "sjdbGTFfeatureExon",
        "sjdbGTFtagExonParentTranscript", "sjdbGTFtagExonParentGene", "sjdbGTFtagExonParentGeneName",
        "sjdbGTFtagExonParentGeneType", "sjdbOverhang", "sjdbScore", "sjdbInsertSave",
    ]),
    ("Variation parameters", [
        "varVCFfile",
    ]),
    ("Input Files", [
        "inputBAMfile",
    ]),
    ("Read Parameters", [
        "readFilesType", "readFilesIn", "readFilesPrefix", "readFilesCommand", "readMapNumber", "readMatesLengthsIn",
        "readNameSeparator", "clip3pNbases", "clip5pNbases", "clip3pAdapterSeq", "clip3pAdapterMMp",
        "clip3pAfterAdapterNbases",
    ]),
    ("Limits", [
        "limitGenomeGenerateRAM", "limitIObufferSize", "limitOutSAMoneReadBytes", "limitOutSJoneRead",
        "limitOutSJcollapsed", "limitBAMsortRAM", "limitSjdbInsertNsj", "limitNreadsSoft",
    ]),
    ("Output: general", [
        "outFileNamePrefix", "outTmpDir", "outTmpKeep", "outStd", "outReadsUnmapped", "outQSconversionAdd",
        "outMultimapperOrder",
    ]),
    ("Output: SAM and BAM", [
        "outSAMtype", "outSAMmode", "outSAMstrandField", "outSAMattributes", "outSAMattrIHstart", "outSAMunmapped",
        "outSAMorder", "outSAMprimaryFlag", "outSAMreadID", "outSAMmapqUnique", "outSAMflagOR", "outSAMflagAND",
        "outSAMattrRGline", "outSAMheaderHD", "outSAMheaderPG", "outSAMheaderCommentFile", "outSAMfilter",
        "outSAMmultNmax", "outSAMtlen", "outBAMcompression", "outBAMsortingThreadN", "outBAMsortingBinsN",
    ]),
    ("BAM processing", [
        "bamRemoveDuplicatesType", "bamRemoveDuplicatesMate2basesN",
    ]),
    ("Output Wiggle", [
        "outWigType", "outWigStrand", "outWigReferencesPrefix", "outWigNorm",
    ]),
    ("Output Filtering", [
        "outFilterType", "outFilterMultimapScoreRange", "outFilterMultimapNmax", "outFilterMismatchNmax",
        "outFilterMismatchNoverLmax", "outFilterMismatchNoverReadLmax", "outFilterScoreMin",
        "outFilterScoreMinOverLread", "outFilterMatchNmin", "outFilterMatchNminOverLread", "outFilterIntronMotifs",
        "outFilterIntronStrands",
    ]),
    ("Output Filtering: Splice Junctions", [
        "outSJfilterReads", "outSJfilterOverhangMin", "outSJfilterCountUniqueMin", "outSJfilterCountTotalMin",
        "outSJfilterDistToOtherSJmin", "outSJfilterIntronMaxVsReadN",
    ]),
    ("Scoring", [
        "scoreGap", "scoreGapNoncan", "scoreGapGCAG", "scoreGapATAC", "scoreGenomicLengthLog2scale", "scoreDelOpen",
        "scoreDelBase", "scoreInsOpen", "scoreInsBase", "scoreStitchSJshift",
    ]),
    ("Alignments and Seeding", [
        "seedSearchStartLmax", "seedSearchStartLmaxOverLread", "seedSearchLmax", "seedMultimapNmax",
        "seedPerReadNmax", "seedPerWindowNmax", "seedNoneLociPerWindow", "seedSplitMin", "alignIntronMin",
        "alignIntronMax", "alignMatesGapMax", "alignSJoverhangMin", "alignSJstitchMismatchNmax",
        "alignSJDBoverhangMin", "alignSplicedMateMapLmin", "alignSplicedMateMapLminOverLmate",
        "alignWindowsPerReadNmax", "alignTranscriptsPerWindowNmax", "alignTranscriptsPerReadNmax", "alignEndsType",
        "alignEndsProtrude", "alignSoftClipAtReferenceEnds", "alignInsertionFlush",
    ]),
    ("Paired-End reads", [
        "peOverlapNbasesMin", "peOverlapMMp",
    ]),
    ("Windows, Anchors, Binning", [
        "winAnchorMultimapNmax", "winBinNbits", "winAnchorDistNbins", "winFlankNbins", "winReadCoverageRelativeMin",
        "winReadCoverageBasesMin",
    ]),
    ("Chimeric Alignments", [
        "chimOutType", "chimSegmentMin", "chimScoreMin", "chimScoreDropMax", "chimScoreSeparation",
        "chimScoreJunctionNonGTAG", "chimJunctionOverhangMin", "chimSegmentReadGapMax", "chimFilter",
        "chimMainSegmentMultNmax", "chimMultimapNmax", "chimMultimapScoreRange", "chimNonchimScoreDropMin",
        "chimOutJunctionFormat",
    ]),
    ("Quantification of Annotations", [
        "quantMode", "quantTranscriptomeBAMcompression", "quantTranscriptomeBan",
    ]),
    ("2-pass Mapping", [
        "twopassMode", "twopass1readsN",
    ]),
    ("WASP parameters", [
        "waspOutputMode",
    ]),
    ("STARsolo (single cell RNA-seq) parameters", [
        "soloType", "soloCBwhitelist", "soloCBstart", "soloCBlen", "soloUMIstart", "soloUMIlen",
        "soloBarcodeReadLength", "soloStrand", "soloFeatures", "soloUMIdedup", "soloOutFileNames",
    ]),
]
