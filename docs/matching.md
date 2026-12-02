# Matching STAR

custar aims at the output of STAR 2.7.2a exactly, not at alignments that are
as good. Every field and tag of every record should be the same, the order of
records included, and so should `SJ.out.tab`, the gene counts, the STARsolo
matrices and the statistics of `Log.final.out`.

## How it is tested

**Stage by stage.** `tests/oracle` builds STAR with hooks that print its
intermediate results for every read: the seeds, the windows and their aligns,
the transcripts of each window, the selected alignments. `tests/oracle_compare.py`
finds the first stage where custar differs from it, on the same reads.

**Whole output.** The tests run custar and STAR on mouse chr19, with single
10x reads and simulated pairs (spliced, intronic, with errors, N, insertions,
trimmed mates and fusions), dense and sparse indexes, and every group of
options below, and compare the files: BAM records byte for byte, `SJ.out.tab`,
`ReadsPerGene.out.tab`, `Solo.out/`, `Chimeric.out.junction`, and the
genome files of two-pass mapping and `genomeGenerate`.

**GRCm39.** On 5 million real 10x reads and 1 million simulated pairs, on the
whole mouse genome, custar's BAM records, `SJ.out.tab` and `Log.final.out`
equal STAR's, for each run of {doc}`benchmarks`.

STAR's quirks are kept on purpose: an anchor flag that is never set (which
makes the stitching exhaustive), exon lengths that wrap below zero on 64 bits,
STARsolo's cell barcode probabilities in single precision, a chimeric tie
read from before an array. custar matches what STAR does, not what it
documents.

## Options

custar follows these STAR options (`custar --help` lists them all):

- all the seed, window, alignment, filter and score options;
- `--twopassMode Basic` (with `--sjdbInsertSave All`, the inserted genome in `_STARgenome`; `--twopass1readsN`);
- `--outFilterType BySJout`;
- STARsolo: `--soloType Droplet` (or `CB_UMI_Simple`) `--soloFeatures Gene SJ GeneFull`, with a whitelist or None
  (`--soloCB*`, `--soloUMI*`, `--soloStrand`, `--soloUMIdedup`, `--soloOutFileNames`): the matrices, `barcodes.tsv`,
  `genes.tsv` and stats of `Solo.out/`;
- `--quantMode GeneCounts TranscriptomeSAM` (`--quantTranscriptomeBan`); the primary alignment of
  `Aligned.toTranscriptome.out.bam` is drawn as STAR draws it on one thread;
- chimeric detection (`--chimSegmentMin` and the other `--chim*` options): `--chimOutType Junctions,
  SeparateSAMold, WithinBAM HardClip/SoftClip`, `--chimMultimapNmax` (STAR-Fusion's settings),
  `--chimOutJunctionFormat 0/1`;
- `--peOverlapNbasesMin`, `--peOverlapMMp` (overlapping mates merged, with or without chimeric detection);
- `--outSAMtype BAM Unsorted / SortedByCoordinate`, `SAM`, `None`; `--outSAMmode NoQS`, `--outSAMreadID Number`;
- `--outSAMattributes` (NH HI AS nM NM MD jM jI XS MC ch RG, Standard, All, None), `--outSAMstrandField
  intronMotif`, `--outSAMunmapped Within [KeepPairs]`, `--outSAMattrRGline` (one read group, or one per file),
  `--outSAMprimaryFlag`, `--outSAMmultNmax`, `--outSAMflagOR/AND`, `--outSAMtlen`, `--outMultimapperOrder Random`
  (`--runRNGseed`), `--outSAMheaderHD`, `--outSAMheaderPG`, `--outSAMheaderCommentFile`;
- `--outStd SAM / BAM_Unsorted / BAM_SortedByCoordinate / BAM_Quant` (that file on the standard output; STAR
  2.7.2a crashes with `BAM_Quant`, custar writes the transcriptome BAM);
- `--readFilesIn` with comma-separated files, `--readFilesPrefix`, `--readMapNumber`, `--readNameSeparator`,
  `--outReadsUnmapped Fastx`,
  `--outQSconversionAdd`;
- `--clip5pNbases`, `--clip3pNbases`, `--clip3pAdapterSeq`, `--clip3pAdapterMMp`, `--clip3pAfterAdapterNbases`;
- annotations at the mapping step: `--sjdbGTFfile`, `--sjdbFileChrStartEnd` (the `--sjdbGTF*` options);
- extra sequences at the mapping step: `--genomeFastaFiles` (added to the loaded genome, its SA and SAindex, e.g.
  spike-ins or a transgene), `--outSAMfilter KeepOnlyAddedReferences / KeepAllAddedReferences`;
- `--readFilesType SAM SE|PE` (the records' attributes kept in the outputs);
- `--varVCFfile` (vA, vG) and `--waspOutputMode SAMtag` (vW);
- `--outWigType bedGraph|wiggle [read1_5p|read2]`, `--outWigStrand`, `--outWigNorm`, `--outWigReferencesPrefix`;
- `--runMode inputAlignmentsFromBAM` (signal, `--bamRemoveDuplicatesType`, `--bamRemoveDuplicatesMate2basesN`);
- `--runMode liftOver` (`--genomeChainFiles`, `--sjdbGTFfile`);
- `--runMode genomeGenerate` (`--genomeFastaFiles`, `--genomeSAindexNbases`, `--genomeChrBinNbits`,
  `--genomeSAsparseD`, `--genomeSuffixLengthMax`, `--genomeConsensusFile`, with or without annotations): Genome,
  SA and SAindex as STAR's;
- `--alignEndsType` (Local, EndToEnd, Extend5pOfRead1, Extend5pOfReads12, Extend3pOfRead1),
  `--outFilterIntronMotifs`, `--outFilterIntronStrands`, `--alignInsertionFlush`, `--alignSoftClipAtReferenceEnds`.

## Not supported

- **Later STAR versions.** The options added after 2.7.2a, except STARsolo's
  `CB` and `UB` tags (`--outSAMattributes CB UB`) and `--clipAdapterType
  CellRanger4` (single reads), tested against STAR 2.7.11b. See {doc}`alleles`, which also describes custar's per-cell allele
  counts (`--soloSNPsites`).
- **Thread order.** With several threads, STAR writes `Aligned.out.bam` in
  another order and draws the primary transcriptome alignments per thread;
  custar gives the output of `--runThreadN 1`. The sorted BAM and the other
  files do not depend on the threads.
- **`--outStd BAM_Quant`.** STAR 2.7.2a crashes with it; custar writes the
  transcriptome BAM to the standard output.
