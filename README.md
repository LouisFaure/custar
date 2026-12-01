# custar

Align RNA-seq reads on the GPU, with the same output as STAR 2.7.2a.

custar ports STAR's read mapping stage by stage to CUDA kernels driven from Python (CuPy), in the style of
[cubam](https://github.com/LouisFaure/cubam) and cubwa. Each stage is checked against STAR itself:
`tests/oracle` builds STAR with hooks that print its seeds, windows and transcripts for every read.

STAR 2.7.2a is the version inside Cell Ranger 10 and Parabricks 4.8 `rna_fq2bam`; its mapping code is
almost unchanged up to 2.7.11b.

## Usage

custar takes STAR's command line:

```bash
custar --genomeDir star_index --readFilesIn R1.fq.gz [R2.fq.gz] --outFileNamePrefix out/ \
    --outSAMtype BAM Unsorted SortedByCoordinate
```

`--genomeDir` is an index built by `STAR --runMode genomeGenerate` (2.7.x) or by `custar --runMode genomeGenerate`
(the same files), dense or sparse (`--genomeSAsparseD`, as in the Cell Ranger references). custar writes, as STAR does:

- `Aligned.out.bam`: the records of STAR in input order (as STAR writes them with `--runThreadN 1`;
  with more threads STAR writes the same records in another order), or `Aligned.out.sam`,
- `Aligned.sortedByCoord.out.bam`: the records in STAR's coordinate order, byte for byte,
- `SJ.out.tab` and `Log.final.out` (the same statistics; the times differ),
- with the options below: `ReadsPerGene.out.tab`, `Aligned.toTranscriptome.out.bam`, `Solo.out/`,
  `Chimeric.out.junction`, `Unmapped.out.mate1/2`.

From Python: `custar.run.align_reads(genome_dir, r1, out_prefix, r2=..., opt=StarOptions(...))`.

## What is the same as STAR

Tested against STAR 2.7.2a on single reads (10x GEX) and pairs (simulated), dense and sparse indexes, with and
without annotated junctions, and on the whole mouse genome (5M GEX reads, 1M pairs): identical BAM records,
`SJ.out.tab`, `ReadsPerGene.out.tab`, `Log.final.out` statistics, and with `--twopassMode Basic` the genome STAR
builds on the fly (Genome, SA, SAindex byte for byte).

STAR options custar follows (`custar --help` lists them):

- all the seed, window, alignment, filter and score options;
- `--twopassMode Basic` (with `--sjdbInsertSave All`, the inserted genome in `_STARgenome`; `--twopass1readsN`);
- `--outFilterType BySJout`;
- STARsolo: `--soloType Droplet --soloFeatures Gene SJ GeneFull`, with a whitelist or None (`--soloCB*`, `--soloUMI*`,
  `--soloStrand`, `--soloUMIdedup`, `--soloOutFileNames`): the matrices, `barcodes.tsv`, `genes.tsv` and stats of
  `Solo.out/`;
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

Not supported: the options of STAR versions after 2.7.2a, except the `CB` and `UB` tags of STARsolo
(`--outSAMattributes CB UB`) and `--clipAdapterType CellRanger4` (single reads), as STAR 2.7.11b writes them.

custar's own additions: per-cell allele counts at known sites while aligning (`--soloSNPsites`), the files of
cellsnp-lite on the sorted BAM, without writing it (see [docs/alleles.md](docs/alleles.md)); the STARsolo matrices as
`.h5ad` files (`--soloOutFormat h5ad`, with `custar[h5ad]`).

On several threads STAR writes `Aligned.out.bam` in another order, and draws the primary transcriptome alignments
per thread; the sorted BAM and the other files do not depend on the threads.

## Speed

5M mouse 10x GEX reads (90 bp), GRCm39, one NVIDIA H200 NVL, 6 CPU threads, 96 GiB of host memory:

| Aligner | Wall | Host memory | GPU memory |
|---|---:|---:|---:|
| STAR 2.7.2a, 6 threads, unsorted BAM | 88.5 s | 26.0 GiB | |
| STAR 2.7.2a, 16 threads, unsorted BAM | 80.9 s | 27.8 GiB | |
| Parabricks 4.8.0 `rna_fq2bam --no-markdups` (`--low-memory`) | 96.0 s | 54.4 GiB | 10.6 GiB |
| Parabricks 4.8.0 `rna_fq2bam --no-markdups`, 16 CPUs, 256 GiB | 105.3 s | 96.0 GiB | 30.7 GiB |
| custar, unsorted BAM | 9.4 s | 4.1 GiB | 48.3 GiB |
| custar, sorted BAM | 11.2 s | 5.1 GiB | 47.8 GiB |
| STAR 2.7.2a, 8 threads, `--twopassMode Basic`, sorted BAM | 168 s | 55 GiB | |
| custar, `--twopassMode Basic`, sorted BAM | 20.0 s | 5.8 GiB | 54.1 GiB |
| STAR 2.7.2a, 6 threads, STARsolo (10x v3 whitelist), sorted BAM | 94 s | | |
| custar, STARsolo, sorted BAM | 24.2 s | 5.7 GiB | 48.4 GiB |
| STAR 2.7.2a, 6 threads, STARsolo Gene SJ GeneFull, sorted BAM | 83.3 s | 26.6 GiB | |
| custar, STARsolo Gene SJ GeneFull, sorted BAM | 22.1 s | 5.8 GiB | 48.5 GiB |
| STAR 2.7.2a, 6 threads, chimeric detection, unsorted BAM | 78.9 s | 26.0 GiB | |
| custar, chimeric detection, unsorted BAM | 11.4 s | 4.2 GiB | 49.7 GiB |
| STAR 2.7.2a, 32 threads, `--runMode genomeGenerate` (GRCm39 and its GTF, dense) | 27 min | | |
| custar, `--runMode genomeGenerate`, the same index byte for byte | 5.2 min | 69 GiB | 123 GiB |
| STAR 2.7.2a, 6 threads, STAR-Fusion's options, 1M simulated pairs | 121.6 s | 26.4 GiB | |
| custar, STAR-Fusion's options, 1M simulated pairs | 26.2 s | 4.4 GiB | 60.5 GiB |

Times include loading the index (25 GiB) from the page cache. Details and the paired-end numbers are in
[benchmarks/README.md](benchmarks/README.md). `--groupBases` sets how many bases are aligned at once on the
GPU: smaller groups take less GPU memory, for the same output.

## GPU memory

The index lives on the GPU: Genome, SA and SAindex (GRCm39: 24.9 GiB dense, 11.3 GiB for Cell Ranger's sparse index
`--genomeSAsparseD 3`, 7.9 GiB at `--genomeSAsparseD 6`), plus about 1.2 GiB for CUDA itself, plus the reads aligned
at once (`--groupBases`, 50M by default: about 20-35 GiB more; 2M: about 1-2 GiB, a little slower).
`--genomePacked` keeps the genome as 2 bits per base (2.6 GiB to 0.65 GiB for GRCm39, decoded exactly; the
alignment takes about 1.5 times as long). Measured with 1M 10x reads on GRCm39 (the CuPy pool capped as on a smaller
GPU; the outputs the same as without the cap):

| Index | Options | GPU memory used | Time |
|---|---|---:|---:|
| `--genomeSAsparseD 6` | `--groupBases 2000000` | 11.5 GiB | 10 s |
| `--genomeSAsparseD 6` | `--groupBases 2000000 --genomePacked` | 10.6 GiB | 14 s |
| `--genomeSAsparseD 6` | `--groupBases 500000 --genomePacked` | 7.8 GiB | 33 s |

So a 12 GB GPU takes a `--genomeSAsparseD 6` index, and an 8 GB one with `--genomePacked` and small groups. A sparser
index is still exact (STAR gives the same alignments on it) but not the same as on a denser one, as with STAR.

## Development

```bash
uv sync --extra rapids-cu12
scripts/build_star.sh        # STAR 2.7.2a into .ref/STAR
tests/oracle/build.sh        # the stage oracle, .ref/STAR-oracle
scripts/make_test_data.sh    # chr19 references, reads, STAR's outputs
uv run pytest                # the tests against STAR (about 7 min)
uv run pytest -m slow        # GPU memory stress and genome generation (about 2 min)
```

custar is MIT-licensed, as STAR is. Its FASTQ reader and BGZF writer come from cubwa; they are original code
(not derived from bwa), MIT here.
