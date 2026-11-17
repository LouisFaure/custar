# Benchmarks

custar must give the same output as STAR 2.7.2a, faster than Parabricks `rna_fq2bam`.

All runs: one NVIDIA H200 NVL (141 GB), 6 CPU threads and 96 GiB of host memory (SLURM allocation) unless said
otherwise, mouse GRCm39 (10x `refdata-gex-GRCm39-2024-A`, its genes) in a dense STAR index
(`--genomeSAsparseD 1`, as Parabricks requires; `--genomeSAindexNbases 14 --sjdbOverhang 100`), built by STAR
2.7.2a. The index (25 GiB) is in the page cache for every run. Wall time, peak host memory (the process tree)
and peak GPU memory come from cubwa's `benchmarks/monitor.py`.

## Read sets

| Set | Reads | Source |
|---|---|---|
| `gex5M` | 5M reads, 90 bp | 10x 3' GEX, R2 of a mouse sample (first 5M reads) |
| `simpe1M` | 1M pairs, 2x100 bp | `tests/simulate_pe.py` on GRCm39 and its GTF: 80% spliced transcript fragments, 10% intronic, 10% random; 0.4/0.6% errors, some N and insertions, 5% trimmed |

## gex5M, single reads

| Aligner | Wall | Host memory | GPU memory | Same as STAR |
|---|---:|---:|---:|---|
| STAR 2.7.2a (Cell Ranger 10 build), 6 threads | 88.5 s | 26.0 GiB | | |
| STAR 2.7.2a, 16 threads (16 CPUs) | 80.9 s | 27.8 GiB | | |
| Parabricks 4.8.0 `rna_fq2bam --no-markdups --low-memory --memory-limit 40` | 96.0 s | 54.4 GiB | 10.6 GiB | same counts in Log.final.out |
| Parabricks 4.8.0 `rna_fq2bam --no-markdups`, 16 CPUs, 256 GiB | 105.3 s | 96.0 GiB | 30.7 GiB | same counts in Log.final.out |
| custar, `--outSAMtype BAM Unsorted` | 9.4 s | 4.1 GiB | 48.3 GiB | 5,951,894 of 5,951,894 records, SJ.out.tab, Log.final.out |
| custar, `--outSAMtype BAM SortedByCoordinate` | 11.2 s | 5.1 GiB | 47.8 GiB | the sorted BAM byte for byte (records) |

Parabricks in its default mode needs more host memory than the 96 GiB allocation (it was killed at 85 GiB),
hence `--low-memory`; the 16-CPU run is a separate SLURM job on the same GPU model. Parabricks always sorts
its BAM (and marks duplicates unless `--no-markdups`); its own log gives 35 to 42 s for the mapping alone.

custar's time splits into about 4 s to start and load the index, 3 s of GPU work for the 5M reads, and the
reading of the FASTQ file and writing of the BAM file in between.

## gex5M, two passes

`--twopassMode Basic --outSAMtype BAM SortedByCoordinate`: the first pass finds the junctions, they are inserted
into the genome (its sequence, suffix array and SAindex), and the second pass aligns the reads again.

| Aligner | Wall | Host memory | GPU memory | Same as STAR |
|---|---:|---:|---:|---|
| STAR 2.7.2a, 8 threads (8 CPUs, 160 GiB, SLURM) | 168 s | 55 GiB | | |
| custar | 20.0 s | 5.8 GiB | 54.1 GiB | 5,954,960 sorted records, both SJ.out.tab, Log.final.out |

The insertion of 286,884 junctions (17,615 new) takes custar 3.4 s; STAR's SAindex update is a loop over the
358M prefixes, run here in chunks that start at indices whose state is known (`kernels/insert.cu`).

## gex5M, STARsolo

`--soloType Droplet --soloCBwhitelist 3M-february-2018 --soloUMIlen 12 --outSAMtype BAM SortedByCoordinate`, the
barcode reads (R1, 28 bp) as the second file:

| Aligner | Wall | Host memory | GPU memory | Same as STAR |
|---|---:|---:|---:|---|
| STAR 2.7.2a, 6 threads | 94 s | | | |
| custar | 24.2 s | 5.7 GiB | 48.4 GiB | matrix.mtx (1,539,554 entries), Gene.stats, barcodes.tsv, the sorted BAM |

With `--soloFeatures Gene SJ GeneFull` (the same reads, sorted BAM): STAR 2.7.2a on 6 threads 83.3 s (26.6 GiB),
custar 22.1 s (5.8 GiB host, 48.5 GiB GPU); the three matrices, their stats and the sorted BAM are the same.

The cell barcodes and UMIs are matched on the GPU, a thread per read (whitelist of 3.7M barcodes, exact, one N or one
mismatch), and the UMIs of each cell and gene are collapsed a thread per group.

## gex5M, chimeric detection

`--chimSegmentMin 12 --chimJunctionOverhangMin 12 --chimScoreJunctionNonGTAG -4 --alignSJstitchMismatchNmax 5 -1 5 5
--chimSegmentReadGapMax 3 --outSAMtype BAM Unsorted`:

| Aligner | Wall | Host memory | GPU memory | Same as STAR |
|---|---:|---:|---:|---|
| STAR 2.7.2a, 6 threads | 78.9 s | 26.0 GiB | | |
| custar | 11.4 s | 4.2 GiB | 49.7 GiB | Chimeric.out.junction (271,490 lines), the BAM records, SJ.out.tab |

With chimeric detection on, STAR keeps every transcript of a window, not only those within
`--outFilterMultimapScoreRange` of the best, which can change the main alignments too; custar does the same.

## simpe1M, STAR-Fusion's options

STAR-Fusion's STAR command (`--chimSegmentMin 12 --chimJunctionOverhangMin 8 --chimOutJunctionFormat 1
--alignSJDBoverhangMin 10 --alignMatesGapMax 100000 --alignIntronMax 100000 --alignSJstitchMismatchNmax 5 -1 5 5
--outSAMattrRGline ID:GRPundef --chimMultimapScoreRange 3 --chimScoreJunctionNonGTAG -4 --chimMultimapNmax 20
--chimNonchimScoreDropMin 10 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --alignInsertionFlush Right
--alignSplicedMateMapLminOverLmate 0 --alignSplicedMateMapLmin 30`), unsorted BAM:

| Aligner | Wall | Host memory | GPU memory | Same as STAR |
|---|---:|---:|---:|---|
| STAR 2.7.2a, 6 threads | 121.6 s | 26.4 GiB | | |
| custar | 26.2 s | 4.4 GiB | 60.5 GiB | Chimeric.out.junction (7,558 lines), the BAM records, SJ.out.tab |

The overlapping mates of a pair are merged and mapped again as one read (`--peOverlapNbasesMin`), so pairs cost
about twice the mapping here.

## simpe1M, pairs

| Aligner | Wall | Host memory | GPU memory | Same as STAR |
|---|---:|---:|---:|---|
| STAR 2.7.2a, 5 threads, unsorted and sorted BAM | 137 s (mapping and sorting) | | | |
| custar, unsorted and sorted BAM | 15.9 s | 4.6 GiB | 61.7 GiB | 2,003,753 sorted records, SJ.out.tab, Log.final.out |

Pairs cost more than single reads: STAR stitches the seeds of a window by trying every subset of them (the
anchor that would stop it is never marked, an unsigned comparison in STAR), and windows with two mates have
more seeds. A few windows take hundreds of thousands of steps. custar gives each window a thread, deals the
windows over the warps by size, and splits the windows past a step budget into subtrees that run as jobs of
their own (see `align.stitch`).

## Building the index

`--runMode genomeGenerate --genomeFastaFiles genome.fa --genomeSAindexNbases 14 --genomeChrBinNbits 18
--sjdbGTFfile genes.gtf --sjdbOverhang 100` on GRCm39 (10x refdata-gex-GRCm39-2024-A):

| Tool | Wall | Host memory | GPU memory | Same as STAR |
|---|---:|---:|---:|---|
| STAR 2.7.2a (Cell Ranger 10 build), 32 threads, SLURM | 27 min | | | |
| custar | 5.2 min | 69 GiB | 123 GiB | every file byte for byte (Genome, SA 22 GiB, SAindex, the junction and transcript tables) |

custar sorts the 5.46 billion suffixes of the genome and its reverse complement (those starting with N too) by
their first 21 bases in buckets, then refines the ties by prefix doubling (Larsson-Sadakane, the ranks updated in
place); each spacer between chromosomes ranks above every suffix, by position, which gives STAR's order of
suffixes equal up to a spacer. The SA is STAR's sample of that order; the SAindex and the junction insertion are
STAR's algorithms.

## Reproduce

```bash
benchmarks/bench_stages.py INDEX READS.fq.gz [GROUP_BASES]   # time per GPU stage on one group
```

The runs above: `bench/run_baselines.sh` (STAR, Parabricks), `bench/pb_bigalloc.sbatch` (16-CPU runs), and
`custar --genomeDir INDEX --readFilesIn ... --outSAMtype BAM Unsorted` under monitor.py. Outputs were compared
with `samtools view A.bam | cmp - <(samtools view B.bam)` (sorted BAM), or after sorting the SAM lines
(unsorted BAM of STAR on several threads), and `cmp` on SJ.out.tab.

## Extra sequences at the mapping step (`gex5M`, `--genomeFastaFiles`)

The dense GRCm39 index with 45 kb of extra sequences added when the genome loads (`tests/data/extra1.fa`,
`extra2.fa`: copies of chr19 regions, random and IUPAC sequences; `bench/addseq.sh`). STAR inserts 88,144 suffixes
into the SA, then rebuilds the SAindex (4.6 min of its 5.8 min on 6 threads).

| Aligner | Wall | Host memory | GPU memory | Same as STAR |
|---|---:|---:|---:|---|
| STAR 2.7.2a, 6 threads | 347.0 s | 27.5 GiB | | |
| custar | 34.7 s | 23.4 GiB | 54.7 GiB | 5,954,663 of 5,954,663 records (2,769 on the added sequences; STAR's 6 threads change their order only), SJ.out.tab, Log.final.out |

## Sparser index and the 2-bit genome (`gex5M`, `--genomeSAsparseD 6`)

GRCm39 with its GTF at `--genomeSAsparseD 6`, built by custar (185 s; Genome 2.6, SA 3.8, SAindex 1.5 GiB).

| Aligner | Wall | GPU memory | Same as STAR |
|---|---:|---:|---|
| STAR 2.7.2a, 6 threads | 87.1 s | | |
| custar | 12.0 s | 47.3 GiB | the records of the packed run below |
| custar `--genomePacked` | 18.2 s | 45.7 GiB | 5,955,396 of 5,955,396 records (as sets: STAR's 6 threads change the order), SJ.out.tab, Log.final.out |

The two custar BAM files are byte for byte the same. GPU memory at the default `--groupBases`; see README.md for
small GPUs.
