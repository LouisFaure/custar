# Pipeline

custar runs the stages of STAR's read mapping in STAR's order, each as GPU
kernels over a group of reads (50 Mb by default) instead of one read at a
time per thread. Each stage keeps STAR's arithmetic and STAR's order of
operations, including its 64-bit unsigned wrap-arounds, sorts and tie-breaks,
so that it gives the same result.

| Stage | STAR function | custar module |
|---|---|---|
| Reading FASTQ | `readLoad` | `custar.fastq` |
| Loading the index | `Genome::genomeLoad` | `custar.genome` |
| Read arrays, clipping | `ReadAlign::oneRead`, `ClipMate` | `custar.align` (`reads.cu`) |
| Seeding | `ReadAlign::mapOneRead`, `maxMappableLength2strands`, `storeAligns` | `custar.align` (`seeds.cu`) |
| Windows | `createExtendWindowsWithAlign`, `assignAlignToWindow` | `custar.align` (`windows.cu`) |
| Stitching | `stitchWindowAligns`, `stitchAlignToTranscript`, `extendAlign` | `custar.align` (`stitch.cu`) |
| Selection, filters | `multMapSelect`, `mappedFilter` | `custar.align` (`select.cu`) |
| Chimeric alignments | `chimericDetectionOld`, `chimericDetectionMult` | `custar.chimeric` (`chim.cu`) |
| Overlapping mates | `peOverlapMergeMap`, `peOverlapSEtoPE` | `custar.align` (`peoverlap.cu`) |
| Records | `outputAlignments`, `alignBAM`, `outputTranscriptSAM` | `custar.output` (`bam.cu`) |
| Sorted BAM | `BAMbinSortByCoordinate`, `BAMbinSortUnmapped` | `custar.sortbam` |
| Junctions, statistics | `outputTranscriptSJ`, `outputSJ`, `Stats` | `custar.junctions`, `custar.logs` (`stats.cu`) |
| Gene counts, transcriptome | `geneCountsAddAlign`, `quantTranscriptome` | `custar.quant` (`quant.cu`) |
| STARsolo | `SoloReadBarcode`, `SoloFeature` | `custar.solo` (`solo.cu`) |
| Junctions inserted on the fly | `sjdbInsertJunctions`, `sjdbBuildIndex` | `custar.insert` (`insert.cu`) |

## Reading

A process of its own inflates each FASTQ file (ISA-L) ahead of the GPU, into
page-locked shared memory, starting while the index loads. The GPU splits the
records and encodes the bases as STAR does. With pairs, the mates of a read
alternate in a group.

## Index

The index files are streamed to the GPU as STAR lays them out: the suffix
array packed on 33 bits or more per entry, the SAindex with its marks, the
genome as one byte per base (or 2 bits with `--genomePacked`), and the
junction database. The kernels read them through the same accessors as
STAR's `PackedArray`.

## Seeding and windows

Seeding runs a thread per read: STAR's search for the longest mappable
pieces, from each start of the read in both directions, through the SAindex
then a binary search of the suffix array. The windows of each read (the
genomic regions its anchors fall in) and the aligns in them follow STAR's
creation and extension rules, a thread per read.

## Stitching

STAR stitches the aligns of each window by a recursion over every subset of
them. custar runs it as an iterative depth-first search, a thread per window,
with its stack in local memory for windows of up to 8 aligns and in global
memory, sized to the window, for the others: CUDA reserves a kernel's local
memory for every thread the GPU can hold, so the common case decides it.

A warp runs its threads' paths one after the other, so the windows are dealt
over the warps by their number of aligns. A window that takes more than its
step budget is cut into subtrees, each a job of its own, and its transcripts
are then recorded in STAR's depth-first order.

## Selection and records

The best transcripts of each read are selected and filtered as by
`multMapSelect` and `mappedFilter`; with `--outFilterType BySJout`, the reads
with unannotated junctions are held and aligned again once all the junctions
are known, as STAR's second stage does. Each record is a job: its CIGAR,
tags and flags are written as BAM (or SAM) bytes on the GPU, and compressed
by cubam's nvCOMP code on a CUDA stream of their own while the next group
aligns. For the sorted BAM, the records go to coordinate bins in host memory
with STAR's sort keys, and each bin is sorted on the GPU at the end.

## Indexes

`--runMode genomeGenerate` sorts the suffixes of the genome and its reverse
complement on the GPU: by their first 21 bases, then the ties by prefix
doubling, in the order of STAR's comparison. Junctions inserted on the fly
(`--twopassMode Basic`, `--sjdbGTFfile` at mapping) are placed in the
suffix array by STAR's binary search, and the SAindex is updated as
`sjdbBuildIndex` updates it. See {doc}`genome`.
