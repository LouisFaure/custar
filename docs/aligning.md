# Aligning reads

::::{tab-set}
:sync-group: interface

:::{tab-item} Shell
:sync: shell

```bash
# single reads, such as the cDNA read of 10x
custar --genomeDir GRCm39_star --readFilesIn R2.fq.gz \
    --outFileNamePrefix out/ --outSAMtype BAM Unsorted

# pairs, a sorted BAM and gene counts
custar --genomeDir GRCm39_star --readFilesIn R1.fq.gz R2.fq.gz \
    --outFileNamePrefix out/ --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts
```

See {doc}`cli` for the options.
:::

:::{tab-item} Python
:sync: python

```python
from custar.genome import Genome
from custar.options import StarOptions
from custar.run import align_reads

# Load the index once, for several samples
g = Genome.load("GRCm39_star")
for s in ["s1", "s2"]:
    align_reads(g, f"{s}_R1.fq.gz", f"{s}/", r2=f"{s}_R2.fq.gz",
                opt=StarOptions(quantMode=("GeneCounts",)), sorted_coord=True)
```

See {doc}`api` for the parameters.
:::

::::

custar takes STAR's options, with the same names and values. The reads are
FASTQ, gzipped or not (`--readFilesCommand` is not needed): files, pipes,
standard input (`-`), or http, https and ftp URLs. `--readFilesIn`
takes one file for single reads or two for pairs, each possibly a
comma-separated list of files: `--outSAMattrRGline` then gives one read group
per file, as in STAR. `--readFilesType SAM SE` or `SAM PE` reads the records
of SAM files instead.

## Reads from SRA

custar reads FASTQ from pipes and URLs, so a run can be aligned while it
downloads, with no FASTQ on disk.

The recommended way is to download the run with the SRA Toolkit, and let
`fasterq-dump` stream it (`--split-spot`: the reads of a spot one after the
other, as `--stdout` requires). Run `prefetch` first: `fasterq-dump` then
reads the run from disk, run from the same directory.

```bash
prefetch SRR41757885
custar --genomeDir GRCm39_star --outFileNamePrefix out/ \
    --readFilesIn <(fasterq-dump --split-spot --stdout SRR41757885)
```

`--split-spot` interleaves the mates of pairs, which STAR's command line
does not take: for pairs, write the two files with
`fasterq-dump --split-files`, or read them from ENA.
[ffq](https://github.com/pachterlab/ffq) finds the files of a run on ENA, and
custar downloads them (http, https and ftp URLs) as it reads them:

```bash
custar --genomeDir GRCh38_star --outFileNamePrefix out/ --readFilesIn \
    $(ffq --ftp SRR1039508 | jq -r '.[] | select(.filename | test("_[12].fastq.gz$")) | .url')
```

The `jq` filter keeps the two files of the mates, `_1` then `_2`.

With `--twopassMode Basic` the reads are read twice: custar first copies
pipes, standard input and URLs (as they are, compressed or not) into
`<prefix>_STARtmp/`, and removes the copy at the end.

## Output

custar writes the files that STAR writes, under `--outFileNamePrefix`:

`Aligned.out.bam`
: The records in input order, as STAR writes them with `--runThreadN 1`. With
  more threads, STAR writes the same records in another order.

`Aligned.sortedByCoord.out.bam`
: The records in STAR's coordinate order, byte for byte.

`Aligned.out.sam`
: With `--outSAMtype SAM`, from STAR's SAM writer (which differs from its BAM
  writer in a few flags and fields: custar follows both).

`SJ.out.tab`, `Log.final.out`
: The junctions, and the same statistics (the times differ).

`ReadsPerGene.out.tab`, `Aligned.toTranscriptome.out.bam`
: With `--quantMode GeneCounts TranscriptomeSAM`.

`Solo.out/`
: With `--soloType Droplet` (or `CB_UMI_Simple`): the matrices, barcodes, features and stats of
  STARsolo. With `--soloOutFormat h5ad` (custar's option, `pip install
  'custar[h5ad]'`), each feature's matrix is also, or instead with `h5ad`
  alone, an AnnData file `Solo.out/<feature>.h5ad`: the cells with a count
  as rows, the features as columns (gene IDs and symbols, or the junctions
  of `SJ.out.tab`), the counts of the first `--soloUMIdedup` as `X` and the
  others as layers. Its counts are compressed on the GPU, as
  [GATAC](https://github.com/scverse/gatac) writes its matrices; any HDF5
  reader reads the file. The files are about three times smaller than the
  MTX ones.

`Chimeric.out.junction`, `Chimeric.out.sam`
: With chimeric detection (`--chimSegmentMin`).

`Unmapped.out.mate1`, `Unmapped.out.mate2`
: With `--outReadsUnmapped Fastx`.

`--outStd SAM`, `BAM_Unsorted`, `BAM_SortedByCoordinate` or `BAM_Quant` sends
that file to the standard output instead. The BAM blocks are compressed on
the GPU, by cubam, while the next reads are aligned.

## Groups of reads

`--groupBases` (50 Mb by default) is how many bases the GPU aligns at once.
It changes the speed and the memory, not the output (see
[GPU memory](install.md#gpu-memory)). When a group does not fit in GPU
memory, custar aligns it in pieces of its reads, says so on the standard
error, and keeps the smaller pieces for the rest of the run. STAR aligns one
read at a time per thread; custar aligns a group at a time, each stage over
all its reads, and writes the records in STAR's order.

## Options

`--genomePacked`
: Keep the genome as 2 bits per base on the GPU (four times less memory for
  it, the same output, about 1.5 times the alignment time).

`--verbose`
: Print the time of each step.

`--runThreadN`, `--genomeLoad`, `--limitBAMsortRAM`, `--outTmpDir` and STAR's
other CPU, buffer and memory settings are accepted and have no effect. See
{doc}`matching` for the options custar follows.
