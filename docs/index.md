# custar: STAR on the GPU

custar aligns RNA-seq reads on an NVIDIA GPU and writes the same files as
STAR 2.7.2a: the same BAM records, `SJ.out.tab`, `ReadsPerGene.out.tab`,
STARsolo matrices and `Log.final.out` statistics. It ports STAR's read mapping
stage by stage to CUDA kernels driven from Python (CuPy), and checks each stage
against STAR itself.

It takes STAR's command line:

```bash
custar --genomeDir star_index --readFilesIn R1.fq.gz [R2.fq.gz] \
    --outFileNamePrefix out/ --outSAMtype BAM Unsorted SortedByCoordinate
```

STAR 2.7.2a is the version inside Cell Ranger 10 and Parabricks 4.8
`rna_fq2bam`. On 5 million mouse 10x reads (GRCm39), on one H200:

| STAR 2.7.2a, 6 threads | Parabricks `rna_fq2bam` | custar |
|---:|---:|---:|
| 88.5 s | 96.0 s | 9.4 s |

custar's output had all 5,951,894 records of STAR's. See
[Benchmarks](benchmarks.md) for two-pass mapping, STARsolo, chimeric
detection, pairs and index building.

::::{grid} 1 1 2 2
:gutter: 2

:::{grid-item-card} {fas}`download` Installation
:link: install
:link-type: doc
:shadow: none

Requirements, the STAR index, and GPU memory.
:::

:::{grid-item-card} {fas}`play` Aligning reads
:link: aligning
:link-type: doc
:shadow: none

STAR's command line, the output files, and groups of reads.
:::

:::{grid-item-card} {fas}`diagram-project` Pipeline
:link: pipeline
:link-type: doc
:shadow: none

Each stage of STAR's mapping, and how it runs on the GPU.
:::

:::{grid-item-card} {fas}`equals` Matching STAR
:link: matching
:link-type: doc
:shadow: none

How the output is tested against STAR, and the options it follows.
:::

::::

```{toctree}
:hidden:
:caption: Guide

install
aligning
alleles
genome
```

```{toctree}
:hidden:
:caption: How it works

pipeline
matching
```

```{toctree}
:hidden:
:caption: Reference

cli
api
benchmarks
development
```
