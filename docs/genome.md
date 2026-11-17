# Building indexes

## genomeGenerate

`custar --runMode genomeGenerate` builds STAR's index on the GPU and writes the
same files as STAR 2.7.2a, byte for byte: `Genome`, `SA`, `SAindex`, the
chromosome tables and, with annotations, the junction database
(`sjdbList.out.tab`, `sjdbInfo.txt`, `exonInfo.tab`, `transcriptInfo.tab` and
the others).

```bash
custar --runMode genomeGenerate --genomeDir GRCm39_star \
    --genomeFastaFiles genome.fa --sjdbGTFfile genes.gtf --sjdbOverhang 100 \
    --genomeSAindexNbases 14 --genomeSAsparseD 1
```

It takes STAR's options: `--genomeSAindexNbases`, `--genomeChrBinNbits`,
`--genomeSAsparseD`, `--genomeSuffixLengthMax`, `--genomeConsensusFile`,
`--sjdbGTFfile` and the `--sjdbGTF*` options, `--sjdbFileChrStartEnd`.

The suffixes are first sorted by their first 21 bases on the GPU, then the ties
by prefix doubling (Larsson-Sadakane), in the order STAR's comparison gives
(bases, then N, then the spacer between chromosomes, ties by position).

| GRCm39 and its GTF | Time | Host memory | GPU memory |
|---|---:|---:|---:|
| STAR 2.7.2a, 32 threads, dense | 27 min | | |
| custar, dense | 5.2 min | 69 GiB | 123 GiB |
| custar, `--genomeSAsparseD 6` | 3.1 min | 30 GiB | 123 GiB |

Building a full mammalian index takes a large GPU (the doubled genome and its
suffixes are sorted at once); aligning on it does not ([GPU memory](install.md#gpu-memory)).

## Junctions inserted on the fly

`--twopassMode Basic` maps the reads once, inserts the junctions they found
into the genome, and maps them again; `--sjdbGTFfile` or
`--sjdbFileChrStartEnd` at the mapping step insert annotated junctions first.
custar inserts them as STAR's `sjdbInsertJunctions` does: with
`--sjdbInsertSave All`, the `_STARgenome` it writes is STAR's byte for byte.

## Sequences added at the mapping step

`--genomeFastaFiles` at the mapping step adds sequences to the loaded genome
(spike-ins, a transgene): new chromosomes after the others, their suffixes
inserted into the suffix array and a new SAindex, as STAR's
`Genome::insertSequences`. `--outSAMfilter KeepOnlyAddedReferences` or
`KeepAllAddedReferences` then keeps the alignments to them.

## liftOver

`--runMode liftOver --genomeChainFiles chain --sjdbGTFfile genes.gtf` writes
`GTFliftOver_1.gtf` as STAR does.
