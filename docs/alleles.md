# Allele counts per cell

With STARsolo, custar can count the alleles of each cell at known sites while
it aligns, without writing a BAM file. The counts are the ones cellsnp-lite
gives on the sorted BAM, in the same files, so vireo, numbat and other tools
read them as they are.

```bash
custar --genomeDir star_index --readFilesIn R2.fq.gz R1.fq.gz --outFileNamePrefix out/ \
    --soloType Droplet --soloCBwhitelist 3M-february-2018.txt --soloUMIlen 12 \
    --clipAdapterType CellRanger4 --outSAMtype None \
    --soloSNPsites snps.vcf.gz --soloSNPbarcodes cells.txt --soloSNPminCOUNT 2
```

This writes `out/Solo.out/SNP/`: `cellSNP.base.vcf`, `cellSNP.samples.tsv`
and the `cellSNP.tag.AD.mtx`, `DP` and `OTH` matrices, the files of
`cellsnp-lite -s Aligned.sortedByCoord.out.bam -b cells.txt -R snps.vcf.gz
--cellTAG CB --UMItag UB --minCOUNT 2`. The STARsolo matrices are written as
usual.

These options are custar's own. STAR has none of them.

| Option | |
|---|---|
| `--soloSNPsites` | The sites: a VCF, plain or gzipped. Only the chromosome, position, REF and ALT are read. |
| `--soloSNPbarcodes` | The cells, one barcode per line, in the order of the output. Without it, every barcode with a counted read at a site, sorted. |
| `--soloSNPminCOUNT`, `--soloSNPminMAF` | A site is kept when its total count is at least this (20 by default) and its minor allele is at least this fraction of it (0). |
| `--soloSNPminMAPQ`, `--soloSNPminLEN` | Reads with at least this MAPQ (20: STAR's unique reads) and this many aligned bases (30). With 3 or less, multimappers count too. |

For 10x data, add `--clipAdapterType CellRanger4`. It clips the template
switch oligo at the 5' end of the cDNA reads and the polyA tail at the 3'
end, as Cell Ranger does before aligning (custar follows STAR 2.7.11b's
version of it). Without it, a read that starts with the 30-base TSO only just
passes STAR's filter on the aligned length, and one more mismatch makes it
fail: such reads are lost far more often when they carry the alternative
allele (74% against 27% for the reference allele, on reads of a human
multiome sample). That biases the counts towards the reference.

On that sample (178 million reads, 5,021 cells, the 1000 Genomes sites of
numbat), the counts with `--clipAdapterType CellRanger4` match those of
cellsnp-lite on Cell Ranger ARC's BAM for 99% of the (site, cell) entries,
with 1% less depth and the same alternative allele fraction. Without the
clipping, 89% match and the alternative allele counts are 13% lower. The rest
of the difference comes from Cell Ranger's own barcode and UMI correction and
its mapping quality for multimappers.

## What is counted

The rules are those of cellsnp-lite 1.2.3 in mode 1a, as cubam implements
them:

- A read counts at a site when one of its aligned bases covers it. A
  deletion, an intron or a soft clip at the site does not count.
- The read must be uniquely mapped, with at least 30 aligned bases, and
  STARsolo must have given it a barcode in the list. Reads that failed the
  Illumina filter (`:Y:` in the name line, flag 0x200 in the BAM) do not
  count.
- With `--soloSNPminMAPQ` at 3 or less, multimappers count too. STAR gives
  them a MAPQ of 3 (2 loci), 1 (3 or 4 loci) or 0 (more), and their primary
  record counts: one per read, or each of the best ones with
  `--outSAMprimaryFlag AllBestScore`, among the first `--outSAMmultNmax`.
- Each (site, cell, UMI) counts once: the base of the first record of that
  UMI in the sorted BAM.
- Sites with more than two alleles, or a REF or ALT longer than one base, are
  skipped. Chromosome names match with or without the `chr` prefix.
- REF and ALT come from the VCF. When ALT is `.`, it is the most frequent
  other base.

The cell barcode and UMI are those of the `CB` and `UB` tags below.

## CB and UB tags

`--outSAMattributes NH HI AS nM CB UB` adds the cell barcode and the
corrected UMI to the sorted BAM, as STAR 2.7.3a and later do (STAR 2.7.2a
cannot write them):

- `CB`: the barcode STARsolo assigned to the read (an exact match, a single
  one-mismatch match, or several resolved by their probabilities), `-` when
  it has none.
- `UB`: for reads STARsolo counts in a gene, the UMI after the 1MM_All
  correction within the read's cell and gene. A UMI one mismatch from
  another becomes the UMI of its group with the most reads. Other reads with
  a barcode keep their UMI. Reads without a barcode get `-`.

The gene is from the first feature of `--soloFeatures`, as in STAR. That
feature must be `Gene` or `GeneFull`. The tags need `--outSAMtype BAM
SortedByCoordinate` and `--soloUMIdedup 1MM_All` first.

Without a whitelist (`--soloCBwhitelist None`), the `CB` of a read is the
barcode of the read when STARsolo counted at least one read of that barcode
in the first feature, and `-` otherwise, as in STAR 2.7.11b. STAR 2.7.11b writes broken
tags without a whitelist when `GeneFull` comes before `Gene` in
`--soloFeatures` (it takes the barcodes of one feature from the list of the
other). custar writes the barcodes of the first feature.

The gene of the `UB` tag is the one STAR 2.7.11b finds, from all the
alignments of the read. With `--outSAMmultNmax` or `--quantMode
TranscriptomeSAM`, it can differ from the gene of the `Gene` matrix, which
follows STAR 2.7.2a. In the same way, `--outQSconversionAdd` converts the
qualities of the barcode reads for the tags (as STAR 2.7.11b), not for the
matrices (as STAR 2.7.2a).

The BAM records stay those of STAR 2.7.2a. One difference with STAR 2.7.11b
reaches the allele counts: with `--outSAMfilter KeepAllAddedReferences`,
STAR 2.7.11b sets NH and the MAPQ from the alignments left after the filter,
and STAR 2.7.2a from all of them. A read with one alignment on the genome and
one on an added sequence then has MAPQ 3 in custar, and does not count with
the default `--soloSNPminMAPQ`.

Barcodes in the list are matched as they are: a Cell Ranger `barcodes.tsv.gz`
has a `-1` suffix that STARsolo's barcodes do not have.

## Validation

The tests compare custar with STAR 2.7.11b on mouse chr19 reads. The sorted
BAM records are the same bytes, CB and UB included, with:

- `--outSAMunmapped Within`, `--outFilterType BySJout` and each feature
- no whitelist, also with `--outSAMmultNmax 1`
- multimappers with `--outSAMprimaryFlag AllBestScore --outSAMmultNmax 2`
- `--quantMode TranscriptomeSAM` and `--outQSconversionAdd`
- reads that failed the Illumina filter, and an input where no read maps

The allele counts are the same files as those of cellsnp-lite (cubam) on the
sorted BAM of STAR 2.7.11b. The tests cover unique reads, multimappers (MAPQ
0 and 1), no whitelist, reads that failed the filter, and sites outside
their contig. A test runs them on a GPU that holds 2000 records at
once: the counts go in ranges of sites and cells, with the same files.

On 5 million mouse 10x reads with 2 million sites, the counts are the same
files as cubam's on custar's sorted BAM. Counting adds a few seconds to a run
of about 27 s.
