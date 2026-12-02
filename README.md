# custar

Align RNA-seq reads on an NVIDIA GPU, with the exact output of STAR 2.7.2a.

custar is a stage-by-stage CUDA port of STAR driven from Python (CuPy). Every stage is checked against an
instrumented STAR oracle (`tests/oracle`) so that BAM/SAM records, `SJ.out.tab`, gene counts, STARsolo matrices
and `Log.final.out` match STAR 2.7.2a — the version inside Cell Ranger 10 and NVIDIA Parabricks 4.8
`rna_fq2bam` — at 4–10× the speed and a fraction of the host memory.

On top of STAR 2.7.2a, custar includes key single-cell features from STAR 2.7.11b (`--clipAdapterType CellRanger4`,
`CB`/`UB` BAM tags) and GPU-native extensions for single-cell workflows: on-the-fly per-cell allele counting without
writing a BAM (`--soloSNPsites`), GPU-compressed `.h5ad` output (`--soloOutFormat h5ad`), direct FASTQ/URL
streaming, and low-VRAM execution down to 8–12 GB GPUs.

## Speed

Measured on mouse GRCm39 (dense index, 25 GiB in page cache) with one NVIDIA H200 NVL and 96 GiB host RAM:

| Workload (GRCm39) | STAR 2.7.2a | custar | Host RAM (STAR → custar) | GPU RAM |
|---|---:|---:|---:|---:|
| 5M 10x GEX reads (90 bp), unsorted BAM | 88.5 s (6 thr) | **9.4 s** | 26.0 → 4.1 GiB | 48.3 GiB |
| 5M 10x GEX reads, sorted BAM | — | **11.2 s** | 5.1 GiB | 47.8 GiB |
| 5M 10x GEX reads, `--twopassMode Basic`, sorted BAM | 168 s (8 thr) | **20.0 s** | 55.0 → 5.8 GiB | 54.1 GiB |
| 5M 10x GEX reads, STARsolo `Gene SJ GeneFull`, sorted BAM | 83.3 s (6 thr) | **22.1 s** | 26.6 → 5.8 GiB | 48.5 GiB |
| 5M 10x GEX reads, chimeric detection, unsorted BAM | 78.9 s (6 thr) | **11.4 s** | 26.0 → 4.2 GiB | 49.7 GiB |
| 1M simulated pairs (2×100 bp), STAR-Fusion options, unsorted BAM | 121.6 s (6 thr) | **26.2 s** | 26.4 → 4.4 GiB | 60.5 GiB |
| `--runMode genomeGenerate` (GRCm39 + GTF, dense) | 27 min (32 thr) | **5.2 min** | — → 69 GiB | 123 GiB |

On the same 5M 10x reads, STAR 2.7.2a on 16 threads takes 80.9 s (27.8 GiB host), and Parabricks 4.8.0
`rna_fq2bam --no-markdups` takes 96.0 s (`--low-memory`, 54.4 GiB host, 10.6 GiB GPU) or 105.3 s (16 CPUs, 96.0 GiB
host, 30.7 GiB GPU). Full results — including paired-end sorting, added references and sparse indexes — are in
[benchmarks/README.md](benchmarks/README.md).

## Installation

Requires Linux, Python 3.11+, and an NVIDIA GPU with CUDA 12. custar uses
[cubam](https://github.com/LouisFaure/cubam) for GPU BGZF/Deflate compression:

```bash
pip install \
    "cubam @ git+https://github.com/LouisFaure/cubam" \
    "custar[rapids-cu12] @ git+https://github.com/LouisFaure/custar"
```

Add `h5ad` (`custar[rapids-cu12,h5ad]`) to enable `--soloOutFormat h5ad`. CuPy compiles and caches the CUDA kernels
on the first run (~30 s, in `~/.cupy/kernel_cache`). See [docs/install.md](docs/install.md) for `uv` and setup
details.

## Usage

custar is a drop-in replacement for STAR's command line:

```bash
# Bulk or single-end alignment (gzipped FASTQ is detected automatically; no --readFilesCommand needed)
custar --genomeDir star_index --readFilesIn R1.fq.gz [R2.fq.gz] --outFileNamePrefix out/ \
    --outSAMtype BAM Unsorted SortedByCoordinate

# Single-cell: STARsolo with Cell Ranger 4+ clipping, .h5ad output, and on-the-fly allele counts (no BAM written)
custar --genomeDir star_index --readFilesIn R2.fq.gz R1.fq.gz --outFileNamePrefix out/ \
    --soloType Droplet --soloCBwhitelist 3M-february-2018.txt --soloUMIlen 12 \
    --clipAdapterType CellRanger4 --outSAMtype None \
    --soloOutFormat h5ad --soloSNPsites snps.vcf.gz --soloSNPbarcodes cells.txt
```

- **Indexes:** `--genomeDir` accepts any STAR 2.7.x index (including Cell Ranger's `star/` directory), dense or
  sparse (`--genomeSAsparseD`), or one built by `custar --runMode genomeGenerate`.
- **Inputs:** plain or gzipped FASTQ (local files, comma-separated lists, pipes, `-` for stdin, or `http`/`https`/
  `ftp` URLs; auto-spooled for two-pass mode), or SAM (`--readFilesType SAM SE|PE`).
- **Outputs:** writes STAR's files under `--outFileNamePrefix` — `Aligned.out.bam` / `Aligned.out.sam`,
  `Aligned.sortedByCoord.out.bam`, `SJ.out.tab`, `Log.final.out`, and as requested `ReadsPerGene.out.tab`,
  `Aligned.toTranscriptome.out.bam`, `Solo.out/`, `Chimeric.out.junction` / `.sam`, `Unmapped.out.mate1/2`, and
  wiggle/bedGraph signals.

From Python, load the index once on the GPU and align multiple samples without reloading:

```python
from custar.genome import Genome
from custar.options import StarOptions
from custar.run import align_reads

g = Genome.load("star_index")
for s in ["s1", "s2"]:
    align_reads(g, f"{s}_R1.fq.gz", f"{s}/", r2=f"{s}_R2.fq.gz",
                opt=StarOptions(quantMode=("GeneCounts",)), sorted_coord=True)
```

## STAR compatibility & extensions

### STAR 2.7.2a baseline
custar implements all user-facing options of STAR 2.7.2a (`custar --help` lists them by section) and matches its
outputs across:

- **Alignment & filtering:** all seed, window, scoring, end-type, splice-junction and clipping options,
  `--twopassMode Basic` (identical on-the-fly `_STARgenome` files), `--outFilterType BySJout`, and
  `--peOverlapNbasesMin` (merged overlapping mates).
- **Quantification & single-cell:** `--quantMode GeneCounts TranscriptomeSAM` and STARsolo
  (`--soloType Droplet` or `CB_UMI_Simple`, `--soloFeatures Gene SJ GeneFull`, with a whitelist or `None`).
- **Chimeric & variant-aware mapping:** `--chimSegmentMin` / `--chimMultimapNmax` (STAR-Fusion and Arriba
  settings; `Junctions`, `SeparateSAMold`, `WithinBAM HardClip/SoftClip`), `--varVCFfile` (`vA`/`vG`), and WASP
  (`--waspOutputMode SAMtag`, `vW`).
- **On-the-fly references & auxiliary modes:** `--sjdbGTFfile` / `--sjdbFileChrStartEnd` and `--genomeFastaFiles`
  at mapping time, `--outWigType`, `--outStd` (including `BAM_Quant`, which crashes in STAR 2.7.2a), and
  `--runMode genomeGenerate`, `inputAlignmentsFromBAM` (signal and duplicate marking), and `liftOver`.

Unsorted BAM record order and transcriptome primary-alignment RNG draws match STAR with `--runThreadN 1` (with
more threads, STAR writes the same unsorted records in thread-dependent order; sorted BAM and all other outputs
are thread-independent). See [docs/matching.md](docs/matching.md) for the complete option list and oracle testing.

### Selected STAR 2.7.11b features
Options added after STAR 2.7.2a are not supported, except two single-cell features verified byte-for-byte against
STAR 2.7.11b:

- **`--outSAMattributes ... CB UB`:** cell barcode and 1MM_All-corrected UMI tags in `Aligned.sortedByCoord.out.bam`
  (with `--soloType Droplet` or `CB_UMI_Simple`). `Solo.out/` count matrices follow STAR 2.7.2a; `CB`/`UB` tags
  follow STAR 2.7.11b (fixing 2.7.11b's broken no-whitelist tags when `GeneFull` precedes `Gene`).
- **`--clipAdapterType CellRanger4` (with optional `--clip5pAdapterSeq`):** clips the 5' TSO and 3' polyA tail of
  single reads (including STARsolo cDNA reads) as Cell Ranger 4+ and STAR 2.7.11b do.

### Additions beyond STAR
- **Per-cell allele counts while aligning (`--soloSNPsites`):** writes `cellsnp-lite` 1.2.3 (mode 1a) outputs
  (`Solo.out/SNP/`: `cellSNP.base.vcf`, `cellSNP.samples.tsv`, `AD`/`DP`/`OTH` matrices) directly during alignment
  without writing or re-reading a sorted BAM — ready for `vireo`, `numbat`, and similar tools. See
  [docs/alleles.md](docs/alleles.md).
- **GPU-compressed AnnData output (`--soloOutFormat h5ad`):** writes `Solo.out/<feature>.h5ad` (extra
  `--soloUMIdedup` counts as `layers`) using GPU shuffle + nvCOMP Deflate (~3× smaller than MTX; needs
  `custar[h5ad]`). Pass `MTX h5ad` to write both.
- **GPU memory & streaming controls:** `--groupBases`, `--genomePacked` (2-bit genome), automatic OOM group
  splitting/slicing, and native gzip/pipe/URL streaming.

## GPU memory

The index lives on the GPU: for mouse GRCm39, `Genome` + `SA` + `SAindex` take **24.9 GiB** dense, **11.3 GiB**
for Cell Ranger's sparse index (`--genomeSAsparseD 3`), and **7.9 GiB** at `--genomeSAsparseD 6`, plus ~1.2 GiB
for CUDA and the active read group (`--groupBases`, 50M bases by default: ~20–35 GiB; 2M: ~1–2 GiB). If a group
does not fit in free VRAM, custar splits it automatically with identical output.

`--genomePacked` stores the genome as 2 bits per base (2.6 → 0.65 GiB on GRCm39, decoded exactly; ~1.5× alignment
time). Measured on 1M 10x reads on GRCm39 (CuPy memory pool capped to simulate smaller GPUs; identical output):

| Index | Options | GPU memory used | Time |
|---|---|---:|---:|
| `--genomeSAsparseD 6` | `--groupBases 2000000` | 11.5 GiB | 10 s |
| `--genomeSAsparseD 6` | `--groupBases 2000000 --genomePacked` | 10.6 GiB | 14 s |
| `--genomeSAsparseD 6` | `--groupBases 500000 --genomePacked` | 7.8 GiB | 33 s |

A 12 GB GPU runs GRCm39 with `--genomeSAsparseD 6`, and an 8 GB GPU runs it with `--genomePacked` and smaller
groups. A sparser index still matches STAR on that same index, though as in STAR, alignments differ slightly from a
denser index.

## Documentation & development

Guides and references live in `docs/`: [installation](docs/install.md), [aligning & streaming](docs/aligning.md),
[per-cell allele counts](docs/alleles.md), [building indexes](docs/genome.md), [GPU pipeline](docs/pipeline.md),
and [STAR matching](docs/matching.md).

```bash
uv sync --extra rapids-cu12
scripts/build_star.sh        # STAR 2.7.2a into .ref/STAR
tests/oracle/build.sh        # the stage oracle, .ref/STAR-oracle
scripts/make_test_data.sh    # chr19 references, reads, STAR's outputs
uv run pytest                # tests against STAR (about 7 min)
uv run pytest -m slow        # GPU memory stress and genome generation (about 2 min)
```

custar is MIT-licensed, as STAR is. Its FASTQ reader and BGZF writer originate from cubwa (original code, MIT
here), GPU Deflate uses [cubam](https://github.com/LouisFaure/cubam), `.h5ad` GPU chunk writing is adapted from
[GATAC](https://github.com/scverse/gatac), and two CRC-32 helpers in `bamout.py` come from zlib (see
[LICENSE](LICENSE)).
