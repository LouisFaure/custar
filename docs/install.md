# Installation

custar needs Linux, Python 3.11 or newer, and an NVIDIA GPU with CUDA 12.
The GPU libraries come with the `rapids-cu12` extra: CuPy and the nvCOMP C
library. custar writes its BAM output with
[cubam](https://github.com/LouisFaure/cubam), which installs with it:

```bash
pip install \
    "cubam @ git+https://github.com/LouisFaure/cubam" \
    "custar[rapids-cu12] @ git+https://github.com/LouisFaure/custar"
```

or with uv:

```bash
uv pip install \
    "cubam @ git+https://github.com/LouisFaure/cubam" \
    "custar[rapids-cu12] @ git+https://github.com/LouisFaure/custar"
```

## The index

custar reads the index directory that `STAR --runMode genomeGenerate` builds
(STAR 2.7.x), dense or sparse (`--genomeSAsparseD`), and takes it with
`--genomeDir`, as STAR does. The `star/` folder of a Cell Ranger reference
works as it is. custar can also build the index itself, on the GPU, with the
same files as STAR's (see {doc}`genome`):

```bash
custar --runMode genomeGenerate --genomeDir GRCm39_star \
    --genomeFastaFiles genome.fa --sjdbGTFfile genes.gtf --sjdbOverhang 100
```

The index is loaded on the GPU at the start of each run: Genome, SA and
SAindex. For mouse GRCm39 it takes 24.9 GiB dense, 11.3 GiB in Cell Ranger's
sparse index (`--genomeSAsparseD 3`), and 7.9 GiB at `--genomeSAsparseD 6`.

## GPU memory

custar aligns 50 Mb of reads at a time on the GPU (`--groupBases`). With a
dense index and 10x reads this peaks at 48–53 GiB, index included. Smaller
groups need less memory and run slower, for the same output. CUDA itself
takes about 1.2 GiB on top of the index and the reads.

The memory of a group grows with the alignment windows of its reads, not
only with its bases: reads that seed in many places (short inserts, adapters,
small RNA) take several times more. A group that does not fit is aligned in
pieces of its reads, with the same output; set `--groupBases` lower to start
there. Clip adapters (`--clip3pAdapterSeq`) as you would with STAR.

On a smaller GPU, a sparser index and `--genomePacked` (the genome on 2 bits
per base, four times smaller, decoded exactly; alignment takes about 1.5
times as long) bring a run down to:

| Index | Options | GPU memory | Time, 1M reads |
|---|---|---:|---:|
| `--genomeSAsparseD 6` | `--groupBases 2000000` | 11.5 GiB | 10 s |
| `--genomeSAsparseD 6` | `--groupBases 2000000 --genomePacked` | 10.6 GiB | 14 s |
| `--genomeSAsparseD 6` | `--groupBases 500000 --genomePacked` | 7.8 GiB | 33 s |

So a 12 GB GPU takes a `--genomeSAsparseD 6` index, and an 8 GB GPU the same
with `--genomePacked` and small groups. The output on a sparser index is
STAR's on that index, which differs a little from STAR's on a denser one.

To check that a run fits a smaller GPU before buying one, cap CuPy's memory
pool on a large GPU (leave about 1.5 GiB for CUDA itself):

```python
import cupy as cp
from custar.cli import main

cp.get_default_memory_pool().set_limit(size=10 * 2**30)  # a 12 GB GPU
main(["--genomeDir", "idx", "--readFilesIn", "R2.fq.gz",
      "--groupBases", "2000000", "--genomePacked"])
```

## First run

CuPy compiles the kernels on the first run, about 30 s, and keeps them in its
cache (`~/.cupy/kernel_cache`) for later runs.
