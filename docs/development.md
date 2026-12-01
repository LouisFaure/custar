# Development

```bash
uv sync --extra rapids-cu12
scripts/build_star.sh        # STAR 2.7.2a into .ref/STAR
tests/oracle/build.sh        # the stage oracle, .ref/STAR-oracle
scripts/make_test_data.sh    # chr19 references, reads, STAR's outputs
uv run pytest                # the tests against STAR (about 7 min)
uv run pytest -m slow        # GPU memory stress and genome generation (about 2 min)
```

custar takes cubam from `../cubam` (a `uv` path source), so clone both side
by side. The tests need a GPU.

`scripts/make_test_data.sh` cuts mouse chr19 and its genes out of a Cell
Ranger GRCm39 reference (set `REFDATA`), builds STAR indexes from it (dense,
sparse, without genes), takes 10x reads (`GEX_R2`, `GEX_R1` for STARsolo),
simulates pairs with `tests/simulate_pe.py`, and runs STAR on them with each
group of options, into `tests/data` (3.5 GB). The genome files that are only references (two-pass runs,
added sequences, the consensus index) are kept as their MD5. `tests/oracle` prints STAR's
intermediate results read by read (see {doc}`matching`).

To compare with STAR, run it with `--runThreadN 1`: with more threads it
writes `Aligned.out.bam` in another order.

## Layout

`src/custar/`
: The run (`cli.py`, `run.py`), the mapping stages (`align.py`), the outputs
  (`output.py`, `sortbam.py`, `junctions.py`, `logs.py`, `quant.py`,
  `solo.py`, `chimeric.py`, `signal.py`), the index (`genome.py`,
  `genomegen.py`, `insert.py`, `addseq.py`), and the readers (`fastq.py`,
  `saminput.py`, `gtf.py`, `vcf.py`).

`src/custar/kernels/`
: The CUDA kernels, one file per STAR stage. `_kernels.py` builds them into
  one module and fills the genome and option structs in constant memory from
  Python field lists.

## Docs

```bash
uv run --group docs sphinx-build -W docs docs/_build/html
```

The logo is the Flux wordmark of cubam and cubwa: `scripts/wordmark.py`
outlines it from the font file.

## Benchmarks

`benchmarks/bench_stages.py` times each stage of custar; the runs of
{doc}`benchmarks` use cubwa's `benchmarks/monitor.py` for wall time and peak
memory.

## License

custar is MIT-licensed, as STAR is. Its FASTQ reader and BGZF writer come
from cubwa; they are original code (not derived from bwa), MIT here. Two
CRC-32 functions of `bamout.py` come from zlib (zlib license, in `LICENSE`).
