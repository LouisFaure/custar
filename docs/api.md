# Python API

{func}`~custar.run.align_reads` runs an alignment, as `custar` does with
`--runMode alignReads`. Load the genome first with
{meth}`Genome.load <custar.genome.Genome.load>` to align several samples with
one copy of the index on the GPU.

```python
from custar.genome import Genome
from custar.options import StarOptions
from custar.run import align_reads

g = Genome.load("GRCm39_star")
align_reads(g, "s1_R1.fq.gz", "s1/", r2="s1_R2.fq.gz",
            opt=StarOptions(quantMode=("GeneCounts",)), sorted_coord=True)
```

{func}`~custar.cli.main` takes a STAR command line as a list, for every
`--runMode`. The stages of {doc}`pipeline` are functions of their modules,
but they are not a stable API yet.

```{eval-rst}
.. currentmodule:: custar

.. autosummary::
   :toctree: generated
   :nosignatures:

   run.align_reads
   genome.Genome
   genomegen.genome_generate
   options.StarOptions
   cli.main
```
