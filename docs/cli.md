# Command line

```bash
custar --genomeDir GRCm39_star --readFilesIn R1.fq.gz R2.fq.gz \
    --outFileNamePrefix out/ --outSAMtype BAM SortedByCoordinate
```

`custar` takes STAR's command line: the same options, with the same names,
values and defaults. `--runMode` selects what it does, as in STAR. See
{doc}`aligning` for the output, and {doc}`matching` for what each option
group does.

`custar --help` lists the options, and works on a machine without a GPU:

```{literalinclude} generated/cli_help.txt
:language: text
```

## STAR's options

By the sections of STAR's `parametersDefault`. Options marked \* are
accepted and have no effect on the output (CPU threads, temporary files,
memory limits); "default only" means that only STAR's default value is
supported.

```{include} generated/cli_options.md
```
