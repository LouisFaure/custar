"""The CUDA kernels of custar (kernels/*.cu), compiled once per process, and the constants they read."""

from __future__ import annotations

from functools import cache
from importlib import resources

import numpy as np

SOURCES = ["common.cuh", "reads.cu", "seeds.cu", "windows.cu", "stitch.cu", "select.cu", "chim.cu", "variants.cu",
           "peoverlap.cu", "bam.cu", "stats.cu", "insert.cu", "quant.cu", "solo.cu", "signal.cu", "index.cu"]

# (name, C type): every field takes 8 bytes, so the structs pack as numpy records without padding
GENOME_FIELDS = [
    ("G", "const u8*"), ("SA", "const u8*"), ("SAi", "const u8*"), ("SAiStart", "const u64*"),
    ("chrStart", "const u64*"), ("chrBin", "const u64*"), ("chrLength", "const u64*"),
    ("sjdbStart", "const u64*"), ("sjdbEnd", "const u64*"), ("sjDstart", "const u64*"), ("sjAstart", "const u64*"),
    ("sjdbMotif", "const u8*"), ("sjdbShiftLeft", "const u8*"), ("sjdbShiftRight", "const u8*"),
    ("sjdbStrand", "const u8*"),
    ("nGenome", "u64"), ("nSA", "u64"), ("GstrandBit", "u64"), ("GstrandMask", "u64"), ("saWordLength", "u64"),
    ("saiWordLength", "u64"), ("SAiMarkNmaskC", "u64"), ("SAiMarkNmask", "u64"), ("SAiMarkAbsentMaskC", "u64"),
    ("SAiMarkAbsentMask", "u64"), ("gSAindexNbases", "u64"), ("gSAsparseD", "u64"), ("gChrBinNbits", "u64"),
    ("nChrReal", "u64"), ("sjGstart", "u64"), ("sjdbN", "u64"), ("sjdbOverhang", "u64"), ("sjdbLength", "u64"),
    ("winBinNbits", "u64"), ("winBinChrNbits", "u64"), ("winBinN", "u64"), ("winAnchorDistNbins", "u64"),
    ("winFlankNbins", "u64"),
    ("sjNovelStart", "const u64*"), ("sjNovelEnd", "const u64*"), ("sjNovelN", "u64"),
    ("snpLoci", "const u64*"), ("snpNt", "const u8*"), ("snpN", "u64"),  # --varVCFfile
    ("insertChrFirst", "u64"),  # the first chromosome added at the mapping step (--genomeFastaFiles)
    # the 2-bit genome (--genomePacked): words, the 64-base blocks with other codes, their runs
    ("packed", "u64"), ("G2b", "const u32*"), ("gExcBits", "const u64*"), ("gExcStart", "const u64*"),
    ("gExcEnd", "const u64*"), ("gExcCode", "const u8*"), ("gExcN", "u64"),
]

PARAM_FIELDS = [
    ("seedSearchStartLmax", "u64"), ("seedSearchStartLmaxOverLread", "double"), ("seedSearchLmax", "u64"),
    ("seedMultimapNmax", "u64"), ("seedPerReadNmax", "u64"), ("seedPerWindowNmax", "u64"), ("seedSplitMin", "u64"),
    ("minLmap", "u64"), ("maxNsplit", "u64"), ("winAnchorMultimapNmax", "u64"),
    ("alignIntronMin", "u64"), ("alignIntronMax", "u64"), ("alignMatesGapMax", "u64"), ("alignSJoverhangMin", "u64"),
    ("alignSJDBoverhangMin", "u64"), ("alignSplicedMateMapLmin", "u64"),
    ("alignSplicedMateMapLminOverLmate", "double"), ("alignSJstitchMismatchNmax", "u64[4]"),
    ("alignWindowsPerReadNmax", "u64"), ("alignTranscriptsPerWindowNmax", "u64"),
    ("alignTranscriptsPerReadNmax", "u64"), ("alignEndsProtrude", "u64"),
    ("outFilterMultimapScoreRange", "i64"), ("outFilterMultimapNmax", "u64"), ("outFilterMismatchNmax", "u64"),
    ("outFilterMismatchNoverLmax", "double"), ("outFilterMismatchNoverReadLmax", "double"),
    ("outFilterScoreMin", "i64"), ("outFilterScoreMinOverLread", "double"), ("outFilterMatchNmin", "u64"),
    ("outFilterMatchNminOverLread", "double"),
    ("scoreGap", "i64"), ("scoreGapNoncan", "i64"), ("scoreGapGCAG", "i64"), ("scoreGapATAC", "i64"),
    ("scoreGenomicLengthLog2scale", "double"), ("scoreDelOpen", "i64"), ("scoreDelBase", "i64"),
    ("scoreInsOpen", "i64"), ("scoreInsBase", "i64"), ("scoreStitchSJshift", "i64"), ("sjdbScore", "i64"),
    ("outSAMmapqUnique", "u64"), ("outSAMattrIHstart", "i64"),
    # derived from the string options (options.derived)
    ("alignEndsExt", "u64"), ("outSAMstrandFieldType", "u64"), ("outFilterIntronMotifsType", "u64"),
    ("outFilterIntronStrandsType", "u64"), ("alignInsertionFlushRight", "u64"), ("alignSoftClipAtReferenceEnds", "u64"),
    ("nAttr", "u64"), ("attr", "u64[16]"), ("outFilterBySJoutStage", "u64"),
    ("outSAMflagOR", "u64"), ("outSAMflagAND", "u64"), ("outSAMtlen", "u64"), ("outSAMnoQS", "u64"),
    ("outSAMmultNmax", "u64"), ("primaryAllBest", "u64"), ("outMultimapperRandom", "u64"), ("outSAMfilter", "u64"),
    # clipping, per mate (options.clip_params); clip3pAdapter: the adapters' codes, mate m at byte m * 256
    ("clip5pNbases", "u64[2]"), ("clip3pNbases", "u64[2]"), ("clip3pAfterAdapterNbases", "u64[2]"),
    ("clip3pAdapterLen", "u64[2]"), ("clip3pAdapter", "u64[64]"), ("clip3pAdapterMMp0", "double"),
    ("clip3pAdapterMMp1", "double"),
    # chimeric detection
    ("chimSegmentMin", "u64"), ("chimScoreMin", "i64"), ("chimScoreDropMax", "i64"), ("chimScoreSeparation", "i64"),
    ("chimScoreJunctionNonGTAG", "i64"), ("chimMainSegmentMultNmax", "u64"), ("chimJunctionOverhangMin", "u64"),
    ("chimSegmentReadGapMax", "u64"), ("chimFilterGenomicN", "u64"), ("chimOutBamHardClip", "u64"),
    ("chimMultimapNmax", "u64"), ("chimMultimapScoreRange", "u64"), ("chimNonchimScoreDropMin", "u64"),
    ("peOverlapNbasesMin", "u64"), ("peOverlapMMp", "double"),
]


def _struct(name: str, fields) -> str:
    lines = []
    for f, t in fields:
        if t.endswith("]"):
            base, n = t[:-1].split("[")
            lines.append(f"    {base} {f}[{n}];")
        else:
            lines.append(f"    {t} {f};")
    return f"struct {name} {{\n" + "\n".join(lines) + "\n};\n"


def _dtype(fields) -> np.dtype:
    out = []
    for f, t in fields:
        if t.endswith("]"):
            out.append((f, "<u8", (int(t[:-1].split("[")[1]),)))
        elif t == "double":
            out.append((f, "<f8"))
        elif t == "i64":
            out.append((f, "<i8"))
        else:
            out.append((f, "<u8"))
    return np.dtype(out)


def source() -> str:
    pkg = resources.files("custar") / "kernels"
    text = "\n".join((pkg / s).read_text() for s in SOURCES)
    structs = _struct("GenomeDev", GENOME_FIELDS) + _struct("ParamsDev", PARAM_FIELDS)
    return text.replace("CUSTAR_STRUCTS", structs)


@cache
def module():
    import cupy as cp

    return cp.RawModule(code=source(), options=("-std=c++17", "--fmad=false"), name_expressions=None)


class _Kernel:
    """A kernel of the module. A launch can fail for want of memory when CUDA must grow the local memory it reserves
    for the kernel (for every thread the GPU holds) while CuPy's pool keeps freed blocks: the pool's free blocks are
    then given back and the launch tried again."""

    def __init__(self, f):
        self.f = f

    def __getattr__(self, name):
        return getattr(self.f, name)

    def __call__(self, *args, **kw):
        import cupy as cp
        from cupy_backends.cuda.api import driver

        try:
            return self.f(*args, **kw)
        except driver.CUDADriverError as e:
            if "OUT_OF_MEMORY" not in str(e):
                raise
            cp.get_default_memory_pool().free_all_blocks()
            return self.f(*args, **kw)


@cache
def kernel(name: str):
    return _Kernel(module().get_function(name))


def _set_const(name: str, rec: np.ndarray) -> None:
    import cupy as cp

    ptr = module().get_global(name)
    buf = cp.ndarray((rec.nbytes,), dtype=cp.uint8, memptr=ptr)
    buf.set(rec.view(np.uint8))


def set_genome(g, win: dict, novel=None) -> None:
    """Fill the constant GenomeDev from a loaded custar.genome.Genome and its window sizes."""
    gsb = g.GstrandBit
    sai_n = gsb + 1
    sai_absent = gsb + 2
    vals = dict(
        G=0 if g.packed else g.G.data.ptr + 200,
        packed=int(g.packed),
        G2b=g.Gp["words"].data.ptr if g.packed else 0,
        gExcBits=g.Gp["bits"].data.ptr if g.packed else 0,
        gExcStart=g.Gp["rs"].data.ptr if g.packed else 0,
        gExcEnd=g.Gp["re"].data.ptr if g.packed else 0,
        gExcCode=g.Gp["rc"].data.ptr if g.packed else 0,
        gExcN=int(g.Gp["rs"].size) if g.packed else 0,
        SA=g.SA.data.ptr,
        SAi=g.SAi.data.ptr,
        SAiStart=g.SAiStart.data.ptr,
        chrStart=g.d_chr_start.data.ptr,
        chrBin=g.chrBin.data.ptr,
        chrLength=g.d_chr_length.data.ptr,
        sjdbStart=g.d_sjdb["start"].data.ptr,
        sjdbEnd=g.d_sjdb["end"].data.ptr,
        sjDstart=g.d_sjdb["D"].data.ptr,
        sjAstart=g.d_sjdb["A"].data.ptr,
        sjdbMotif=g.d_sjdb["motif"].data.ptr,
        sjdbShiftLeft=g.d_sjdb["shiftL"].data.ptr,
        sjdbShiftRight=g.d_sjdb["shiftR"].data.ptr,
        sjdbStrand=g.d_sjdb["strand"].data.ptr,
        nGenome=g.nGenome,
        nSA=g.nSA,
        GstrandBit=gsb,
        GstrandMask=~(1 << gsb) & 0xFFFFFFFFFFFFFFFF,
        saWordLength=gsb + 1,
        saiWordLength=gsb + 3,
        SAiMarkNmaskC=1 << sai_n,
        SAiMarkNmask=~(1 << sai_n) & 0xFFFFFFFFFFFFFFFF,
        SAiMarkAbsentMaskC=1 << sai_absent,
        SAiMarkAbsentMask=~(1 << sai_absent) & 0xFFFFFFFFFFFFFFFF,
        gSAindexNbases=g.gSAindexNbases,
        gSAsparseD=g.gSAsparseD,
        gChrBinNbits=g.gChrBinNbits,
        nChrReal=g.nChrReal,
        insertChrFirst=getattr(g, "insert_chr_first", g.nChrReal),
        sjGstart=g.sjGstart,
        sjdbN=g.sjdbN,
        sjdbOverhang=g.sjdbOverhang,
        sjdbLength=g.sjdbLength,
        snpLoci=g.snp[0].data.ptr if getattr(g, "snp", None) is not None else 0,
        snpNt=g.snp[1].data.ptr if getattr(g, "snp", None) is not None else 0,
        snpN=int(g.snp[0].size) if getattr(g, "snp", None) is not None else 0,
        sjNovelStart=novel[0].data.ptr if novel is not None else 0,
        sjNovelEnd=novel[1].data.ptr if novel is not None else 0,
        sjNovelN=int(novel[0].size) if novel is not None else 0,
        **win,
    )
    rec = np.zeros(1, dtype=_dtype(GENOME_FIELDS))
    for f, _ in GENOME_FIELDS:
        rec[f] = vals[f]
    _set_const("gen", rec)


def set_params(opt, stage: int = 0) -> None:
    """Fill the constant ParamsDev from StarOptions; stage: outFilterBySJoutStage."""
    from .options import clip_params, derived

    d = derived(opt) | clip_params(opt)
    d["outFilterBySJoutStage"] = stage
    rec = np.zeros(1, dtype=_dtype(PARAM_FIELDS))
    for f, t in PARAM_FIELDS:
        v = d[f] if f in d else getattr(opt, f)
        if t.endswith("]"):
            n = int(t[:-1].split("[")[1])
            v = list(v) + [0] * (n - len(v))
            rec[f] = np.array([int(x) & 0xFFFFFFFFFFFFFFFF for x in v], dtype=np.uint64)
        else:
            rec[f] = v
    _set_const("par", rec)
