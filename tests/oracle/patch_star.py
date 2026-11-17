"""Insert the dump hooks of oracle_dump.h into a copy of the STAR source (tests/oracle/build.sh).

Each hook is placed after or before an anchor line of STAR 2.7.2a; the script fails if an anchor is missing.
"""

import sys
from pathlib import Path

SEEDS = r"""
    {FILE* cf=custar_dump_file("seeds"); if (cf) {
        fprintf(cf, "R\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\n", (unsigned long long)iReadAll,
            (unsigned long long)Nsplit, (unsigned long long)nA, (unsigned long long)nP,
            (unsigned long long)multNmin, (unsigned long long)multNminL, (unsigned long long)uniqLmax,
            (unsigned long long)Lread);
        for (uint ii=0; ii<nP; ii++) fprintf(cf, "P\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\n",
            (unsigned long long)iReadAll, (unsigned long long)ii, (unsigned long long)PC[ii][PC_rStart],
            (unsigned long long)PC[ii][PC_Length], (unsigned long long)PC[ii][PC_Dir],
            (unsigned long long)PC[ii][PC_Nrep], (unsigned long long)PC[ii][PC_SAstart],
            (unsigned long long)PC[ii][PC_SAend], (unsigned long long)PC[ii][PC_iFrag]);
    }};
"""

WINDOWS = r"""
    {FILE* cf=custar_dump_file("windows"); if (cf) {
        fprintf(cf, "R\t%llu\t%llu\t%llu\n", (unsigned long long)iReadAll, (unsigned long long)nW,
            (unsigned long long)mapMarker);
        for (uint iW=0; iW<nW; iW++) {
            fprintf(cf, "W\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%lld\n", (unsigned long long)iReadAll,
                (unsigned long long)iW, (unsigned long long)WC[iW][WC_Str], (unsigned long long)WC[iW][WC_Chr],
                (unsigned long long)WC[iW][WC_gStart], (unsigned long long)WC[iW][WC_gEnd],
                (unsigned long long)nWA[iW], (long long)(int64_t)WlastAnchor[iW]);
            for (uint iA=0; iA<nWA[iW]; iA++) fprintf(cf, "A\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%lld\n",
                (unsigned long long)iReadAll, (unsigned long long)iW, (unsigned long long)iA,
                (unsigned long long)WA[iW][iA][WA_rStart], (unsigned long long)WA[iW][iA][WA_Length],
                (unsigned long long)WA[iW][iA][WA_gStart], (unsigned long long)WA[iW][iA][WA_Nrep],
                (unsigned long long)WA[iW][iA][WA_Anchor], (unsigned long long)WA[iW][iA][WA_iFrag],
                (long long)(int64_t)WA[iW][iA][WA_sjA]);
        };
    }};
"""

WTR = r"""
    {FILE* cf=custar_dump_file("wtr"); if (cf) {
        for (uint iW=0; iW<iW1; iW++) for (uint iTr=0; iTr<nWinTr[iW]; iTr++) {
            fprintf(cf, "T\t%llu\t%llu\t%llu\t", (unsigned long long)iReadAll, (unsigned long long)iW,
                (unsigned long long)iTr);
            custar_dump_tr(cf, *trAll[iW][iTr]);
        };
    }};
"""

FINAL = r"""
    {FILE* cf=custar_dump_file("final"); if (cf) {
        fprintf(cf, "R\t%llu\t%d\t%llu\t%llu\t%llu\t%d\t%llu\n", (unsigned long long)iReadAll, unmapType,
            (unsigned long long)nTr, (unsigned long long)nW, (unsigned long long)mapMarker, (int)maxScore,
            (unsigned long long)outFilterMismatchNmaxTotal);
        fprintf(cf, "B\t%llu\t", (unsigned long long)iReadAll); custar_dump_tr(cf, *trBest);
        if (nW>0 && nTr<=P.outFilterMultimapNmax) for (uint iTr=0; iTr<nTr; iTr++) {
            fprintf(cf, "M\t%llu\t%llu\t", (unsigned long long)iReadAll, (unsigned long long)iTr);
            custar_dump_tr(cf, *trMult[iTr]);
        };
    }};
"""

# (file, anchor, code, where): the code goes before or after the first line holding the anchor
HOOKS = [
    ("ReadAlign_mapOneRead.cpp", "if (Lread<P.outFilterMatchNmin) {//read is too short", SEEDS, "before"),
    ("ReadAlign_stitchPieces.cpp", "trBest =trInit; //initialize next/best", WINDOWS, "before"),
    ("ReadAlign_stitchPieces.cpp", "nW=iW1;//only count windows that had alignments", WTR, "before"),
    ("ReadAlign_oneRead.cpp", "mappedFilter();", FINAL, "after"),
]


def main(src: Path) -> None:
    for name in {h[0] for h in HOOKS}:
        path = src / name
        text = path.read_text()
        if "oracle_dump.h" in text:
            continue
        lines = text.splitlines(keepends=True)
        # after the last #include
        last_inc = max(i for i, line in enumerate(lines) if line.startswith("#include"))
        lines.insert(last_inc + 1, '#include "oracle_dump.h"\n')
        for fname, anchor, code, where in HOOKS:
            if fname != name:
                continue
            idx = next((i for i, line in enumerate(lines) if anchor in line), None)
            if idx is None:
                sys.exit(f"anchor not found in {name}: {anchor}")
            lines.insert(idx if where == "before" else idx + 1, code)
        path.write_text("".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
