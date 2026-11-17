// Dump hooks compiled into the oracle build of STAR (tests/oracle/build.sh).
// Each hook appends tab-separated lines to a file under $CUSTAR_DUMP, one file per stage.
// Run the oracle with --runThreadN 1 so that the reads come in input order.
#ifndef CUSTAR_ORACLE_DUMP
#define CUSTAR_ORACLE_DUMP
#include <cstdio>
#include <cstdlib>
#include <string>

static FILE* custar_dump_file(const char* stage) {
    static FILE* files[8] = {0};
    static const char* names[8] = {"seeds", "windows", "wtr", "final", "", "", "", ""};
    const char* dir = getenv("CUSTAR_DUMP");
    if (dir == NULL) return NULL;
    for (int i = 0; i < 8; i++) {
        if (names[i][0] && std::string(names[i]) == stage) {
            if (files[i] == NULL) {
                std::string p = std::string(dir) + "/" + stage + ".tsv";
                files[i] = fopen(p.c_str(), "w");
                setvbuf(files[i], NULL, _IOFBF, 1 << 22);
            }
            return files[i];
        }
    }
    return NULL;
}

// One transcript: the fields custar keeps, in a fixed order
static void custar_dump_tr(FILE* f, const Transcript& t) {
    fprintf(f, "%llu\t%llu\t%llu\t%d\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%d", (unsigned long long)t.Chr,
            (unsigned long long)t.Str, (unsigned long long)t.roStr, (int)t.maxScore, (unsigned long long)t.nMatch,
            (unsigned long long)t.nMM, (unsigned long long)t.rStart, (unsigned long long)t.rLength,
            (unsigned long long)t.gStart, (unsigned long long)t.gLength, (unsigned long long)t.nGap,
            (unsigned long long)t.nExons, (int)t.primaryFlag);
    fprintf(f, "\t%llu,%llu,%llu,%llu,%llu,%llu,%llu", (unsigned long long)t.lGap, (unsigned long long)t.nDel,
            (unsigned long long)t.lDel, (unsigned long long)t.nIns, (unsigned long long)t.lIns,
            (unsigned long long)t.nUnique, (unsigned long long)t.nAnchor);
    fprintf(f, "\t%d\t%llu\t%u", t.iFrag, (unsigned long long)t.mappedLength, (unsigned)t.sjMotifStrand);
    for (uint i = 0; i < t.nExons; i++) {
        fprintf(f, "\t%llu:%llu:%llu:%llu:%lld", (unsigned long long)t.exons[i][EX_R],
                (unsigned long long)t.exons[i][EX_G], (unsigned long long)t.exons[i][EX_L],
                (unsigned long long)t.exons[i][EX_iFrag], (long long)(int64_t)t.exons[i][EX_sjA]);
        if (i + 1 < t.nExons)
            fprintf(f, ":%d:%u:%u:%llu:%llu", t.canonSJ[i], (unsigned)t.sjAnnot[i], (unsigned)t.sjStr[i],
                    (unsigned long long)t.shiftSJ[i][0], (unsigned long long)t.shiftSJ[i][1]);
    }
    fputc('\n', f);
}
#endif
