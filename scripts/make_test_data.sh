#!/usr/bin/env bash
# Test data in tests/data: mouse chr19 (GRCm39) with its genes, STAR indexes (dense and sparse), reads, and the
# outputs of STAR 2.7.2a and of the stage oracle on them.
#   REFDATA: a Cell Ranger GRCm39 reference (fasta/genome.fa, genes/genes.gtf.gz)
#   GEX_R2:  a 10x GEX R2 FASTQ (mouse); the first reads go to the test set
#   GEX_R1:  its R1 (barcodes); WL: the 10x 3M-february-2018 whitelist (gzipped)
#   STAR_NEW: STAR 2.7.11b (the CB / UB tags of STARsolo, which 2.7.2a does not write)
#   CUBAM:    a cubam with cuDF (cellsnp-lite's counts on the GPU), for the --soloSNPsites references
# Needs scripts/build_star.sh and tests/oracle/build.sh first.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAR=$ROOT/.ref/STAR/source/STAR
ORACLE=$ROOT/.ref/STAR-oracle/source/STAR
STAR_NEW=${STAR_NEW:-$ROOT/.ref/STAR-master/bin/Linux_x86_64_static/STAR}
CUBAM=${CUBAM:-$ROOT/../cubam/.venv/bin/cubam}
D=${D:-$ROOT/tests/data}  # (another directory, to build a new set beside the one the tests use)
mkdir -p "$D"
cd "$D"
# options of whole-run tests (ENCODE-like; output flags and limits)
echo '--outFilterMultimapNmax 20 --alignSJoverhangMin 8 --alignSJDBoverhangMin 1 --outFilterMismatchNmax 999 --outFilterMismatchNoverReadLmax 0.04 --alignIntronMin 20 --alignIntronMax 1000000 --alignMatesGapMax 1000000 --outSAMattributes NH HI AS nM NM MD jM jI MC ch --outSAMstrandField intronMotif --outSAMattrRGline ID:grp1 SM:s1 --alignEndsType EndToEnd' > encode_opts.txt
echo '--outSAMflagOR 1024 --outSAMflagAND 3839 --outSAMtlen 2 --outSAMmode NoQS --outSAMmultNmax 2 --outSAMprimaryFlag AllBestScore --readMapNumber 12000 --quantMode TranscriptomeSAM GeneCounts' > misc_opts.txt
# the genome, indexes, reads and the oracle (done once: prep.done; delete it to build them again)
if [ ! -f prep.done ]; then
: "${REFDATA:?set REFDATA to a Cell Ranger GRCm39 reference}" "${GEX_R2:?set GEX_R2 to a 10x GEX R2 FASTQ}"
: "${WL:?set WL to the 10x 3M-february-2018 whitelist}"
GEX_R1=${GEX_R1:-${GEX_R2/_R2_/_R1_}}
awk '/^>/{p=($1==">chr19")} p' "$REFDATA/fasta/genome.fa" > chr19.fa
zcat -f "$REFDATA"/genes/genes.gtf* | awk '$1=="chr19"' > chr19.gtf
for v in dense:1 sparse2:2; do
    name=${v%%:*}; d=${v##*:}
    mkdir -p star_chr19_$name
    "$STAR" --runMode genomeGenerate --runThreadN "$(nproc)" --genomeDir star_chr19_$name --genomeFastaFiles chr19.fa \
        --sjdbGTFfile chr19.gtf --sjdbOverhang 100 --genomeSAindexNbases 11 --genomeSAsparseD $d \
        --outFileNamePrefix star_chr19_$name/ > /dev/null
done
mkdir -p star_chr19_nogtf  # no genes: two-pass inserts every junction
"$STAR" --runMode genomeGenerate --runThreadN "$(nproc)" --genomeDir star_chr19_nogtf --genomeFastaFiles chr19.fa \
    --genomeSAindexNbases 11 --outFileNamePrefix star_chr19_nogtf/ > /dev/null
# single-end: of the first 500000 reads of a 10x GEX R2 file, those STAR maps to chr19 and one in 40 of the others
# (reads of other chromosomes: the unmapped paths, and many windows each, which make most of the alignment time)
{ zcat "$GEX_R2" || true; } | head -n 2000000 > reads_all.fq  # (zcat stopped by head: SIGPIPE under pipefail)
mkdir -p select_se
"$STAR" --runThreadN "$(nproc)" --genomeDir star_chr19_dense --readFilesIn reads_all.fq --outSAMtype SAM \
    --outFileNamePrefix select_se/ > /dev/null
grep -v '^@' select_se/Aligned.out.sam | cut -f1 | sort -u > select_se/mapped.txt
awk -v M=select_se/mapped.txt 'BEGIN{while((getline l<M)>0) k[l]=1} NR%4==1{split(substr($1,2),a," "); n++;
    keep=(a[1] in k) || n%40==0} keep' reads_all.fq > reads_se.fq
rm -r reads_all.fq select_se
# pairs simulated from the chr19 transcripts
(cd "$ROOT" && uv run python tests/simulate_pe.py "$D/chr19.fa" "$D/chr19.gtf" 20000 "$D/pe")
# the oracle, one thread (input order), dense index
mkdir -p oracle_se_dense oracle_pe_dense
(cd oracle_se_dense && CUSTAR_DUMP=$PWD "$ORACLE" --runThreadN 1 --genomeDir ../star_chr19_dense \
    --readFilesIn ../reads_se.fq --outSAMtype BAM Unsorted --outFileNamePrefix ./ > /dev/null)
(cd oracle_pe_dense && CUSTAR_DUMP=$PWD "$ORACLE" --runThreadN 1 --genomeDir ../star_chr19_dense \
    --readFilesIn ../pe_1.fq ../pe_2.fq --outSAMtype BAM Unsorted --outFileNamePrefix ./ > /dev/null)
# plain STAR on the sparse index
mkdir -p star_sparse_se star_sparse_pe
"$STAR" --runThreadN 1 --genomeDir star_chr19_sparse2 --readFilesIn reads_se.fq --outSAMtype BAM Unsorted \
    --outFileNamePrefix star_sparse_se/ > /dev/null
"$STAR" --runThreadN 1 --genomeDir star_chr19_sparse2 --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted \
    --outFileNamePrefix star_sparse_pe/ > /dev/null
# the barcode reads of the same reads (R1) and the whitelist, for STARsolo
zcat "$WL" > wl_3M.txt
{ zcat "$GEX_R1" || true; } | head -n 4000000 | awk -v F=reads_se.fq 'BEGIN{while((getline l<F)>0){n++; if(n%4==1){split(l,a," ");
    k[a[1]]=1}}} NR%4==1{split($0,b," "); keep=(b[1] in k)} keep' > reads_bc.fq
# pairs with 30% fusions (chimeric detection)
(cd "$ROOT" && uv run python tests/simulate_pe.py "$D/chr19.fa" "$D/chr19.gtf" 12000 "$D/pechim" 100 7 0.3)
# the reads split in two files (comma-separated --readFilesIn)
h=$(( $(wc -l < reads_se.fq) / 8 * 4 ))
head -n $h reads_se.fq > se_a.fq; tail -n +$((h + 1)) reads_se.fq > se_b.fq
h=$(( $(wc -l < pe_1.fq) / 8 * 4 ))
for m in 1 2; do head -n $h pe_$m.fq > pe_a_$m.fq; tail -n +$((h + 1)) pe_$m.fq > pe_b_$m.fq; done
touch prep.done
fi
# STAR on each case of tests/test_outputs.py, one thread (input order) unless the BAM is sorted
# (JOBS runs at a time, nproc by default; a run with its Log.final.out is done; "wait" before what reads their output)
JOBS=${JOBS:-$(nproc)}
run() {
    local out=$1; shift
    [ -f "$out/Log.final.out" ] && return 0
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
    rm -rf "$out/_STARtmp"; mkdir -p "$out"
    "${BIN:-$STAR}" "$@" --outFileNamePrefix "$out/" > /dev/null &
    PIDS+=($!)
}
PIDS=()
waitall() { local p; for p in "${PIDS[@]}"; do wait "$p"; done; PIDS=(); }  # (a failed run stops the script)
run_new() {  # STAR 2.7.11b, on its own index (built when a run needs it, deleted at the end)
    [ -f "$1/Log.final.out" ] && return 0
    if [ ! -f star2711b_chr19/SA ]; then
        mkdir -p star2711b_chr19
        "$STAR_NEW" --runMode genomeGenerate --runThreadN "$(nproc)" --genomeDir star2711b_chr19 --genomeFastaFiles chr19.fa \
            --sjdbGTFfile chr19.gtf --sjdbOverhang 100 --genomeSAindexNbases 11 --outFileNamePrefix star2711b_chr19/ > /dev/null
    fi
    BIN=$STAR_NEW run "$@"
}
run star_2pass_nogtf_pe --runThreadN 1 --genomeDir star_chr19_nogtf --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted SortedByCoordinate --twopassMode Basic --sjdbInsertSave All
run star_2pass_nogtf_se --runThreadN 1 --genomeDir star_chr19_nogtf --readFilesIn reads_se.fq --outSAMtype BAM Unsorted SortedByCoordinate --twopassMode Basic --sjdbInsertSave All
run star_2pass_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted SortedByCoordinate --twopassMode Basic --sjdbInsertSave All
run star_2pass_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted SortedByCoordinate --twopassMode Basic --sjdbInsertSave All
run star_bysj_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted SortedByCoordinate --outFilterType BySJout --quantMode GeneCounts --outSAMunmapped Within
run star_bysj_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted SortedByCoordinate --outFilterType BySJout --quantMode GeneCounts --outSAMunmapped Within
run star_encode_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted $(cat encode_opts.txt)
run star_encode_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted $(cat encode_opts.txt)
run star_fastx_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype None --outReadsUnmapped Fastx --outFilterType BySJout
run star_fastx_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype None --outReadsUnmapped Fastx
run star_fastx_solo --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq reads_bc.fq --outSAMtype None --outReadsUnmapped Fastx --soloType Droplet --soloCBwhitelist wl_3M.txt --soloUMIlen 12
run star_misc_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted SortedByCoordinate $(cat misc_opts.txt)
run star_misc_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted SortedByCoordinate $(cat misc_opts.txt)
run star_multi_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_a_1.fq,pe_b_1.fq pe_a_2.fq,pe_b_2.fq --outSAMtype BAM Unsorted SortedByCoordinate --outSAMattrRGline ID:lane1 SM:s , ID:lane2 SM:s --outFilterType BySJout --quantMode TranscriptomeSAM --outSAMunmapped Within
run star_multi_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn se_a.fq,se_b.fq --outSAMtype BAM Unsorted SortedByCoordinate --outSAMattrRGline ID:lane1 SM:s , ID:lane2 SM:s --outFilterType BySJout --quantMode TranscriptomeSAM --outSAMunmapped Within
run star_solo_Gene --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq reads_bc.fq --outSAMtype BAM Unsorted --soloType Droplet --soloCBwhitelist wl_3M.txt --soloUMIlen 12 --soloFeatures Gene
run star_solo_Gene_SJ --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq reads_bc.fq --outSAMtype BAM Unsorted --soloType Droplet --soloCBwhitelist wl_3M.txt --soloUMIlen 12 --soloFeatures Gene SJ
run star_sorted_pe --runThreadN 4 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM SortedByCoordinate
run star_sorted_se --runThreadN 4 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM SortedByCoordinate
run star_trsam_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype None --quantMode TranscriptomeSAM GeneCounts
run star_trsam_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype None --quantMode TranscriptomeSAM GeneCounts
run star_unm_WithinKeepPairs_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted SortedByCoordinate --outSAMunmapped Within KeepPairs
run star_unm_Within_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted SortedByCoordinate --outSAMunmapped Within
run star_unm_Within_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted SortedByCoordinate --outSAMunmapped Within
# SAM output
run star_sam_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype SAM --outSAMunmapped Within --outFilterType BySJout
run star_sam_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype SAM --outSAMunmapped Within --outFilterType BySJout
run star_sam_encode_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype SAM $(cat encode_opts.txt)
run star_sam_misc_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype SAM $(sed 's/TranscriptomeSAM//' misc_opts.txt) --outSAMunmapped Within KeepPairs
run star_sam_misc_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype SAM $(sed 's/TranscriptomeSAM//' misc_opts.txt) --outSAMunmapped Within
# --outSAMreadID Number
for c in se pe; do
    run star_readid_$c --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn $([ $c = se ] && echo reads_se.fq || echo pe_1.fq pe_2.fq) --outSAMtype BAM Unsorted --outSAMreadID Number --outSAMunmapped Within --outFilterType BySJout --outReadsUnmapped Fastx --quantMode TranscriptomeSAM
done
# clipping (5', 3', adapters), per mate for pairs
COM="--outSAMtype BAM Unsorted --outSAMunmapped Within --outSAMattributes All --quantMode TranscriptomeSAM GeneCounts"
run star_clip_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq $COM --clip5pNbases 3 --clip3pNbases 5 --clip3pAdapterSeq AAAAAAAAAAAA --clip3pAdapterMMp 0.1 --clip3pAfterAdapterNbases 2
run star_clip_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq $COM --clip5pNbases 2 4 --clip3pNbases 0 3 --clip3pAdapterSeq AGATCGGAAGAGC CTGTCTCTTATACAC --clip3pAdapterMMp 0.1 0.2 --clip3pAfterAdapterNbases 1
# --outMultimapperOrder Random (one generator for the shuffles and the transcriptome primaries)
X="--outSAMtype BAM Unsorted --outMultimapperOrder Random --runRNGseed 777 --quantMode TranscriptomeSAM --outSAMunmapped Within --outFilterType BySJout"
run star_random_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq $X
run star_random_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq $X
run star_random_nmax_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted --outMultimapperOrder Random --outSAMmultNmax 2 --outSAMprimaryFlag AllBestScore
# chimeric detection (chimericDetectionOld), Chimeric.out.junction
C="--outSAMtype BAM Unsorted --chimSegmentMin 12 --chimJunctionOverhangMin 12 --chimScoreJunctionNonGTAG -4 --alignSJstitchMismatchNmax 5 -1 5 5 --chimSegmentReadGapMax 3"
run star_chim_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq $C
run star_chim_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq $C --outSAMattrRGline ID:grp1 SM:s
run star_chim_pechim --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pechim_1.fq pechim_2.fq $C --outSAMattrRGline ID:grp1 SM:s
run star_chim_fmt1 --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype None --chimSegmentMin 15 --chimOutJunctionFormat 1 --outFilterType BySJout
# chimeric alignments within the BAM files (Arriba's options)
C="--chimSegmentMin 10 --chimJunctionOverhangMin 10 --chimScoreMin 1 --chimScoreDropMax 30 --chimScoreJunctionNonGTAG 0 --chimScoreSeparation 1 --alignSJstitchMismatchNmax 5 -1 5 5 --chimSegmentReadGapMax 3"
run star_chimbam_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted SortedByCoordinate --outSAMunmapped Within --chimOutType WithinBAM SoftClip $C --quantMode GeneCounts
run star_chimbam_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pechim_1.fq pechim_2.fq --outSAMtype BAM Unsorted SortedByCoordinate --outSAMunmapped Within --chimOutType WithinBAM HardClip Junctions $C --outSAMattributes NH HI AS nM ch --quantMode GeneCounts
# Chimeric.out.sam (SeparateSAMold)
C="--chimSegmentMin 12 --chimJunctionOverhangMin 12 --chimScoreJunctionNonGTAG -4 --alignSJstitchMismatchNmax 5 -1 5 5 --chimSegmentReadGapMax 3"
run star_chimsam_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype None --chimOutType SeparateSAMold Junctions $C --outSAMattributes All
run star_chimsam_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pechim_1.fq pechim_2.fq --outSAMtype None --chimOutType SeparateSAMold $C --outSAMattributes All --outSAMattrRGline ID:g SM:s
# chimericDetectionMult (STAR-Fusion's options, without --peOverlapNbasesMin)
F="--chimSegmentMin 12 --chimJunctionOverhangMin 8 --chimOutJunctionFormat 1 --alignSJDBoverhangMin 10 --alignMatesGapMax 100000 --alignIntronMax 100000 --alignSJstitchMismatchNmax 5 -1 5 5 --chimMultimapScoreRange 3 --chimScoreJunctionNonGTAG -4 --chimMultimapNmax 20 --chimNonchimScoreDropMin 10 --alignInsertionFlush Right --alignSplicedMateMapLminOverLmate 0 --alignSplicedMateMapLmin 30"
run star_chimmult_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted $F
run star_chimmult_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pechim_1.fq pechim_2.fq --outSAMtype BAM Unsorted $F --outSAMattrRGline ID:GRPundef
# overlapping mates merged (--peOverlapNbasesMin): alone, with STAR-Fusion's options, and with WithinBAM
for c in pe pechim; do
    run star_peov_$c --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn ${c}_1.fq ${c}_2.fq --outSAMtype BAM Unsorted --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --outSAMunmapped Within --outSAMattributes All
done
run star_fusion_pechim --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pechim_1.fq pechim_2.fq --outSAMtype BAM Unsorted $F --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --outSAMattrRGline ID:GRPundef
run star_peovbam_pechim --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pechim_1.fq pechim_2.fq --outSAMtype BAM Unsorted SortedByCoordinate --chimOutType WithinBAM SoftClip --chimSegmentMin 10 --chimJunctionOverhangMin 10 --chimScoreMin 1 --chimScoreDropMax 30 --chimScoreJunctionNonGTAG 0 --chimScoreSeparation 1 --alignSJstitchMismatchNmax 5 -1 5 5 --chimSegmentReadGapMax 3 --peOverlapNbasesMin 10
# STARsolo features: all three (BySJout, as star2711b_cbub_all), GeneFull alone (unstranded), SJ alone with BySJout
SOLO="--outSAMtype None --soloType Droplet --soloCBwhitelist wl_3M.txt --soloUMIlen 12"
run star_solo_all --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq reads_bc.fq $SOLO --soloFeatures Gene SJ GeneFull --soloUMIdedup 1MM_All 1MM_Directional --outFilterType BySJout
run star_solo_gf --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq reads_bc.fq $SOLO --soloFeatures GeneFull --soloStrand Unstranded
run star_solo_sj --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq reads_bc.fq $SOLO --soloFeatures SJ --outFilterType BySJout
# --readFilesPrefix, --outQSconversionAdd
run star_qs_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesPrefix ./ --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted --outQSconversionAdd -10 --outSAMunmapped Within --outReadsUnmapped Fastx --quantMode TranscriptomeSAM
# annotations inserted at the mapping step
waitall
head -3000 star_2pass_se/_STARpass1/SJ.out.tab | awk '{print $1"\t"$2"\t"$3"\t"$4}' > sj_extra.tab
run star_gtfmap_se --runThreadN 1 --genomeDir star_chr19_nogtf --readFilesIn reads_se.fq --outSAMtype BAM Unsorted --sjdbGTFfile chr19.gtf --quantMode GeneCounts TranscriptomeSAM
run star_gtfmap_pe --runThreadN 1 --genomeDir star_chr19_nogtf --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted --sjdbGTFfile chr19.gtf --sjdbOverhang 99 --quantMode GeneCounts TranscriptomeSAM
run star_sjfile_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted --sjdbFileChrStartEnd sj_extra.tab
run star_gtf2pass_pe --runThreadN 1 --genomeDir star_chr19_nogtf --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted --sjdbGTFfile chr19.gtf --twopassMode Basic --quantMode GeneCounts
# STARsolo without a whitelist
run star_solo_nowl --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq reads_bc.fq --outSAMtype None --soloType Droplet --soloCBwhitelist None --soloUMIlen 12 --soloFeatures Gene SJ GeneFull
run star_solo_nowl2 --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq reads_bc.fq --outSAMtype None --soloType Droplet --soloCBwhitelist None --soloUMIlen 12 --soloFeatures GeneFull SJ
# SAM input: STAR's own records (with their attributes) mapped again
waitall
samtools view -h star_unm_Within_pe/Aligned.out.bam > in_pe.sam
samtools view -h star_unm_Within_se/Aligned.out.bam > in_se.sam
run star_samin_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn in_se.sam --readFilesType SAM SE --outSAMtype BAM Unsorted --outSAMunmapped Within --outReadsUnmapped Fastx --quantMode TranscriptomeSAM
run star_samin_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn in_pe.sam --readFilesType SAM PE --outSAMtype SAM --outSAMunmapped Within --outFilterType BySJout
# signal output (signalFromBAM), after mapping and from a BAM file
run star_wig_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM SortedByCoordinate --outWigType bedGraph
run star_wig_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM SortedByCoordinate --outWigType wiggle read1_5p --outWigStrand Unstranded --outWigNorm None
waitall
mkdir -p star_wigbam
"$STAR" --runMode inputAlignmentsFromBAM --inputBAMfile star_sorted_pe/Aligned.sortedByCoord.out.bam --outWigType bedGraph read2 --outWigNorm None --outWigReferencesPrefix chr1 --outFileNamePrefix star_wigbam/ > /dev/null
# variants (--varVCFfile) and WASP: VCFs at positions the reads cover
(cd "$ROOT" && uv run python tests/make_vcf.py "$D/chr19.fa" "$D/star_unm_Within_pe/Aligned.out.bam" "$D/chr19_pe.vcf" 4000 3)
(cd "$ROOT" && uv run python tests/make_vcf.py "$D/chr19.fa" "$D/star_unm_Within_se/Aligned.out.bam" "$D/chr19_se.vcf" 4000 5 30 2)
(cd "$ROOT" && uv run python tests/make_vcf.py "$D/chr19.fa" "$D/star_chimbam_pe/Aligned.out.bam" "$D/chr19_pechim.vcf" 3000 9)
run star_wasp_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted SortedByCoordinate --varVCFfile chr19_se.vcf --waspOutputMode SAMtag --outSAMattributes NH HI AS nM vA vG --quantMode TranscriptomeSAM
run star_wasp_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted --varVCFfile chr19_pe.vcf --waspOutputMode SAMtag --outSAMattributes NH HI AS nM NM vA vG vW --outSAMunmapped Within
run star_var_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted --varVCFfile chr19_pe.vcf --outSAMattributes NH HI vG vA --peOverlapNbasesMin 10
run star_waspchim_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pechim_1.fq pechim_2.fq --outSAMtype BAM Unsorted --chimOutType WithinBAM SoftClip --chimSegmentMin 10 --chimJunctionOverhangMin 10 --chimScoreMin 1 --chimScoreDropMax 30 --chimScoreJunctionNonGTAG 0 --chimScoreSeparation 1 --alignSJstitchMismatchNmax 5 -1 5 5 --chimSegmentReadGapMax 3 --varVCFfile chr19_pechim.vcf --waspOutputMode SAMtag --outSAMattributes NH HI AS nM vA vG
# duplicates marked in a sorted BAM file of pairs
for m in UniqueIdentical UniqueIdenticalNotMulti; do
    mkdir -p star_dedup_$m
    "$STAR" --runMode inputAlignmentsFromBAM --inputBAMfile star_sorted_pe/Aligned.sortedByCoord.out.bam --bamRemoveDuplicatesType $m --outFileNamePrefix star_dedup_$m/ > /dev/null
done
mkdir -p star_dedup_m2
"$STAR" --runMode inputAlignmentsFromBAM --inputBAMfile star_sorted_pe/Aligned.sortedByCoord.out.bam --bamRemoveDuplicatesType UniqueIdentical --bamRemoveDuplicatesMate2basesN 7 --outFileNamePrefix star_dedup_m2/ > /dev/null
# a genome with consensus variants (genomeGenerate)
awk '!/^#/ && ++n <= 1500' chr19_se.vcf > chr19_consensus.tab
mkdir -p star_chr19_cons
[ -f star_chr19_cons/SA ] || [ -f star_chr19_cons/SA.md5 ] || "$STAR" --runMode genomeGenerate --runThreadN "$(nproc)" --genomeDir star_chr19_cons --genomeFastaFiles chr19.fa --genomeSAindexNbases 11 --genomeConsensusFile chr19_consensus.tab --outFileNamePrefix star_chr19_cons/ > /dev/null
# GTF lift-over with a chain file
(cd "$ROOT" && uv run python tests/make_chain.py "$D/chr19.chain")
mkdir -p star_liftover
"$STAR" --runMode liftOver --genomeChainFiles chr19.chain --sjdbGTFfile chr19.gtf --outFileNamePrefix star_liftover/ > /dev/null
# SAM header options, --outStd and --readNameSeparator (the outputs taken from the standard output)
printf '@CO\tfirst comment\n\n   \n@CO\tsecond comment\n' > hdr_comments.txt
HDR=(--outSAMheaderHD @HD VN:1.6 SO:unsorted --outSAMheaderPG @PG ID:prev PN:aligner
     --outSAMheaderCommentFile hdr_comments.txt --outSAMattrRGline ID:g1 SM:x)
mkdir -p star_hdr_sam star_hdr_sorted star_namesep_pe
"$STAR" --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype SAM "${HDR[@]}" \
    --readNameSeparator : --outStd SAM --outFileNamePrefix star_hdr_sam/ > star_hdr_sam/Aligned.out.sam
"$STAR" --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM SortedByCoordinate \
    "${HDR[@]}" --outStd BAM_SortedByCoordinate --outFileNamePrefix star_hdr_sorted/ \
    > star_hdr_sorted/Aligned.sortedByCoord.out.bam
"$STAR" --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted \
    --readNameSeparator none --outStd BAM_Unsorted --outFileNamePrefix star_namesep_pe/ > star_namesep_pe/Aligned.out.bam
run star_2pass1n_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted --twopassMode Basic --twopass1readsN 20000
# extra sequences added at the mapping step (--genomeFastaFiles, --outSAMfilter)
(cd "$ROOT" && uv run python tests/make_extra_fa.py "$D/chr19.fa" "$D/extra1.fa" "$D/extra2.fa")
X=(--genomeFastaFiles extra1.fa extra2.fa)
run star_addseq_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted SortedByCoordinate "${X[@]}"
run star_addseq_nogtf_pe --runThreadN 1 --genomeDir star_chr19_nogtf --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted SortedByCoordinate "${X[@]}"
run star_addseq_keeponly_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted SortedByCoordinate --outSAMunmapped Within "${X[@]}" --outSAMfilter KeepOnlyAddedReferences
run star_addseq_keepall_pe --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn pe_1.fq pe_2.fq --outSAMtype BAM Unsorted --outSAMunmapped Within KeepPairs --quantMode TranscriptomeSAM GeneCounts "${X[@]}" --outSAMfilter KeepAllAddedReferences
run star_addseq_2pass_se --runThreadN 1 --genomeDir star_chr19_dense --readFilesIn reads_se.fq --outSAMtype BAM Unsorted --twopassMode Basic --sjdbInsertSave All "${X[@]}"
# STARsolo's CB / UB tags (STAR 2.7.11b, its own index), and per-cell allele counts: cellsnp-lite's (cubam) on its
# sorted BAM, at sites with and without the chr prefix, some multi-allelic or indels (skipped)
SOLO11=(--readFilesIn reads_se.fq reads_bc.fq --soloType CB_UMI_Simple --soloCBwhitelist wl_3M.txt --soloUMIlen 12
        --soloUMIdedup 1MM_All --outSAMtype BAM SortedByCoordinate)
CBUB=("${SOLO11[@]}" --outSAMattributes NH HI AS nM CB UB)
run_new star2711b_cbub --runThreadN 4 --genomeDir star2711b_chr19 "${CBUB[@]}"
run_new star2711b_cbub_all --runThreadN 4 --genomeDir star2711b_chr19 "${CBUB[@]}" --soloFeatures Gene SJ GeneFull --outSAMunmapped Within --outFilterType BySJout
run_new star2711b_cbub_gf --runThreadN 4 --genomeDir star2711b_chr19 "${CBUB[@]}" --soloFeatures GeneFull --soloStrand Unstranded
# no whitelist (the barcodes counted in the first feature); multimappers in the counts: all primary records, 2 at most
run_new star2711b_cbub_nowl --runThreadN 4 --genomeDir star2711b_chr19 "${CBUB[@]/wl_3M.txt/None}" --soloFeatures Gene SJ GeneFull
run_new star2711b_cbub_mult --runThreadN 4 --genomeDir star2711b_chr19 "${CBUB[@]}" --outSAMprimaryFlag AllBestScore --outSAMmultNmax 2
# the UB gene of STAR 2.7.11b (every alignment, no transcriptome ban) where 2.7.2a's Gene differs
run_new star2711b_cbub_ts --runThreadN 4 --genomeDir star2711b_chr19 "${CBUB[@]}" --quantMode TranscriptomeSAM
run_new star2711b_cbub_nowl_m1 --runThreadN 4 --genomeDir star2711b_chr19 "${CBUB[@]/wl_3M.txt/None}" --outSAMmultNmax 1
# reads that failed the filter (x:Y: in the name line), one in 5, cDNA and barcode reads alike
for f in reads_se reads_bc; do
    awk 'NR%4==1 && (NR-1)%20==0 {sub(/:N:0:/, ":Y:0:")} {print}' $f.fq > ${f}_qc.fq
done
QC=("${CBUB[@]/reads_se.fq/reads_se_qc.fq}"); QC=("${QC[@]/reads_bc.fq/reads_bc_qc.fq}")
run_new star2711b_cbub_qc --runThreadN 4 --genomeDir star2711b_chr19 "${QC[@]}"
# --outQSconversionAdd: STAR 2.7.11b converts the qualities of the barcode reads too (several 1MM matches)
run_new star2711b_cbub_qs --runThreadN 4 --genomeDir star2711b_chr19 "${CBUB[@]}" --outQSconversionAdd -31
# no read maps (their bases all N): STAR 2.7.11b writes the unmapped records, with their tags
awk 'NR<=80 {if (NR%4==2) {gsub(/./, "N")} print}' reads_se.fq > reads_nomap.fq
head -n 80 reads_bc.fq > reads_nomap_bc.fq
NOMAP=("${CBUB[@]/reads_se.fq/reads_nomap.fq}"); NOMAP=("${NOMAP[@]/reads_bc.fq/reads_nomap_bc.fq}")
run_new star2711b_cbub_nomap --runThreadN 1 --genomeDir star2711b_chr19 "${NOMAP[@]}" --outSAMunmapped Within
waitall
awk -F'\t' -v OFS='\t' '/^#/{print; next} {n++} n%7==0{$1="19"} n%11==0{$5=$5",G"} n%13==0{$5=$5"T"} {print}' \
    chr19_se.vcf > chr19_sites.vcf
samtools view star2711b_cbub/Aligned.sortedByCoord.out.bam | grep -o 'CB:Z:[ACGT]*' | cut -c6- | sort -u | sort -r \
    | awk 'NR%2' > snp_barcodes.txt
printf 'AAAAAAAAAAAAAAAA\nNOTABARCODE\n' >> snp_barcodes.txt
"$CUBAM" cellsnp -s star2711b_cbub/Aligned.sortedByCoord.out.bam -b snp_barcodes.txt -R chr19_sites.vcf \
    -O star2711b_cbub/cellsnp --UMItag UB --cellTAG CB --minCOUNT 2 > /dev/null
"$CUBAM" cellsnp -s star2711b_cbub/Aligned.sortedByCoord.out.bam -b snp_barcodes.txt -R chr19_sites.vcf \
    -O star2711b_cbub/cellsnp_maf --UMItag UB --cellTAG CB --minCOUNT 2 --minMAF 0.05 > /dev/null
"$CUBAM" cellsnp -s star2711b_cbub/Aligned.sortedByCoord.out.bam -b snp_barcodes.txt -R chr19_sites.vcf \
    -O star2711b_cbub/cellsnp_mapq0 --UMItag UB --cellTAG CB --minCOUNT 2 --minMAPQ 0 > /dev/null
"$CUBAM" cellsnp -s star2711b_cbub_mult/Aligned.sortedByCoord.out.bam -b snp_barcodes.txt -R chr19_sites.vcf \
    -O star2711b_cbub_mult/cellsnp_mapq1 --UMItag UB --cellTAG CB --minCOUNT 2 --minMAPQ 1 > /dev/null
"$CUBAM" cellsnp -s star2711b_cbub_nowl/Aligned.sortedByCoord.out.bam -b snp_barcodes.txt -R chr19_sites.vcf \
    -O star2711b_cbub_nowl/cellsnp --UMItag UB --cellTAG CB --minCOUNT 2 > /dev/null
"$CUBAM" cellsnp -s star2711b_cbub_qc/Aligned.sortedByCoord.out.bam -b snp_barcodes.txt -R chr19_sites.vcf \
    -O star2711b_cbub_qc/cellsnp --UMItag UB --cellTAG CB --minCOUNT 2 > /dev/null
# --clipAdapterType CellRanger4 (STAR >= 2.7.9a: 5' TSO by opal, 3' polyA), with STARsolo and alone
run_new star2711b_cr4_solo --runThreadN 4 --genomeDir star2711b_chr19 "${SOLO11[@]}" --outSAMattributes NH HI AS nM NM MD CB UB --outSAMunmapped Within --clipAdapterType CellRanger4
run_new star2711b_cr4_q --runThreadN 1 --genomeDir star2711b_chr19 --readFilesIn reads_se.fq --clipAdapterType CellRanger4 --outSAMtype BAM Unsorted --quantMode TranscriptomeSAM GeneCounts
run_new star2711b_cr4_sam --runThreadN 1 --genomeDir star2711b_chr19 --readFilesIn reads_se.fq --clipAdapterType CellRanger4 --outSAMtype SAM
# BySJout: STAR re-reads the held reads with a '+' line, which it takes as a 43-base 5' clip
run_new star2711b_cr4_bysj --runThreadN 1 --genomeDir star2711b_chr19 --readFilesIn reads_se.fq --clipAdapterType CellRanger4 --outFilterType BySJout --outSAMtype BAM SortedByCoordinate
waitall
# smaller test data: the STAR 2.7.11b index (the tests read its outputs only); of the oracle dumps, those the stage
# test reads (single reads, the first ORACLE_READS); the genome files over 50 MB that are only references (the
# genomes of two-pass and added sequences, the consensus index) as their MD5 (tests/conftest.py same_file)
rm -rf star2711b_chr19
ORACLE_READS=3000  # (tests/test_oracle.py)
for f in seeds windows; do
    [ -f oracle_se_dense/$f.tsv ] && awk -F'\t' -v n=$ORACLE_READS '$2 > n {exit} {print}' oracle_se_dense/$f.tsv \
        > oracle_se_dense/$f.tmp && mv oracle_se_dense/$f.tmp oracle_se_dense/$f.tsv
done
rm -f oracle_se_dense/wtr.tsv oracle_pe_dense/wtr.tsv oracle_pe_dense/seeds.tsv oracle_pe_dense/windows.tsv
find star_* -type f -size +50M \( -name Genome -o -name SA -o -name SAindex \) ! -path 'star_chr19_dense/*' \
    ! -path 'star_chr19_nogtf/*' ! -path 'star_chr19_sparse2/*' | while read -r f; do
    md5sum "$f" | cut -d' ' -f1 > "$f.md5" && rm "$f"
done
echo "test data in $D ($(du -sh . | cut -f1))"
