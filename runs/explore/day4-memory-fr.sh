#!/bin/sh
# 2026-12-03 (evening): COOP-ATTN-001's FR (GENMODEL_COOP=FR): story memory refitted on the identical 256-token dev
# chunks, the story-level comparison, the matched-memory transformer comparison (all seeds), generation with the refitted
# memory, and GEN-BIND scoring against the converged 30k H1@3+K4@3 (gen-bind-fr.json; gen-bind.json restored after).
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 RAYON_NUM_THREADS=4 GENMODEL_RO=30000 GENMODEL_COOP=FR REFIT_DEV_CHUNKS=256
B="nice -n 5 perl -e alarm(10800);exec(@ARGV)"
REFIT_NO_GEN=1 $B python3 v6/refit_h1k4.py && $B python3 v6/story_vs_tf.py && TFMEM_QSFX=-ro30k-coopFR-dev256 $B python3 v6/tf_memory_h1k4.py 4 1 \
  && $B python3 v6/refit_h1k4.py \
  && GEN_BIND_ARMS="cache signed-inpen@ro30k-H1@3+K4@3 signed-refit@ro30k-H1@3+K4@3-coopFR signed-inpen@ro30k-H1@3+K4@3-coopFR" $B python3 v6/gen_bind_score.py \
  && cp docs/tables/explore/gen-bind.json docs/tables/explore/gen-bind-fr.json && git checkout docs/tables/explore/gen-bind.json
echo "=== exit status $? at $(date -u +%H:%M:%SZ)"
