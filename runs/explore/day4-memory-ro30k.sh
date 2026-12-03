#!/bin/sh
# 2026-12-03: story memory refitted on the CONVERGED 30k-readout H1@3+K4@3 (identical 256-token dev chunks), the
# story-level comparison, the matched-memory transformer comparison, then generation with the refitted memory.
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 RAYON_NUM_THREADS=2 GENMODEL_RO=30000 REFIT_DEV_CHUNKS=256
B="nice -n 5 perl -e alarm(10800);exec(@ARGV)"
REFIT_NO_GEN=1 $B python3 v6/refit_h1k4.py && $B python3 v6/story_vs_tf.py && TFMEM_QSFX=-ro30k-dev256 $B python3 v6/tf_memory_h1k4.py 4 1 && $B python3 v6/refit_h1k4.py
echo "=== exit status $? at $(date -u +%H:%M:%SZ)"
