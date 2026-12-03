#!/bin/sh
# 2026-12-03: Q-LM 15k-readout memory refitted on the transformers' 256-token dev chunks, then the story-level and
# matched-memory transformer comparisons on identical dev chunking.
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 RAYON_NUM_THREADS=2 REFIT_DEV_CHUNKS=256 REFIT_NO_GEN=1
B="nice -n 5 perl -e alarm(7200);exec(@ARGV)"
$B python3 v6/refit_h1k4.py && $B python3 v6/story_vs_tf.py && TFMEM_QSFX=-dev256 $B python3 v6/tf_memory_h1k4.py 4 1
