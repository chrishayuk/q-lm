#!/bin/bash
# PRED-READ v3 (2026-12-08 night): the eight v2 arms, comparable fits. dv3c lineage (compliance reference), operator from
# runs/graphpre-dv3c-fix, training sentences 150000-159999, a FIXED 120 L-BFGS iterations per arm (no deadline, no early
# stopping; final iterate reported), convergence recorded. Causality/alignment qualified first on this lineage.
cd "$(dirname "$0")/../.."
export GP_STATE=runs/explore/archd-base-dv3c.npz GP_OUT=runs/graphpre-pr3
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 RAYON_NUM_THREADS=4
perl -e 'alarm 1800; exec @ARGV' nice python3 v6/predread_causality.py 80 || exit 3
perl -e 'alarm 14400; exec @ARGV' nice python3 v6/predread.py pred-x cur-x doc-x shuf-x pred cur doc shuf --iters 120 --train 150000:160000
