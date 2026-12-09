#!/bin/bash
# EXP-CONTEXT replication (2026-12-08 night): doc-x, shuf-x, doc on a second fresh slice, dev 3000-4999.
# document readings, each through PRED-READ's convex readout fit (dv3c, training 150000-159999, early stopping on dev
# 0-999), held out on FRESH dev sentences 11000-12999 (unused by earlier experiments).
cd "$(dirname "$0")/../.."
export GP_STATE=runs/explore/archd-base-dv3c.npz GP_OUT=runs/expctx-r3000
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 RAYON_NUM_THREADS=3
perl -e 'alarm 5400; exec @ARGV' nice python3 v6/predread.py doc-x shuf-x doc --iters 120 --train 150000:160000 --heldout fresh:3000:5000
