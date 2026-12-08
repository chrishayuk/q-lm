#!/bin/bash
# EXP-CONTEXT (2026-12-08 night): which reading of the earlier sentences helps the token readout? Fixed (unfitted)
# document readings, each through PRED-READ's convex readout fit (dv3c, training 150000-159999, early stopping on dev
# 0-999), held out on FRESH dev sentences 11000-12999 (unused by earlier experiments).
cd "$(dirname "$0")/../.."
export GP_STATE=runs/explore/archd-base-dv3c.npz GP_OUT=runs/expctx
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 RAYON_NUM_THREADS=2
perl -e 'alarm 5400; exec @ARGV' nice python3 v6/predread.py doc-x docr-x docaddr-x docmax-x shuf-x doc doccur --iters 120 --train 150000:160000 --heldout fresh:11000:13000
