#!/bin/sh
# overnight 2026-12-03: H1@3+K4@3 at 100k with 30k readout exposure, warm-started from its 15k solution
cd "$(dirname "$0")/../.." && CTXCELL=100k CTXRO=30000 CTXWARM=runs/explore/ctx100k-H1@3+K4@3-W.npy CTXRES=docs/tables/explore/ctx100k-H1K4-ro30k.json \
  CTXDEADLINE=runs/explore/ctx-deadline-night3.txt RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 nice -n 5 perl -e 'alarm 10000; exec @ARGV' python3 v6/ctx10k.py combo "$@"
