#!/bin/sh
# overnight 2026-12-03: H1@3+K4@3 at 100k (15k readout), warm-started from ctx100k-H1@3's solution
cd "$(dirname "$0")/../.." && CTXCELL=100k CTXRES=docs/tables/explore/ctx100k-H1K4.json CTXDEADLINE=runs/explore/ctx-deadline-night3.txt \
  RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 nice -n 5 perl -e 'alarm 13500; exec @ARGV' python3 v6/ctx10k.py combo "$@"
