#!/bin/sh
# 2026-12-03 (day): resume the incomplete 30k-readout H1@3+K4@3 fit from its saved last iterate (941 it), to convergence
# or the deadline in runs/explore/ctx-deadline-day4.txt. No CTXWARM: ctx10k.py's resume branch loads ctx100k-ro30000-H1@3+K4@3-W.npy.
cd "$(dirname "$0")/../.." && CTXCELL=100k CTXRO=30000 CTXRES=docs/tables/explore/ctx100k-H1K4-ro30k.json \
  CTXDEADLINE=runs/explore/ctx-deadline-day4.txt RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 nice -n 5 perl -e 'alarm 13000; exec @ARGV' python3 v6/ctx10k.py combo "${@:-H1@3+K4@3}"
