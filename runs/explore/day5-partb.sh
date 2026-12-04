#!/bin/sh
# 2026-12-04: TRANSFORM-001 stage 1 part B (10k; protocol f8c41cc + amendment 1 54054ad; approved as stage 1 by the user).
# One arm at a time, resumable; fits stop at PARTB_DEADLINE (9 h), the process at 9.5 h. Select is a separate step.
cd "$(dirname "$0")/../.." || exit 1
DL=$(python3 -c "import time; print(time.time() + 9 * 3600)")
TDCELL=10k PARTB_DEADLINE=$DL RAYON_NUM_THREADS=6 OMP_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 nice -n 5 perl -e 'alarm 34200; exec @ARGV' python3 v6/transform_partb.py fit
echo "exit status $? at $(date -u +%FT%TZ)"
