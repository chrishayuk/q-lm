#!/bin/bash
# ARCH-D ladder (2026-12-08). Three fits at a time (the machine is shared); then D4 from the fitted D3; then eval.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=3
f() { perl -e 'alarm 3000; exec @ARGV' python3 v6/archd.py fit $1 $2 --minutes 35 > runs/archd/$2.log 2>&1; }
f D3 d3 & f D3ctrl d3ctrl & f D1 d1 & wait
f D2 d2 & f D0 d0 & f I i & wait
perl -e 'alarm 3000; exec @ARGV' python3 v6/archd.py fit D4 d4 --from runs/explore/archd-d3.npz --minutes 30 > runs/archd/d4.log 2>&1
perl -e 'alarm 3000; exec @ARGV' python3 v6/archd.py eval base d0 d1 d2 d3 d3ctrl i d4 > runs/archd/eval.log 2>&1
