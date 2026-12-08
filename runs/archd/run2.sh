#!/bin/bash
# ARCH-D tail: I and D4 with lam 1e-6 (lam 1.0 collapsed INT2 to its zero saddle: P, R have no gradient while O = 0)
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=3
while pgrep -f "archd.py fit D[02] " >/dev/null; do sleep 20; done
perl -e 'alarm 3000; exec @ARGV' python3 v6/archd.py fit I i --minutes 30 --lam 1e-6 > runs/archd/i.log 2>&1 &
perl -e 'alarm 3000; exec @ARGV' python3 v6/archd.py fit D4 d4 --from runs/explore/archd-d3.npz --minutes 30 --lam 1e-6 > runs/archd/d4.log 2>&1 &
wait
perl -e 'alarm 3000; exec @ARGV' python3 v6/archd.py eval base d0 d1 d2 d3 d3ctrl i d4 > runs/archd/eval.log 2>&1
