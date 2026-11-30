#!/bin/zsh
# LEARNING-CURVE-001 stage 1: matched curve, d 64, N_rep = N_att = N_ro = N, arms U and BC; 100k last
cd ~/chris-source/esoteric/q-lm
PY=~/chris-source/qlm/.venv/bin/python
DL=${1:?deadline ISO}
$PY runs/lcurve/gate-checks.py || { echo "STAGE1 NOT STARTED: checks failed"; exit 1; }
for n in 1000 2000 5000 10000 20000 40000 100000; do
  $PY -E -P -u v6/lcurve.py --tag s1-d64-$n --d 64 --rep $n --att $n --ro $n --arms U,BC --deadline $DL || { echo "CELL $n FAILED"; exit 1; }
done
echo "STAGE1 DONE $(date -u +%FT%TZ)"
