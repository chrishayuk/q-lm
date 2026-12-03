#!/bin/zsh
cd /Users/christopherhay/chris-source/esoteric/q-lm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
nice -n 10 python3 mid/compute001.py runs/mid/s003/compute001.json > runs/mid/s003/compute001.log 2>&1 &
P=$!; ( sleep 1200; kill $P 2>/dev/null ) & W=$!; wait $P; kill $W 2>/dev/null
