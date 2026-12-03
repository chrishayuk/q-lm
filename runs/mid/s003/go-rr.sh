#!/bin/zsh
cd /Users/christopherhay/chris-source/esoteric/q-lm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
nice -n 10 python3 mid/rerank003.py runs/mid/s003/rerank.json --start 2 --partitions 8 > runs/mid/s003/rerank.log 2>&1 &
P=$!; ( sleep 1800; kill $P 2>/dev/null ) & W=$!; wait $P; kill $W 2>/dev/null
