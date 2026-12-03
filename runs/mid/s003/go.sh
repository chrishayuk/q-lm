#!/bin/zsh
cd /Users/christopherhay/chris-source/esoteric/q-lm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
nice -n 10 python3 mid/run003.py runs/mid/s003/main.json --partitions 8 --test-n 400 --clfs emb,slots > runs/mid/s003/main.log 2>&1 &
P=$!; ( sleep 2400; kill $P 2>/dev/null ) & W=$!; wait $P; kill $W 2>/dev/null
