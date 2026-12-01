#!/bin/zsh
# MID session 001 runs; each bounded to 45 min wall, single-threaded, nice 10.
cd /Users/christopherhay/chris-source/esoteric/q-lm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run() { nice -n 10 python3 "$@" & pid=$!; ( sleep 2700; kill $pid 2>/dev/null ) & w=$!; wait $pid; rc=$?; kill $w 2>/dev/null; return $rc; }
run mid/run001.py data-mid/math001 runs/mid/curve.json --seeds 3 --eval-n 500 > runs/mid/curve.log 2>&1
