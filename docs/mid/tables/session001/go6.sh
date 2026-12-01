#!/bin/zsh
cd /Users/christopherhay/chris-source/esoteric/q-lm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
run() { nice -n 10 python3 "$@" & pid=$!; ( sleep 1800; kill $pid 2>/dev/null ) & w=$!; wait $pid; rc=$?; kill $w 2>/dev/null; return $rc; }
run mid/families.py runs/mid/families.json --partitions 16 --sizes 100,1000 --test-n 400 > runs/mid/families.log 2>&1
