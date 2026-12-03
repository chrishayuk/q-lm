#!/bin/zsh
cd /Users/christopherhay/chris-source/esoteric/q-lm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
run() { nice -n 10 python3 "$@" & pid=$!; ( sleep 1800; kill $pid 2>/dev/null ) & w=$!; wait $pid; rc=$?; kill $w 2>/dev/null; return $rc; }
run mid/run001.py data-mid/math001 runs/mid/t3.json --seeds 3 --eval-n 500 --sizes 100,250,1000 --arms nb,nb+base,lr,lr+base,lr+ctx,ctx,read,emb --splits templates3 > runs/mid/t3.log 2>&1
