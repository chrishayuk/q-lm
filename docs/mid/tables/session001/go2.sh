#!/bin/zsh
cd /Users/christopherhay/chris-source/esoteric/q-lm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run() { nice -n 10 python3 "$@" & pid=$!; ( sleep 1800; kill $pid 2>/dev/null ) & w=$!; wait $pid; rc=$?; kill $w 2>/dev/null; return $rc; }
# MID-MATH-003: one-event stories only (no composition seen); then add/sub-only one-event stories
run mid/run001.py data-mid/math001 runs/mid/compose-train1.json --train train1 --seeds 3 --eval-n 500 --sizes 10,25,50,100,250 --arms oracle,nb,nb+base,lr,lr+base --splits iid,depth,distract > runs/mid/compose1.log 2>&1
run mid/run001.py data-mid/math001 runs/mid/compose-addsub.json --train train1 --filter addsub --seeds 3 --eval-n 500 --sizes 10,25,50,100 --arms nb,nb+base,lr,lr+base --splits iid,depth > runs/mid/compose2.log 2>&1
