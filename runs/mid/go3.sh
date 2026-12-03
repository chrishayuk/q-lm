#!/bin/zsh
cd /Users/christopherhay/chris-source/esoteric/q-lm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run() { nice -n 10 python3 "$@" & pid=$!; ( sleep 1500; kill $pid 2>/dev/null ) & w=$!; wait $pid; rc=$?; kill $w 2>/dev/null; return $rc; }
for c in fblock-F1-1k fblock-F1-10k fblock-F1-100k day-100k-BC-pen; do
  run mid/run001.py data-mid/math001 runs/mid/baseq-$c.json --base ckpt/$c --seeds 3 --eval-n 500 --sizes 100,1000 --arms nb+base,lr+base --splits lexical,templates,templates2 > runs/mid/baseq-$c.log 2>&1
done
