#!/bin/zsh
# Session 001, contextual-state arms (added 21:10Z after the report draft; sealed splits, no tuning).
cd /Users/christopherhay/chris-source/esoteric/q-lm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
run() { nice -n 10 python3 "$@" & pid=$!; ( sleep 2400; kill $pid 2>/dev/null ) & w=$!; wait $pid; rc=$?; kill $w 2>/dev/null; return $rc; }
run mid/run001.py data-mid/math001 runs/mid/ctx.json --seeds 3 --eval-n 500 --sizes 10,25,50,100,250,1000 --arms lr,lr+ctx,ctx,read,emb --splits iid,templates,templates2,lexical,depth,distract > runs/mid/ctx.log 2>&1
