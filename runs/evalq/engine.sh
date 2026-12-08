#!/bin/bash
# EVAL-QUAL: cr1-em (engine) under protocol v3 + neutral prior, item sets 1 and 2 (fresh), then PRE-02 re-evaluated
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=3
for set in 1 2; do
  if [ $set = 2 ]; then export PRE01_FRESH=1 PRE01_SEED=2; else unset PRE01_FRESH; export PRE01_SEED=1; fi
  for ctx in orig shuf last; do
    PRE01_CTX=$ctx PRE01_OUT=runs/evalq/eng-s$set.jsonl perl -e 'alarm 3000; exec @ARGV' python3 v6/pre01.py 400 cr1=docs/tables/explore/candidates/cr1-em.json
  done
done
unset PRE01_FRESH; export PRE01_SEED=1
perl -e 'alarm 3600; exec @ARGV' python3 v6/pre02.py 400 docs/tables/explore/candidates/cr1-em.json > runs/evalq/pre02-v3.log 2>&1
