#!/bin/bash
# GRAPH-PRE-05 on the clean dv3c lineage (no class-C credit): states from bnd005-dv3c-ro100k's first block.
# Outputs here; the dv3 results in runs/graphpre are untouched.
cd "$(dirname "$0")/../.."
export GP_STATE=runs/explore/archd-base-dv3c.npz GP_OUT=runs/graphpre-dv3c OMP_NUM_THREADS=3
perl -e 'alarm 3000; exec @ARGV' python3 v6/graphpre05.py 300 1 2
for op in STATE POSITION LAST; do python3 v6/graphpre05_combine.py $op cr1=cr1:runs/evalq/eng-s1.jsonl:runs/evalq/eng-s2.jsonl tfst=tfst:runs/evalq/ref-s1.jsonl:runs/evalq/ref-s2.jsonl; done > runs/graphpre-dv3c/pre05-combine.txt
perl -e 'alarm 3000; exec @ARGV' python3 v6/graphpre05x.py cache 300 1 2
perl -e 'alarm 1200; exec @ARGV' python3 v6/graphpre05x.py recur 4
