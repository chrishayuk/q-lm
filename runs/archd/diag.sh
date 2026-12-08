#!/bin/bash
# ARCH-D diagnostics through gmscore (numpy GenModel / GenModel2), PRE-01 sets 1 and 2 (orig), ARCH-S on set-1 pass
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 GM_CTX=orig
for arm in "$@"; do
  name=${arm%%=*}
  ( GM_OUT=runs/archd/diag-s1.jsonl perl -e 'alarm 5400; exec @ARGV' python3 v6/gmscore.py $arm > runs/archd/diag-$name-s1.log 2>&1
    PRE01_FRESH=1 PRE01_SEED=2 GM_NOARCHS=1 GM_OUT=runs/archd/diag-s2.jsonl perl -e 'alarm 5400; exec @ARGV' python3 v6/gmscore.py $arm > runs/archd/diag-$name-s2.log 2>&1 ) &
done
wait
