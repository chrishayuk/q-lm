#!/bin/bash
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 GM_CTX=orig
arm=$1; name=${arm%%=*}
GM_OUT=runs/archd/diag-s1.jsonl perl -e 'alarm 5400; exec @ARGV' python3 v6/gmscore.py $arm > runs/archd/diag-$name-s1.log 2>&1
PRE01_FRESH=1 PRE01_SEED=2 GM_NOARCHS=1 GM_OUT=runs/archd/diag-s2.jsonl perl -e 'alarm 5400; exec @ARGV' python3 v6/gmscore.py $arm > runs/archd/diag-$name-s2.log 2>&1
