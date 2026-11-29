#!/bin/zsh
# BLOCK-PARITY-001 (revision 2 arm list): Q-LM checkpoints, memory arms under memory semantics v2 (-m2), each qualified in-process.
cd ~/chris-source/esoteric/q-lm
PY=/Users/christopherhay/chris-source/qlm/.venv/bin/python
fit() { local name=$1; shift; [ -d ckpt/$name ] && return; /usr/bin/time -l $PY -E -P -u v6/fblock_ckpt.py ckpt/$name "$@" --readout ml --qualify-engine 300 > docs/tables/ckpt-$name.txt 2>&1; }
E1=data-ts/embed-1000-svd-32.npz; E10=data-ts/embed-10000-svd-32.npz; E64=data-ts/embed-100000-svd-64.npz; E32=data-ts/embed-100000-svd-32.npz
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
fit fblock-F2-1k-m2 data-ts 1000 --embed $E1 --arm F2 --memory 2 &
fit fblock-F3-1k-m2 data-ts 1000 --embed $E1 --arm F3 --memory 2 &
fit fblock-F0-10k data-ts 10000 --embed $E10 --arm F0 &
fit fblock-F2-10k-m2 data-ts 10000 --embed $E10 --arm F2 --memory 2 &
fit fblock-F3-10k-m2 data-ts 10000 --embed $E10 --arm F3 --memory 2 &
fit fblock-F0-100k data-ts 100000 --embed $E64 --arm F0 --ml-sents 15000 &
fit fblock-F1-100k data-ts 100000 --embed $E64 --arm F1 --ml-sents 15000 &
fit fblock-F2-100k-m2 data-ts 100000 --embed $E64 --arm F2 --ml-sents 15000 --memory 2 &
fit fblock-F3-100k-m2 data-ts 100000 --embed $E64 --arm F3 --ml-sents 15000 --memory 2 &
fit fblock-F3-100k-w32-m2 data-ts 100000 --embed $E32 --arm F3 --ml-sents 15000 --memory 2 &
fit fblock-F3-100k-ml40k-m2 data-ts 100000 --embed $E64 --arm F3 --ml-sents 40000 --memory 2 &
wait
grep -H "ENGINE QUALIFICATION" docs/tables/ckpt-fblock-*.txt | grep -v "superseded\|no-positions\|float64" | sed 's/:.*"result": "\([A-Z]*\)".*/: \1/'
