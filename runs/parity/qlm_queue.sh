#!/bin/zsh
# BLOCK-PARITY-001 step 4: the remaining Q-LM checkpoints (each qualified in-process against the engine), then per-token dumps.
cd ~/chris-source/esoteric/q-lm
PY=/Users/christopherhay/chris-source/qlm/.venv/bin/python
export OMP_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
fit() { local name=$1; shift; [ -d ckpt/$name ] && return; /usr/bin/time -l $PY -E -P -u v6/fblock_ckpt.py ckpt/$name "$@" --readout ml --qualify-engine 300 > docs/tables/ckpt-$name.txt 2>&1; }
for a in F0 F1 F2 F3; do fit fblock-$a-1k data-ts 1000 --embed data-ts/embed-1000-svd-32.npz --arm $a & done
for a in F0 F2; do fit fblock-$a-10k data-ts 10000 --embed data-ts/embed-10000-svd-32.npz --arm $a & done
wait
while pgrep -f "fblock_ckpt.py ckpt/fblock-F[02]-100k" >/dev/null; do sleep 30; done
export OMP_NUM_THREADS=5 VECLIB_MAXIMUM_THREADS=5
fit fblock-F1-100k data-ts 100000 --embed data-ts/embed-100000-svd-64.npz --arm F1 --ml-sents 15000 &
fit fblock-F3-100k-w32 data-ts 100000 --embed data-ts/embed-100000-svd-32.npz --arm F3 --ml-sents 15000 &
fit fblock-F3-100k-ml40k data-ts 100000 --embed data-ts/embed-100000-svd-64.npz --arm F3 --ml-sents 40000 &
wait
for c in ckpt/fblock-*; do n=$(basename $c); N=$(echo $n | sed -E 's/.*-(1k|10k|100k).*/\1/; s/1k/1000/; s/10k/10000/; s/100k/100000/'); [ -f runs/parity/$n.tok.npy ] || $PY -E -P -u v6/tokdump.py $c data-ts $N runs/parity/$n; done
grep -h "ENGINE QUALIFICATION" docs/tables/ckpt-fblock-*.txt | python3 -c "
import sys,json
for l in sys.stdin:
    d=json.loads(l.split('ENGINE QUALIFICATION ',1)[1]); print(d['result'], d['checkpoint_id'][:10], 'select %.6f'%d['select_bits_engine'], 'mism', d['mismatches'])"
