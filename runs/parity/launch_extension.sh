#!/bin/zsh
# BLOCK-PARITY-001: the pre-registered conditional extensions, as decided by runs/parity/extensions.json (written by the analysis).
cd ~/chris-source/esoteric/q-lm
PY=/Users/christopherhay/chris-source/qlm/.venv/bin/python
TF=$(python3 -c "import json;print(int(json.load(open('runs/parity/extensions.json'))['tf_24k']))")
QL=$(python3 -c "import json;print(int(json.load(open('runs/parity/extensions.json'))['qlm_ml40k']))")
if [ $TF = 1 ]; then
  grep -E " 6000 100000 " runs/parity/tf_jobs.txt | grep -v NOHOLD | sed 's/ 6000 100000 / 24000 100000 /' | sort -u > runs/parity/tf_jobs_ext.txt
  cat runs/parity/tf_jobs_ext.txt | xargs -P 3 -I{} ./runs/parity/tf_one.sh "{}" >> runs/parity/tf_ext.out 2>&1
fi
if [ $QL = 1 ]; then
  export OMP_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
  fit() { local name=$1; shift; [ -d ckpt/$name ] && return; /usr/bin/time -l $PY -E -P -u v6/fblock_ckpt.py ckpt/$name "$@" --readout ml --qualify-engine 300 > docs/tables/ckpt-$name.txt 2>&1; }
  E64=data-ts/embed-100000-svd-64.npz; E32=data-ts/embed-100000-svd-32.npz
  fit fblock-F0-100k-ml40k data-ts 100000 --embed $E64 --arm F0 --ml-sents 40000 &
  fit fblock-F1-100k-ml40k data-ts 100000 --embed $E64 --arm F1 --ml-sents 40000 &
  fit fblock-F2-100k-ml40k-m2 data-ts 100000 --embed $E64 --arm F2 --ml-sents 40000 --memory 2 &
  fit fblock-F3-100k-w32-ml40k-m2 data-ts 100000 --embed $E32 --arm F3 --ml-sents 40000 --memory 2 &
  wait
  for c in fblock-F0-100k-ml40k fblock-F1-100k-ml40k fblock-F2-100k-ml40k-m2 fblock-F3-100k-w32-ml40k-m2; do [ -f runs/parity/$c.tok.npy ] || $PY -E -P -u v6/tokdump.py ckpt/$c data-ts 100000 runs/parity/$c; done
fi
echo "extensions done at $(date -u +%FT%TZ) (tf_24k=$TF, qlm_ml40k=$QL)" >> runs/parity/progress.log
