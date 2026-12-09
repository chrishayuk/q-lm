#!/bin/bash
# ORACLE-GEN full run: 40 fresh stories (dev 13000-13958), K=8 per arm, one core.
set -e
cd "$(dirname "$0")"
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
G=~/chris-source/esoteric/q-lm/.venv-gpt2/bin/python
perl -e 'alarm 3000; exec @ARGV' /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 gen.py qlm qlm.jsonl 40 8 > gen-qlm.log 2>&1
perl -e 'alarm 3000; exec @ARGV' $G gen.py tf tf.jsonl qlm.jsonl 8 > gen-tf.log 2>&1
perl -e 'alarm 3000; exec @ARGV' $G judge.py judged.jsonl qlm.jsonl tf.jsonl > judge.log 2>&1
echo done > DONE
