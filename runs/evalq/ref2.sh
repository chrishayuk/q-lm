#!/bin/bash
# Resume of ref.sh (stopped 2026-12-08 for qlm-f0's qualification window): only the missing (model, set, ctx) cells.
# Writes append to the same jsonl files. 4 threads (torch.set_num_threads(4) in the scripts).
cd "$(dirname "$0")/../.."
PY=~/chris-source/esoteric/q-lm/.venv-gpt2/bin/python; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
TF=$HOME/chris-source/esoteric/q-lm/data/ts/llama-L1-nomlp-story-b5-st5891-sel-100000-s1
export PRE01_FRESH=1 PRE01_SEED=2
PRE01_CTX=orig PRE01_OUT=runs/evalq/ref-s2.jsonl perl -e 'alarm 4500; exec @ARGV' $PY v6/pre01_ref.py 400 openai-community/gpt2-medium
for ctx in shuf last; do
  PRE01_CTX=$ctx PRE01_OUT=runs/evalq/ref-s2.jsonl perl -e 'alarm 1800; exec @ARGV' $PY v6/pre01_tfm.py 400 tfst=$TF
  PRE01_CTX=$ctx PRE01_OUT=runs/evalq/ref-s2.jsonl perl -e 'alarm 3000; exec @ARGV' $PY v6/pre01_ref.py 400 roneneldan/TinyStories-1M openai-community/gpt2
done
unset PRE01_FRESH; export PRE01_SEED=1
PRE01_CTX=orig PRE01_OUT=runs/evalq/ref-s1.jsonl perl -e 'alarm 4500; exec @ARGV' $PY v6/pre01_ref.py 400 openai-community/gpt2-medium
