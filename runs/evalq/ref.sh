#!/bin/bash
# EVAL-QUAL comparators (evaluation only): GPT-2 small/medium, TinyStories-1M (full TinyStories), and the matched
# story-context transformer (q-lm data/ts, same sentences and vocabulary; 1 layer, no MLP)
cd "$(dirname "$0")/../.."
PY=~/chris-source/esoteric/q-lm/.venv-gpt2/bin/python; export HF_HUB_OFFLINE=1
TF=$HOME/chris-source/esoteric/q-lm/data/ts/llama-L1-nomlp-story-b5-st5891-sel-100000-s1
TFM_ARCHS=1 perl -e 'alarm 900; exec @ARGV' $PY v6/pre01_tfm.py 1 tfst=$TF > runs/evalq/archs-tfst.log 2>&1
for set in 1 2; do
  if [ $set = 2 ]; then export PRE01_FRESH=1 PRE01_SEED=2; else unset PRE01_FRESH; export PRE01_SEED=1; fi
  for ctx in orig shuf last; do
    PRE01_CTX=$ctx PRE01_OUT=runs/evalq/ref-s$set.jsonl perl -e 'alarm 1800; exec @ARGV' $PY v6/pre01_tfm.py 400 tfst=$TF
    PRE01_CTX=$ctx PRE01_OUT=runs/evalq/ref-s$set.jsonl perl -e 'alarm 3000; exec @ARGV' $PY v6/pre01_ref.py 400 roneneldan/TinyStories-1M openai-community/gpt2 openai-community/gpt2-medium
  done
done
$PY v6/archs.py --gpt2 roneneldan/TinyStories-1M > runs/evalq/archs-ts1m.log 2>&1
