#!/bin/zsh
# STORY-CONTEXT-001 step 3: TF-ATT-1 and TF-ATT-4 in ST, seeds 1-3, on MPS, one after another.
# Token-matched to S (v6/story001.py plan): batch 5 chunks, 5,891 steps. One CPU thread.
cd ~/chris-source/esoteric/q-lm
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
LOG=docs/tables/story001-step3.log
for heads in 1 4; do
  for seed in 1 2 3; do
    tag=TF-ATT-$heads-s$seed
    out=runs/story001/st-H$heads-s$seed.log
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) train $tag ST (STORY=1 BATCH=5, 5891 steps) start" >> $LOG
    env ARCH=llama EVAL=select LAYERS=1 ABLATE=mlp HEADS=$heads STORY=1 BATCH=5 \
      .venv-gpt2/bin/python transformer/train.py data-ts 100000 5891 $seed > $out 2>&1
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) train $tag end (exit $?): $(grep -h 'bits by sentence index\|bits/token' $out | tr '\n' ' ')" >> $LOG
  done
done
