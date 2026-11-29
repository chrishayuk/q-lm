#!/bin/zsh
# one transformer job: "ENV... STEPS N SEED"; peak memory via /usr/bin/time -l (CPU process RSS; MPS memory is not included)
cd ~/chris-source/esoteric/q-lm
parts=(${=1}); seed=${parts[-1]}; n=${parts[-2]}; steps=${parts[-3]}; envs=(${parts[1,-4]})
log=runs/parity/tf-$(echo "${envs[*]}" | tr ' =' '_-')-$steps-$n-s$seed.log
[ -f $log ] && grep -q "bits/token" $log && exit 0
env ARCH=llama EVAL=select ${envs[@]} /usr/bin/time -l .venv-gpt2/bin/python transformer/train.py data-ts $n $steps $seed > $log 2>&1
grep "bits/token" $log | tail -1
