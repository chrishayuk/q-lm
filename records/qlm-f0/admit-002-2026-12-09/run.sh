#!/bin/zsh
# ADMIT-002 dev run: usable stories 60-119 of dev 5000-6999, S=3, all arms, 2 shards.
cd "${0:A:h}"
P=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
for i in 0 1; do
  SHARDS=2 SHARD=$i QEXP_LOG=- HF_DATASETS_OFFLINE=1 RAYON_NUM_THREADS=1 perl -e 'alarm 5400; exec @ARGV' $P admit2.py admit-$i.jsonl 60 120 3 > admit-$i.log 2>&1 &
done
wait
cat admit-0.jsonl admit-1.jsonl > admit.jsonl && touch DONE
