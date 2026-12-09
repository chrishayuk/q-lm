#!/bin/zsh
cd "${0:A:h}"
P=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
for i in 0 1; do
  SHARDS=2 SHARD=$i QEXP_LOG=- HF_DATASETS_OFFLINE=1 RAYON_NUM_THREADS=1 perl -e 'alarm 5400; exec @ARGV' $P admit2.py confirm-$i.jsonl 120 400 3 base,A,D > confirm-$i.log 2>&1 &
done
wait
cat confirm-0.jsonl confirm-1.jsonl > confirm.jsonl && touch CONFIRM-DONE
