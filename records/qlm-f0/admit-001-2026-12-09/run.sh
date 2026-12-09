#!/bin/bash
# ADMIT-001 full run: 60 fresh stories (dev 5000-6999), S=3, two shards (one core each).
cd "$(dirname "$0")"
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
P=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
for i in 0 1; do SHARDS=2 SHARD=$i perl -e 'alarm 3600; exec @ARGV' $P admit.py admit-$i.jsonl 60 3 > admit-$i.log 2>&1 & done
wait
cat admit-0.jsonl admit-1.jsonl > admit.jsonl
echo done > DONE
