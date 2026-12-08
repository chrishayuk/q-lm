#!/bin/bash
# GRAPH-PRE-05C generation: 60 prompts (archgen's), all arms, then the GPT-2 judge (evaluation tool only).
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2
perl -e 'alarm 3600; exec @ARGV' python3 v6/graphpre05c.py 60 base rerank rerank-ctl cond cond-ctl incr --beta 4 --alpha 20
perl -e 'alarm 1800; exec @ARGV' python3 v6/graphpre05c.py 60 cond incr --beta 1 --tag=-b1
perl -e 'alarm 1800; exec @ARGV' python3 v6/graphpre05c.py 60 cond incr --beta 2 --tag=-b2
