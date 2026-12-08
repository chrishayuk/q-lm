#!/bin/bash
# GRAPH-PRE-05C, second part: weaker conditioning strengths, then the current- and document-state controls (beta 4,
# the strength the predicted-state arms used). Engine: the package from main (requirement 8).
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2
perl -e 'alarm 1800; exec @ARGV' python3 v6/graphpre05c.py 60 cond incr --beta 1 --tag -b1
perl -e 'alarm 1800; exec @ARGV' python3 v6/graphpre05c.py 60 cond incr --beta 2 --tag -b2
perl -e 'alarm 2400; exec @ARGV' python3 v6/graphpre05c.py 60 cond-cur cond-doc incr-cur incr-doc --beta 4
