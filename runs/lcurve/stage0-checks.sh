#!/bin/zsh
# LEARNING-CURVE-001 stage 0 (embeddings) and checks 2-3 (10k, d 32, W = 0), serially
cd ~/chris-source/esoteric/q-lm
PY=~/chris-source/qlm/.venv/bin/python
for n in 1000 10000; do [ -f data-ts/embed-$n-svd-64.npz ] || $PY -E -P v6/embed.py data-ts $n --dims 64 --svd-only; done
for n in 2000 5000 20000 40000; do [ -f data-ts/embed-$n-svd-64.npz ] || $PY -E -P v6/embed.py data-ts $n --dims 32,64 --svd-only; done
echo "STAGE0 DONE $(date -u +%FT%TZ)"
$PY -E -P -u v6/lcurve.py --tag check-10k-d32 --d 32 --rep 10000 --att 10000 --ro 10000 --arms U,BC --deadline 2026-11-30T12:00:00Z
echo "CHECKS DONE $(date -u +%FT%TZ)"
