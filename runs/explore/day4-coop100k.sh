#!/bin/sh
# 2026-12-03: COOP-ATTN-001 at 100k (approved by the user after the 10k diagnostic): arms A0, F, Fronly, R, FR, C on the
# converged 30k-readout H1@3+K4@3 and its BCh attention. Readout refits stop at COOP_DEADLINE (11 h); the process at 11.5 h.
# Resumable: arms already in docs/tables/explore/coop-attn-100k.json are skipped. Logs its exit status.
cd "$(dirname "$0")/../.." || exit 1
DL=$(python3 -c "import time; print(time.time() + 11 * 3600)")
COOPCELL=100k COOP_DEADLINE=$DL RAYON_NUM_THREADS=8 OMP_NUM_THREADS=8 nice -n 5 perl -e 'alarm 41400; exec @ARGV' python3 v6/coop_attn.py run
echo "exit status $? at $(date -u +%FT%TZ)"
