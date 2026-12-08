#!/bin/bash
# COMPOSE-REACH (2026-12-08 night): oracle reach (evaluation-only) through run_cycle on main ef73d76, depth 1..2
# exhaustive (beam covers every candidate), LOPO and LOFO in parallel. Work counts are under-counted until qlm-f0's
# max_work fix (propose-time and refused work); expansions and seconds are valid cost measures.
cd "$(dirname "$0")/../.."
export GP_OUT=runs/compose RAYON_NUM_THREADS=2
perl -e 'alarm 5400; exec @ARGV' python3 v6/compose_reach.py --depth 2 --runs 6 --fresh 4 > runs/compose/reach-lopo.log 2>&1 &
perl -e 'alarm 5400; exec @ARGV' python3 v6/compose_reach.py --depth 2 --runs 6 --fresh 4 --lofo > runs/compose/reach-lofo.log 2>&1 &
wait
