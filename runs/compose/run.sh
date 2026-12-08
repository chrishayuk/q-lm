#!/bin/bash
# COMPOSE-REACH (2026-12-08 night): oracle reach (evaluation-only) through run_cycle on main 28bb9ed (review fixes: work accounting, "full" status), depth 1..2
# exhaustive (beam covers every candidate), LOPO and LOFO in parallel. Sampling: declared domains, ties, varied outputs,
# constant templates excluded. Work counts include propose-time and refused work.
cd "$(dirname "$0")/../.."
export GP_OUT=runs/compose RAYON_NUM_THREADS=2
perl -e 'alarm 5400; exec @ARGV' python3 v6/compose_reach.py --depth 2 --runs 5 --fresh 3 > runs/compose/reach-lopo.log 2>&1 &
perl -e 'alarm 5400; exec @ARGV' python3 v6/compose_reach.py --depth 2 --runs 5 --fresh 3 --lofo > runs/compose/reach-lofo.log 2>&1 &
wait
