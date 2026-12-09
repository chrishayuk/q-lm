#!/bin/bash
# DRIFT-LOCALISE full run: 73 fresh stories (dev 13000-13958, >= 7 sentences), S=3 per decoding arm, one core.
cd "$(dirname "$0")"
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
perl -e 'alarm 3600; exec @ARGV' /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 drift.py drift.jsonl 73 3 > drift.log 2>&1
echo "exit $?" > DONE
