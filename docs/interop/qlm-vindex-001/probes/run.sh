#!/bin/sh
# Usage: run.sh FR_CHECKPOINT QLM_PYTHON [LARQL]. One thread; writes probe_a.out and probe_b.out beside this file.
set -e; cd "$(dirname "$0")"; CK=$1; PY=$2; L=${3:-larql}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
nice -n 15 "$PY" -W ignore probe_a.py "$CK" > probe_a.out
T=$(mktemp -d); cp probe_b.py "$T"; here=$PWD; cd "$T"; "$PY" probe_b.py "$CK"
{ "$L" --version; echo "## FR plan: blocking findings"
  "$L" vindex3 plan fr_hf > plan.json 2>/dev/null || true
  "$PY" -c "import json;p=json.load(open('plan.json'));print(p['planner'],p['summary']);[print('-',f['subject'],'|',' '.join(f['detail'].split())[:150]) for f in p['artifacts'][0]['findings'] if f['category']!='representable']"
  echo "## FR encode"; "$L" vindex3 encode fr_hf --output fr.vindex3 2>&1 || true
  for n in ll32 ll64; do echo "## $n"; "$L" vindex3 encode $n --output $n.vindex3 2>&1
    "$L" vindex3 verify --container $n.vindex3 $n 2>&1 | tail -1
    "$L" vindex3 exec $n.vindex3 --backend reference --tokens 1,2,3 2>&1 || true; done; } > "$here/probe_b.out"
rm -rf "$T"
