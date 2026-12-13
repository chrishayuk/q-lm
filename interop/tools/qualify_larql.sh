#!/bin/sh
# QLM-VINDEX-002, gates A1 A2 X1 to X4 for one model of 001. usage: qualify_larql.sh BIN NAME WORK_001 WORK_002 DENY_DIR INPUTS CONTROLS.py
# BIN is larql-inference's example `declared_program`. WORK_001/NAME holds 001's artifact, native and portable traces.
BIN=$1; N=$2; Q=$3/$2; D=$4/$2; DENY=$5; I=$6; C=$7; T=$(cd "$(dirname "$0")" && pwd); rm -rf "$D"; mkdir -p "$D"; set -e
export RAYON_NUM_THREADS=1
printf '(version 1)(allow default)(deny network*)(deny file-read* (subpath "%s"))(deny file-read* (subpath "%s"))' "$DENY" "$(cd "$Q" && pwd -P)/artifact" > "$D/deny.sb"
iso() { sandbox-exec -f "$D/deny.sb" "$@"; }; cmp_() { python3 "$T/compare.py" "$@" "--inputs=$I"; }
bytes() { cmp "$1/data.bin" "$2/data.bin" && cmp "$1/index.jsonl" "$2/index.jsonl"; }
"$BIN" import "$Q/artifact" "$D/container"; du -sk "$D/container" | cut -f1 | sed 's/$/ KiB container/'
iso cat "$Q/artifact/manifest.json" > /dev/null 2>&1 && { echo "isolation is not working"; exit 1; } || echo "checkpoint and 001's artifact unreadable to LARQL from here: confirmed"
echo "== A1"; iso "$BIN" verify "$D/container"; iso "$BIN" inspect "$D/container" > "$D/inspect.json"; python3 - "$D/inspect.json" <<'P'
import json, sys; i = json.load(open(sys.argv[1])); print("  program", i["program_id"][:16], "numerics", i["numerics"]); print("  operands", len(i["operands"]), "carried", sorted(i["carried"]), "regions", sorted(i["regions"]), "entries", {k: v["input"] for k, v in i["entries"].items()})
for k, v in i["definitions"].items(): print("  definition", k, v["id"][:16], "calls", v["calls"])
P
echo "== X1, against native qlm"; time iso "$BIN" run "$D/container" "$I" "$D/larql"
if [ -f "$Q/native/changes.json" ]; then iso "$BIN" changes "$D/container" "$I" "$Q/native/changes.json" "$D/answers.json"; cmp_ "$Q/native" "$D/larql" "$D/answers.json"; [ -f "$Q/answers.json" ] && python3 -c "
import json,sys; a,b=(json.load(open(p)) for p in sys.argv[1:]); print('  counterfactual answers', 'bit-identical to' if a==b else 'DIFFERENT from', '001')" "$D/answers.json" "$Q/answers.json"; else cmp_ "$Q/native" "$D/larql"; fi
echo "== X2, against 001's interpreter"; bytes "$D/larql" "$Q/portable" && echo "  X2 PASS: identical bytes"
echo "== again, from a fresh import"; "$BIN" import "$Q/artifact" "$D/second"; diff -r "$D/container" "$D/second" && echo "  identical container"; KF=; [ "$N" = exact ] && KF=--kernels
iso "$BIN" run "$D/second" "$I" "$D/again" $KF > /dev/null; bytes "$D/larql" "$D/again" && echo "  identical bytes"; rm -r "$D/again" "$D/second"
[ "$N" = exact ] || { echo "== continuation"; iso "$BIN" resume "$D/container" "$I"; }
if [ "$N" = exact ]; then
  echo "== I2 I3, the sorted lookup, chosen by definition id"; time iso "$BIN" run "$D/container" "$I" "$D/fast" --kernels; bytes "$D/larql" "$D/fast" && echo "  identical bytes to interpreting"; rm -r "$D/fast"
  iso "$BIN" lookup "$D/container"
  python3 "$T/unsorted.py" "$Q/artifact" "$D/unsorted"; "$BIN" import "$D/unsorted" "$D/uc"; "$BIN" run "$D/uc" "$I" "$D/ut" --kernels; python3 "$T/compare.py" "$D/larql" "$D/ut" --bits | grep "  p "; rm -r "$D/unsorted" "$D/uc" "$D/ut"
fi
echo "== A2, bytes of every file"; python3 "$T/corrupt_container.py" "$BIN" "$D/container" "$D/corrupt" > "$D/corrupt.txt" || { echo "A2 DID NOT PASS"; FAIL=1; }; grep "^BAD" "$D/corrupt.txt" || true; tail -1 "$D/corrupt.txt"
echo "== X4, controls: each must FAIL G2 or G3"; mkdir "$D/controls"; python3 "$T/$C" "$Q/artifact" "$D/controls"
for c in "$D"/controls/*; do "$BIN" import "$c" "$D/ctl"; "$BIN" run "$D/ctl" "$I" "$D/trace" > /dev/null; echo "-- $(basename "$c")"; cmp_ "$Q/native" "$D/trace" | tail -2; rm -r "$D/ctl" "$D/trace"; done; rm -r "$D/controls"
[ -z "$FAIL" ]
