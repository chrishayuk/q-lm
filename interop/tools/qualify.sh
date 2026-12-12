#!/bin/sh
# All gates for one model. usage: qualify.sh CHECKPOINT NAME WORK_DIR DENY_DIR   (binaries built; DENY_DIR is made unreadable to the interpreter)
CK=$1; N=$2; W=$3; DENY=$4; T=$(cd "$(dirname "$0")" && pwd); I=$T/../inputs.json; P=$T/../portable/target/release/qlm-portable-experiment; NB=$T/../native/target/release
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1; D=$W/$N; rm -rf "$D"; mkdir -p "$D"; set -e
printf '(version 1)(allow default)(deny network*)(deny file-read* (subpath "%s"))' "$DENY" > "$D/deny.sb"; iso() { sandbox-exec -f "$D/deny.sb" "$@"; }
python3 "$T/export.py" "$CK" "$D/artifact"; "$P" seal "$D/artifact/manifest.json"; grep '"id"' "$D/artifact/manifest.json"
iso cat "$CK/manifest.json" > /dev/null 2>&1 && { echo "isolation is not working"; exit 1; } || echo "source checkpoint unreadable to the interpreter: confirmed"
"$NB/reference" "$CK" "$I" "$D/native"
cmp_() { python3 "$T/compare.py" "$@" "--inputs=$I"; }
echo "== portable interpreter (G2 G3 G4)"; iso "$P" run "$D/artifact" "$I" "$D/portable"; iso "$P" changes "$D/artifact" "$I" "$D/native/changes.json" "$D/answers.json"; cmp_ "$D/native" "$D/portable" "$D/answers.json"
iso "$P" run "$D/artifact" "$I" "$D/again"; cmp "$D/portable/data.bin" "$D/again/data.bin" && cmp "$D/portable/index.jsonl" "$D/again/index.jsonl" && echo "  G7 PASS: identical bytes"; rm -r "$D/again"
echo "== numpy interpreter (second implementation)"; iso python3 "$T/interp.py" "$D/artifact" "$I" "$D/numpy"; cmp_ "$D/native" "$D/numpy"; rm -r "$D/numpy"
for n in 1 2; do echo "== native kernels, $n thread(s) (G5)"; RAYON_NUM_THREADS=$n iso "$NB/lowered" "$D/artifact" "$I" "$D/lowered"; cmp_ "$D/native" "$D/lowered" --bits; rm -r "$D/lowered"; done
echo "== corruptions (G6)"; python3 "$T/corrupt.py" "$P" "$D/artifact" "$D/corrupt" > "$D/corrupt.txt" || true; tail -1 "$D/corrupt.txt"
echo "== controls: each must FAIL G2 or G3"; mkdir "$D/controls"; python3 "$T/controls.py" "$D/artifact" "$D/controls"
for c in "$D"/controls/*; do "$P" seal "$c/manifest.json"; "$P" run "$c" "$I" "$D/ctl"; echo "-- $(basename "$c")"; cmp_ "$D/native" "$D/ctl" | tail -2; rm -r "$D/ctl"; done
"$P" run "$D/artifact" "$I" "$D/ctl" --no-reset; echo "-- state not reset"; cmp_ "$D/native" "$D/ctl" | tail -2; rm -r "$D/ctl" "$D/controls"
