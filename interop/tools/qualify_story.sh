#!/bin/sh
# Gates of protocol amendment 1. and 2. usage: qualify_story.sh CHECKPOINT WORK_DIR DENY_DIR [NAME]
CK=$1; W=$2; DENY=$3; T=$(cd "$(dirname "$0")" && pwd); I=$T/../story_inputs.json; P=$T/../portable/target/release/qlm-portable-experiment; NB=$T/../native/target/release
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1; N=${4:-story}; D=$W/$N; rm -rf "$D"; mkdir -p "$D"; set -e
printf '(version 1)(allow default)(deny network*)(deny file-read* (subpath "%s"))' "$DENY" > "$D/deny.sb"; iso() { sandbox-exec -f "$D/deny.sb" "$@"; }
python3 "$T/export.py" "$CK" "$D/artifact"; "$P" seal "$D/artifact/manifest.json"; grep '"id"' "$D/artifact/manifest.json"
iso cat "$CK/manifest.json" > /dev/null 2>&1 && { echo "isolation is not working"; exit 1; } || echo "source checkpoint unreadable to the interpreter: confirmed"
"$NB/story_reference" "$CK" "$I" "$D/native"; cmp_() { python3 "$T/compare.py" "$D/native" "$@"; }
echo "== portable interpreter (G2 G3)"; iso "$P" run "$D/artifact" "$I" "$D/portable"; cmp_ "$D/portable"; iso "$P" run "$D/artifact" "$I" "$D/again"; cmp "$D/portable/data.bin" "$D/again/data.bin" && cmp "$D/portable/index.jsonl" "$D/again/index.jsonl" && echo "  G7 PASS: identical bytes"; rm -r "$D/again"
echo "== numpy interpreter"; iso python3 "$T/interp.py" "$D/artifact" "$I" "$D/numpy"; cmp_ "$D/numpy"; rm -r "$D/numpy"
echo "== native kernels where a definition has one (G5 partial, reported)"; iso "$NB/lowered" "$D/artifact" "$I" "$D/lowered" --partial; cmp_ "$D/lowered" --bits; rm -r "$D/lowered"
echo "== corruptions (G6)"; python3 "$T/corrupt.py" "$P" "$D/artifact" "$D/corrupt" > "$D/corrupt.txt" || true; tail -1 "$D/corrupt.txt"; grep BAD "$D/corrupt.txt" || true
echo "== controls: each must FAIL G2 or G3"; mkdir "$D/controls"; python3 "$T/${N}_controls.py" "$D/artifact" "$D/controls"
for c in "$D"/controls/*; do "$P" seal "$c/manifest.json"; "$P" run "$c" "$I" "$D/ctl"; echo "-- $(basename "$c")"; cmp_ "$D/ctl" | tail -2; rm -r "$D/ctl"; done
