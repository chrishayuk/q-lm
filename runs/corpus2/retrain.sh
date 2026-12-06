#!/bin/sh
# QLM-CORPUS-002 (2026-12-06): controlled retraining on the corrected corpus (data/ts2, a symlink to
# ~/chris-source/training-corpus/pretrain/data/tinystories-v2; generator training-corpus/pretrain/tinystories/prep.py).
#
# The research scripts hardcode data/ts, ckpt/, runs/explore/ and docs/tables/ relative to their own location, so the
# v2 run happens in a SHADOW ROOT (runs/corpus2/root, git-ignored): v6/ there is a directory of symlinks to the
# unchanged scripts, and data/ts, runs/explore, docs/tables are its own real directories. No v1 artifact is written.
#
# Two tiers:
#   tail  (run today)  The learned TAIL of the strongest architecture refitted on v2 text, with the v1 representations
#         HELD FIXED and declared: embeddings, HMM, FR attention p and FR readout W (copies of the v1 files), and the v1
#         text-derived constants of that parameterisation (START embedding row, static role table TP, H1/K4
#         standardisation; runs/corpus2/v1-consts.npz, applied by recorded patches to lcurve.py and coop_attn.py; a third
#         relaxes qexp.py's assertion on the size of v1's select set, which is loaded for group masks and not scored).
#         Both arms of the comparison then share every representation stage and differ ONLY in the text the tail was
#         learned from: H2x -> H2xL (100k sentences) -> +R (readout refit, 30k) -> PREV -> PQC -> INT.
#         The v1 comparator is the existing v1 model (same recipe; v1 wall times in the stage comments).
#         Stages are DEADLINE-BOUNDED to fit one 3-hour session; a stage stopped by its deadline is recorded as such in
#         its JSON ("stop"), and compared with v1's recorded trajectory at the same iteration.
#   full  (NOT run today: about 12 h at 8 threads by the v1 records) Every representation stage re-estimated on v2 text.
#         The commands are listed at the end, as recovered from the v1 records; stages marked (?) could not be
#         established exactly.
#
#   sh runs/corpus2/retrain.sh setup            build the shadow root
#   sh runs/corpus2/retrain.sh tail [STAGE...]  run the tail stages in order (default: H2x H2xL H2xL+R PREV PQC INT), stopping at
#                                               a failure. Stage deadlines (minutes, INCLUDING each stage's set-up) are M_H2x,
#                                               M_H2xL, M_R, M_PREV, M_PQC, M_INT; H2x's start also runs gen003's parity check.
#                                               The deadline clock includes each stage's set-up (several minutes under
#                                               load; about 15 for H2xL's 100k frame), so pad the minutes. INIT_H2xL=H2xL
#                                               resumes H2xL from its own saved state.
#   sh runs/corpus2/retrain.sh full             print the full-rebuild commands (does not run them)
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
ROOT="$REPO/runs/corpus2/root"
LOGS="$REPO/runs/corpus2/logs"
export QLM_REPR="${QLM_REPR:-/private/tmp/claude-501/s/563689119057/scratchpad/ext-plan2}"
T="${CORPUS2_THREADS:-4}"
export OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T VECLIB_MAXIMUM_THREADS=$T RAYON_NUM_THREADS=$T
export QLM_V1_CONSTS="$REPO/runs/corpus2/v1-consts.npz"
FR="ctx100k-ro30000-H1@3+K4@3-coopFR"

setup() {
  # the v1 constants, from the v1 FR checkpoint's arrays (gen003's parity check then asserts that the numpy frame on
  # v2 text equals the engine's FR states to 1e-9, i.e. that the v1 parameterisation is reproduced exactly)
  [ -f "$QLM_V1_CONSTS" ] || python3 - "$REPO/ckpt/$FR/arrays" "$QLM_V1_CONSTS" <<'PY' || exit 1
import sys
import numpy as np
L = lambda n: np.load(f"{sys.argv[1]}/{n}.npy").astype(np.float64)
np.savez(sys.argv[2], EMB=L("ein"), TP=L("k4_table") @ L("k4_p"), H1MU=L("h1_mu"), H1S=float(L("h1_scl")[0]), K4MU=L("k4_mu"), K4S=float(L("k4_scl")[0]))
PY
  mkdir -p "$ROOT/v6" "$ROOT/data/ts/story001" "$ROOT/runs/explore" "$ROOT/runs/day100k" "$ROOT/docs/tables/explore" "$ROOT/docs/stories" "$ROOT/ckpt" "$LOGS"
  for d in v2 v3 v4 v5 tools; do [ -e "$ROOT/$d" ] || ln -s "$REPO/$d" "$ROOT/$d"; done
  for f in "$REPO"/v6/*.py; do b=$(basename "$f"); [ -e "$ROOT/v6/$b" ] || ln -s "$f" "$ROOT/v6/$b"; done
  # the recorded patches (runs/corpus2/patch-*.diff); everything else in v6 is the unchanged script
  rm -f "$ROOT/v6/lcurve.py" "$ROOT/v6/coop_attn.py" "$ROOT/v6/qexp.py"
  python3 - "$REPO" "$ROOT" <<'PY'
import sys
repo, root = sys.argv[1], sys.argv[2]
s = open(f"{repo}/v6/lcurve.py").read()
a = 'EMB = np.vstack([E, np.zeros((1, args.d)), st / np.linalg.norm(st)])  # words, END, START\n'
assert s.count(a) == 1
s = s.replace(a, a + 'if os.environ.get("QLM_V1_CONSTS"):  # QLM-CORPUS-002 tail: v1 representations held fixed\n    EMB = np.load(os.environ["QLM_V1_CONSTS"])["EMB"]\n')
open(f"{root}/v6/lcurve.py", "w").write(s)
s = open(f"{repo}/v6/coop_attn.py").read()
a = 'VAL = np.hstack([EMB, NORM["K4"][1] * TP])'
assert s.count(a) == 1
s = s.replace(a, 'if os.environ.get("QLM_V1_CONSTS"):  # QLM-CORPUS-002 tail: v1 representations held fixed\n    _c = np.load(os.environ["QLM_V1_CONSTS"])\n    TP = _c["TP"]\n    NORM = {"H1": (_c["H1MU"], float(_c["H1S"])), "K4": (_c["K4MU"], float(_c["K4S"]))}\n' + a)
open(f"{root}/v6/coop_attn.py", "w").write(s)
s = open(f"{repo}/v6/qexp.py").read()
a = "        assert len(pos) == 25865\n"  # the size of v1's select group masks (v2's dev text differs; select is not scored here)
assert s.count(a) == 1
open(f"{root}/v6/qexp.py", "w").write(s.replace(a, '        assert len(pos) == 25865 or os.environ.get("QLM_V1_CONSTS")  # QLM-CORPUS-002: v2 dev text\n'))
PY
  [ $? -eq 0 ] || exit 1
  diff "$REPO/v6/lcurve.py" "$ROOT/v6/lcurve.py" > "$REPO/runs/corpus2/patch-lcurve.diff"
  diff "$REPO/v6/coop_attn.py" "$ROOT/v6/coop_attn.py" > "$REPO/runs/corpus2/patch-coop_attn.diff"
  diff "$REPO/v6/qexp.py" "$ROOT/v6/qexp.py" > "$REPO/runs/corpus2/patch-qexp.diff"
  # v2 text (the corrected corpus) and files derived from it
  for f in train.txt train.txt.story dev.txt dev.txt.story vocab.txt; do cp "$REPO/data/ts2/$f" "$ROOT/data/ts/$f"; done
  head -100000 "$ROOT/data/ts/train.txt" > "$ROOT/data/ts/train-100000.txt"
  python3 - "$ROOT" <<'PY'
import sys
root = sys.argv[1]
sid = [int(x) for x in open(f"{root}/data/ts/dev.txt.story")]
first, n = {}, {}
for i, s in enumerate(sid):
    first.setdefault(s, i)
    n[s] = n.get(s, 0) + 1
with open(f"{root}/data/ts/story001/prompts.tsv", "w") as f:  # v6/story001.py's format: dev stories wholly within dev 0-999
    f.write("# story\tfirst_line\tn_sentences\n")
    f.writelines(f"{s}\t{first[s]}\t{n[s]}\n" for s in sorted(first) if first[s] + n[s] <= 1000)
PY
  # v1 artifacts HELD FIXED in the tail tier (copies; declared in the header). The lexicons are measurement-only.
  cp "$REPO/data/ts/embed-100000-svd-64.npz" "$REPO/data/ts/hmm-100000-50.npz" "$ROOT/data/ts/"
  cp "$REPO/data/ts/story001/lexicons.json" "$ROOT/data/ts/story001/"
  cp "$REPO/runs/explore/coop100k-FR-p.npy" "$REPO/runs/explore/coop100k-FR-W.npy" "$REPO/runs/explore/ctx100k-ro30000-H1@3+K4@3-W.npy" "$ROOT/runs/explore/"
  cp "$REPO/runs/day100k/BCh-p.npy" "$ROOT/runs/day100k/"
  for c in fblock-F1-100k "$FR" "$FR-story" "$FR-story-open"; do [ -e "$ROOT/ckpt/$c" ] || ln -s "$REPO/ckpt/$c" "$ROOT/ckpt/$c"; done  # read-only
  echo "shadow root ready: $ROOT"
}

# stage NAME SECONDS command...   (bounded; a log per stage; the status is recorded and a failure stops the run)
stage() {
  name=$1; secs=$2; shift 2
  echo "=== $name: start $(date -u +%FT%TZ)" | tee -a "$LOGS/status.log"
  t0=$(date +%s)
  ( cd "$ROOT" && nice -n 5 perl -e 'alarm shift; exec @ARGV' "$secs" "$@" ) > "$LOGS/$name.log" 2>&1
  st=$?
  echo "=== $name: exit $st after $(( $(date +%s) - t0 )) s at $(date -u +%FT%TZ)" | tee -a "$LOGS/status.log"
  [ $st -eq 0 ] || { echo "STOPPED at $name"; exit $st; }
}
dl() { python3 -c "import time; print(time.time() + 60 * $1)"; }  # a deadline N minutes from now (epoch seconds)
bd() { echo $(( $1 * 60 + 1200 )); }                                # the process bound: the deadline plus 20 minutes

tail_stage() {
  case $1 in
    check)  # the numpy frame on v2 text reproduces the engine's FR states exactly (so the v1 parameterisation is held)
      stage check 1500 python3 v6/gen003.py check ;;
    H2x)    # v1: `python3 v6/gen003.py frozen H2x` with GEN003_LAMBDA_dV=1e-6 GEN003_LAMBDA_V2=1e-6; 1,656 s, best iteration 30, dev 4.3468
      GEN003_LAMBDA_dV=1e-6 GEN003_LAMBDA_V2=1e-6 GEN003_DEADLINE=$(dl ${M_H2x:-24}) stage H2x $(bd ${M_H2x:-24}) python3 v6/gen003.py frozen H2x ;;
    H2xL)   # v1: GEN003_NRO=100000 GEN003_INIT=H2x, same penalties; 4,047 s, best iteration 60, dev 4.2482
      GEN003_NRO=100000 GEN003_INIT=${INIT_H2xL:-H2x} GEN003_LAMBDA_dV=1e-6 GEN003_LAMBDA_V2=1e-6 GEN003_DEADLINE=$(dl ${M_H2xL:-50}) stage H2xL $(bd ${M_H2xL:-50}) python3 v6/gen003.py frozen H2xL ;;
    H2xL+R) # v1: `python3 v6/gen003.py refit H2xL` (readout refit on 30k); stopped by its deadline at 546 iterations, 3,240 s, dev 4.2287
      GEN003_DEADLINE=$(dl ${M_R:-35}) stage H2xL+R $(bd ${M_R:-35}) python3 v6/gen003.py refit H2xL ;;
    PREV)   # v1: BND_BASE=H2xL+R v6/bnd001.py PREV; 321 s, best iteration 25, dev 4.1594
      BND_BASE=H2xL+R BND_DEADLINE=$(dl ${M_PREV:-12}) stage PREV $(bd ${M_PREV:-12}) python3 v6/bnd001.py PREV ;;
    PQC)    # v1: BND_BASE=H2xL+R v6/bnd002.py PQC; 827 s, best iteration 55, dev 4.1289
      BND_BASE=H2xL+R BND_DEADLINE=$(dl ${M_PQC:-17}) stage PQC $(bd ${M_PQC:-17}) python3 v6/bnd002.py PQC ;;
    INT)    # v1: v6/blk001.py INT (rank 32); 2,114 s, best iteration 85, dev 4.0489
      BLK_DEADLINE=$(dl ${M_INT:-27}) stage INT $(bd ${M_INT:-27}) python3 v6/blk001.py INT ;;
    *) echo "unknown tail stage $1"; exit 2 ;;
  esac
}

case $1 in
  setup) setup ;;
  tail) shift; [ -d "$ROOT/v6" ] || setup
        for s in ${@:-H2x H2xL H2xL+R PREV PQC INT}; do tail_stage "$s"; done
        echo "tail complete at $(date -u +%FT%TZ)" | tee -a "$LOGS/status.log" ;;
  full) cat <<'TXT'
FULL REBUILD on v2 text (not run on 2026-12-06; in a second shadow root without QLM_V1_CONSTS and without the v1 copies).
v1 wall times are from the v1 records (8 threads unless noted).
 1. embeddings          python3 -E -P v6/embed.py data/ts 100000 --dims 64 --svd-only            (minutes; no v1 cost record at 100k)
 2. HMM roles           python3 -I -u v5/hmm.py data/ts 100000 50 data/ts/hmm-100000-50.npz      (?) iterations = 50 by the file name; wall time not recorded
 3. F1 representation   ckpt/fblock-F1-100k (v6/fblock.py, v6/fblock_ckpt.py): lcurve.py asserts its rebuilt EMB equals this
                        checkpoint, so it must be rebuilt first                                  (?) exact command not established
 4. attention           v6/attnscale.py at 100k (U readout 563 s; 3 BC rounds, about 1,430 s each; round 3 chosen)  (?) arguments not established
 5. penalised rule      python3 v6/day100k.py --stages lam,U,BCh   -> runs/day100k/BCh-p.npy, BCh-W.npy (BCh 2,722 s + the lam fits)
 6. contextual state    CTXCELL=100k python3 v6/ctx10k.py roles H1@3            (3,425 s)
                        sh runs/explore/night3-h1k4.sh H1@3+K4@3                 (3,532 s; warm start from H1@3)
                        sh runs/explore/night3-h1k4-ro30k.sh H1@3+K4@3 ; sh runs/explore/day4-h1k4-ro30k-resume.sh   (two bounded runs, up to 10,000 s + 13,000 s)
 7. cooperative attn    sh runs/explore/day4-coop100k.sh  (COOPCELL=100k v6/coop_attn.py run; arms A0 F Fronly R FR C; bounded at 11 h)
 8. checkpoints         FR checkpoint (ctx100k-ro30000-H1@3+K4@3-coopFR), then v6/story001.py (chunks, prompts, lexicons),
                        v6/derive_story_fr.py (-story), v6/derive_story_open.py (-story-open)   (?) the FR checkpoint's derive command not established
 9. the tail            sh runs/corpus2/retrain.sh tail   (without QLM_V1_CONSTS; v1: H2x 1,656 s, H2xL 4,047 s, +R 3,240 s, PREV 321 s, PQC 827 s, INT 2,114 s)
TXT
  ;;
  *) echo "usage: sh runs/corpus2/retrain.sh setup | tail [STAGE...] | full"; exit 2 ;;
esac
