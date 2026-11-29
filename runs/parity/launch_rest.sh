#!/bin/zsh
# BLOCK-PARITY-001 revision 2, step 4: launched only after the pipeline check passes and every finished Q-LM checkpoint qualified.
cd ~/chris-source/esoteric/q-lm
PY=/Users/christopherhay/chris-source/qlm/.venv/bin/python
PIPE_OUT=/private/tmp/claude-501/-Users-christopherhay-chris-source-esoteric/206ed9a0-0efb-4435-a36b-fe5c5c0aeb07/scratchpad/pipeline-1k $PY -E -P -u v6/parity_analysis.py --pipeline 1k | tail -3 | tee runs/parity/pipeline-1k.out
grep -q "PIPELINE CHECK PASSED" runs/parity/pipeline-1k.out || { echo "GATE FAILED: pipeline check"; exit 1; }
if grep -l '"result": "FAILED"' docs/tables/ckpt-fblock-*-m2.txt docs/tables/ckpt-fblock-F[01]-*.txt 2>/dev/null | grep -v "F[01]-1k.txt\b" | grep -q .; then echo "GATE FAILED: a Q-LM qualification failed"; exit 1; fi
echo "gates passed at $(date -u +%FT%TZ); launching the remaining transformer jobs" | tee -a runs/parity/progress.log
cat runs/parity/tf_jobs_rest.txt | xargs -P 3 -I{} ./runs/parity/tf_one.sh "{}" > runs/parity/tf_rest.out 2>&1
echo "transformer jobs finished at $(date -u +%FT%TZ): $(ls data-ts/*-sel-*-s*.tok.npy | wc -l | tr -d ' ') dumps" | tee -a runs/parity/progress.log
while pgrep -f "fblock_ckpt.py ckpt/" >/dev/null; do sleep 60; done
for c in ckpt/fblock-F0-10k ckpt/fblock-F1-10k ckpt/fblock-F2-10k-m2 ckpt/fblock-F3-10k-m2 ckpt/fblock-F0-100k ckpt/fblock-F1-100k ckpt/fblock-F2-100k-m2 ckpt/fblock-F3-100k-m2 ckpt/fblock-F3-100k-w32-m2 ckpt/fblock-F3-100k-ml40k-m2; do
  n=$(basename $c); N=$(echo $n | sed -E 's/.*-(10k|100k).*/\1/; s/^10k$/10000/; s/^100k$/100000/')
  [ -f runs/parity/$n.tok.npy ] || $PY -E -P -u v6/tokdump.py $c data-ts $N runs/parity/$n >> runs/parity/progress.log 2>&1
done
echo "all dumps at $(date -u +%FT%TZ); ready for the frozen analysis (step 5); confirm5 stays sealed" | tee -a runs/parity/progress.log
