# usage: sh v6/blindprep.sh GENDIR OUTDIR SEED arm1 arm2 ...  -> blind dir + reader dirs in OUTDIR/readers/r1, r2
G=$1; O=$2; SEED=$3; shift 3
mkdir -p $O/in
for a in "$@"; do python3 -c "
import json
with open('$O/in/$a.jsonl','w') as fh:
  for l in open('$G/$a.jsonl'):
    r=json.loads(l); fh.write(json.dumps({'gen':[s.split() for s in r['sentences']],'prompt_index':r['row'],'seed':r['seed'],'prompt_text':r['prompt']})+'\n')"; done
python3 v6/blind.py prep $O/in $O/blind "$@" --seed $SEED
rm -rf $O/readers; mkdir -p $O/readers/r1 $O/readers/r2
cp $O/blind/stories.txt $O/readers/r1/stories.txt; cp $O/blind/stories-reversed.txt $O/readers/r2/stories.txt
cp $O/blind/INSTRUCTIONS.md $O/readers/r1/; cp $O/blind/INSTRUCTIONS.md $O/readers/r2/
