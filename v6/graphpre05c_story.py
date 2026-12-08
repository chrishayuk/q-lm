"""GRAPH-PRE-05C story identity (automatic, no narrative rule): per generated story,
  carry   the fraction of generated sentences that share at least one content word with the prompt
  names   the fraction of the prompt's named entities (words after "named", plus capitalised-in-source unavailable:
          the corpus is lower-cased, so "named X" only) that recur anywhere in the generation
  novel   the mean fraction of a generated sentence's content words never seen in the prompt or earlier generation
    python3 v6/graphpre05c_story.py runs/graphpre/gen-*.jsonl"""
import json, sys
import numpy as np
# archgen.FUNC (copied: importing archgen loads the research model)
FUNC = set("the a an and to was he she it they of in his her said is with on for that had were at you i but so be not "
           "very then one day their them we me my up all too could would did do saw went time , . ! ? \" '".split())


def cw(s):
    return {w for w in s.split() if w not in FUNC and w.isalpha()}


for f in sys.argv[1:]:
    carry, names, novel = [], [], []
    for l in open(f):
        r = json.loads(l); P = cw(" ".join(r["prompt"])); seen = set(P)
        toks = " ".join(r["prompt"]).split()
        nm = {toks[i + 1] for i, w in enumerate(toks[:-1]) if w == "named"}
        carry.append(np.mean([bool(cw(s) & P) for s in r["gen"]]))
        if nm:
            g = " ".join(r["gen"]).split(); names.append(np.mean([n in g for n in nm]))
        nv = []
        for s in r["gen"]:
            c = cw(s)
            if c:
                nv.append(len(c - seen) / len(c))
            seen |= c
        novel.append(np.mean(nv) if nv else 0.0)
    print(f"{f.rsplit('/', 1)[-1]:28s} carry {np.mean(carry):.3f}±{np.std(carry) / np.sqrt(len(carry)):.3f} "
          f"names {np.mean(names):.3f} (n {len(names)}) novel {np.mean(novel):.3f}")
