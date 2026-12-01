"""Per-pattern frame accuracy on a split: which unseen phrasings fail, and as what."""
import json, random, sys, os
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learn import Arm, Base, load, gold_entities, gold_frames, abstract, unit_qs

data, split, kind, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
base = Base()
pool = load(f"{data}/train.jsonl")[:4000]
arm = Arm(kind, base).fit(random.Random(f"0:{n}").sample(pool, n))
objs = set(t for p in load(f"{data}/{split}.jsonl") for u in p["units"] for t in u.split() if t.endswith("s"))
stat = defaultdict(Counter)
for p in load(f"{data}/{split}.jsonl")[:500]:
    r = arm.solve(p); ge = gold_entities([p]); gold = gold_frames(p, lambda t: t in ge)
    for g, f in zip(gold, r["frames"]):
        pat = " ".join("<O>" if t in ("apples","cookies","balls","flowers","stickers","toys","cars","rocks","shells") else t for t in g[0])
        pat = pat.replace("her", "<P>").replace("his", "<P>")
        stat[pat]["n"] += 1; stat[pat]["ok"] += g[3] == f
        if g[3] != f:
            stat[pat][f"gold {g[3]}  PRED {f}"] += 1
for pat, c in sorted(stat.items(), key=lambda x: x[1]["ok"] / x[1]["n"]):
    print(f"{c['ok']}/{c['n']}  {pat}")
    for k, v in c.most_common(4):
        if k.startswith("gold"):
            print("      ", v, k)
