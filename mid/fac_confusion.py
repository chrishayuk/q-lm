"""Type confusions on held-out families (pooled over partitions), for one arm at one n."""
import json, sys, os
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learn import Arm, Base, FacArm, factorise, gold_entities, gold_frames
from families import gen, partition
kind, n, P = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
base = Base(); conf = Counter(); ex = {}
for part in range(P):
    tr, te = partition(part)
    pool = gen(tr, 1000, f"fam-train:{part}")
    test = gen(te, 400, f"fam-test:{part}", frozenset("\n".join(p["lines"]) for p in pool))
    arm = (FacArm if kind.startswith("fac") else Arm)(kind, base).fit(pool[:n])
    for p in test:
        r = arm.solve(p); ge = gold_entities([p])
        for (toks, emap, _, g), fr in zip(gold_frames(p, lambda t: t in ge), r["frames"]):
            gf, pf = factorise(g), factorise(fr)
            key = (gf["type"] + ("/" + gf["dir"] if "dir" in gf else "") + ("/" + gf["src"] if "src" in gf else ""),
                   pf["type"] + ("/" + pf["dir"] if "dir" in pf else "") + ("/" + pf["src"] if "src" in pf else ""))
            if key[0] != key[1]:
                conf[key] += 1; ex.setdefault(key, Counter())[" ".join(toks)] += 1
tot = sum(conf.values())
print(f"{kind} n={n}, {P} partitions: {tot} wrong sentences")
for k, v in conf.most_common(14):
    print(f"{v:5d} ({v / tot:.0%})  gold {k[0]:16s} -> {k[1]:16s}  e.g. {ex[k].most_common(1)[0][0]}")
