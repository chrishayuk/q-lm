"""Phrasing adaptation: base training stories + k stories from the `templates` split.

Scores: the remaining `templates` stories (adapted phrasings), `templates2` (still unseen) and `iid`
(retention of the trained phrasings). Training-set contamination of `templates` is deliberate and
stated; `templates2` stays clean.
    python3 mid/adapt.py data/mid/math001 OUT.json
"""
import json, random, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learn import Arm, Base, load
from run001 import evaluate
D, out = sys.argv[1], sys.argv[2]
base = Base()
pool = load(f"{D}/train.jsonl")[:4000]
tmpl = load(f"{D}/templates.jsonl")
t2 = load(f"{D}/templates2.jsonl")[:500]
iid = load(f"{D}/iid.jsonl")[:500]
rows = []
for n in (100, 1000):
    for k in (0, 1, 2, 5, 10, 20, 50):
        for seed in range(3):
            rng = random.Random(f"adapt:{seed}:{n}:{k}")
            sub = rng.sample(pool, n)
            idx = set(rng.sample(range(len(tmpl)), k))
            add = [tmpl[i] for i in sorted(idx)]
            rest = [p for i, p in enumerate(tmpl) if i not in idx][:500]
            for kind in ("nb", "nb+base", "lr", "lr+base"):
                arm = Arm(kind, base).fit(sub + add)
                for name, te in (("templates_rest", rest), ("templates2", t2), ("iid", iid)):
                    m = evaluate(arm, te); m.update(arm=kind, n=n, k=k, seed=seed, split=name, fit_cpu=arm.fit_cpu)
                    rows.append(m)
        print(n, k, flush=True)
json.dump(dict(base=base.id, rows=rows), open(out, "w"), indent=0)
