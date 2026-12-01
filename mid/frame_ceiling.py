"""Frame-inventory ceiling: the share of sentences (and stories) whose gold frame never occurs in the
training stories, which no frame classifier can produce."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learn import load, gold_entities, gold_frames
D = sys.argv[1]
tr = load(f"{D}/train.jsonl")[:4000]
F = set(g[3] for p in tr for g in gold_frames(p, lambda t, e=gold_entities([p]): t in e))
print(f"frames in train[:4000]: {len(F)}")
for sp in ["iid", "templates", "templates2", "lexical", "depth"]:
    ps = load(f"{D}/{sp}.jsonl")
    u = s = 0; U = 0; missing = {}
    for p in ps:
        ge = gold_entities([p]); gs = gold_frames(p, lambda t: t in ge)
        bad = [g for g in gs if g[3] not in F]
        U += len(gs); u += len(bad); s += bool(bad)
        for g in bad: missing[" ".join(g[0])] = g[3]
    print(f"{sp:11s} sentences with an untrained frame {u/U:.3f}; stories with one {s/len(ps):.3f}  (story-level ceiling {1-s/len(ps):.3f})")
    for k, v in list(missing.items())[:6]:
        print("     ", k, "->", v)
