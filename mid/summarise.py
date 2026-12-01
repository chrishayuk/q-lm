"""Tables from run001/adapt JSON: mean over seeds [min, max] of a metric, arm x size, per split."""
import json, sys
from collections import defaultdict
path, metric = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "acc")
splits = sys.argv[3].split(",") if len(sys.argv) > 3 else None
r = json.load(open(path))
key = "k" if "k" in r["rows"][0] else "n"
g = defaultdict(list)
for x in r["rows"]:
    if metric in x:
        g[(x["split"], x["arm"], x["n"], x.get("k"))].append(x[metric])
for sp in (splits or sorted(set(k[0] for k in g))):
    print(f"\n{sp} — {metric}")
    cols = sorted(set((k[2], k[3]) for k in g if k[0] == sp))
    hdr = "  ".join(f"{('n=%d' % c[0]) + ('' if c[1] is None else ',k=%d' % c[1]):>18s}" for c in cols)
    print(f"{'arm':10s}{hdr}")
    for arm in dict.fromkeys(k[1] for k in g if k[0] == sp):
        cells = []
        for c in cols:
            v = g.get((sp, arm, c[0], c[1]))
            cells.append(f"{sum(v)/len(v):.3f} [{min(v):.2f},{max(v):.2f}]" if v else "")
        print(f"{arm:10s}" + "  ".join(f"{c:>18s}" for c in cells))
