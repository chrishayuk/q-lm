"""Leave-families-out summary: per arm, mean over partitions [min, max]; paired arm differences with
a partition-level bootstrap 95% interval (10,000 resamples, rng 0)."""
import json, sys
from collections import defaultdict
import numpy as np
r = json.load(open(sys.argv[1]))
acc = defaultdict(dict)
for x in r["rows"]:
    acc[(x["split"], x["arm"], x["n"])][x["partition"]] = x["acc"]
parts = sorted(set(x["partition"] for x in r["rows"]))
arms = list(dict.fromkeys(x["arm"] for x in r["rows"]))
sizes = sorted(set(x["n"] for x in r["rows"]))
print(f"partitions: {len(parts)}; families per kind: {r['families']}")
for sp in ("heldfam", "trainfam"):
    print(f"\n{sp}: exact-answer accuracy, mean over partitions [min, max]")
    print(f"{'arm':9s}" + "".join(f"{'n=%d' % n:>22s}" for n in sizes))
    for a in arms:
        cells = []
        for n in sizes:
            v = np.array([acc[(sp, a, n)][p] for p in parts if p in acc[(sp, a, n)]])
            cells.append(f"{v.mean():.3f} [{v.min():.2f},{v.max():.2f}]")
        print(f"{a:9s}" + "".join(f"{c:>22s}" for c in cells))
rng = np.random.default_rng(0)
pairs = [("lr+base", "lr"), ("nb+base", "nb"), ("emb", "lr"), ("read", "emb"), ("ctx", "emb"), ("read", "lr+base"), ("ctx", "lr+base")]
print("\nheldfam paired differences (A - B), partition bootstrap 95%")
for n in sizes:
    for A, B in pairs:
        if (("heldfam", A, n) not in acc) or (("heldfam", B, n) not in acc):
            continue
        d = np.array([acc[("heldfam", A, n)][p] - acc[("heldfam", B, n)][p] for p in parts])
        bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  n={n:<5d} {A:8s} - {B:8s} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  wins {int((d > 0).sum())}/{len(d)}")
