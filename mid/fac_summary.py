"""Summary of mid/factored.py: per arm mean [min,max] over partitions; paired differences."""
import json, sys
import numpy as np
r = json.load(open(sys.argv[1]))
rows = {(x["arm"], x["n"], x["partition"]): x for x in r["rows"]}
parts = sorted(set(x["partition"] for x in r["rows"])); arms = list(dict.fromkeys(x["arm"] for x in r["rows"]))
sizes = sorted(set(x["n"] for x in r["rows"]))
for metric in ("acc", "trace", "type", "dir", "dir_given_type", "src_given_type"):
    print(f"\n{metric} (held-out families, {len(parts)} partitions)")
    for a in arms:
        line = f"  {a:8s}"
        for n in sizes:
            v = np.array([rows[(a, n, p)].get(metric, np.nan) for p in parts])
            line += f"   n={n}: {np.nanmean(v):.3f} [{np.nanmin(v):.2f},{np.nanmax(v):.2f}]"
        print(line)
rng = np.random.default_rng(0)
print("\npaired differences (partition bootstrap 95%)")
for metric in ("acc", "dir", "src_given_type", "type"):
    for A, B in (("fac-emb", "emb"), ("fac-lr", "lr"), ("fac-emb", "lr")):
        for n in sizes:
            if (A, n, parts[0]) not in rows or (B, n, parts[0]) not in rows:
                continue
            d = np.array([rows[(A, n, p)].get(metric, np.nan) - rows[(B, n, p)].get(metric, np.nan) for p in parts])
            d = d[~np.isnan(d)]
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"  {metric:15s} n={n:<5d} {A:8s} - {B:4s} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] wins {(d > 0).sum()}/{len(d)}")
