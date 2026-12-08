"""PRE-01E/F paired analysis: per item, TRUE>X indicator under each context condition minus the original order.
    python3 v6/pre01_paired.py FILE.jsonl ..."""
import json, os, sys
import numpy as np
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
by = {}
for r in rows:
    by.setdefault(r["arm"], {}).setdefault(r["ctx"], {})[(r["story"], r["t"])] = np.array(r[os.environ.get("KEY", "pmi")])
for arm, d in by.items():
    if "orig" not in d:
        continue
    keys = sorted(d["orig"])
    for kind, i in (("LATER", 1), ("PAST", 2), ("OTHER", 3)):
        o = np.array([d["orig"][k][0] > d["orig"][k][i] for k in keys], float)
        line = f"{arm:12s} TRUE>{kind:5s} orig {o.mean():.3f}"
        for m in ("shuf", "rev", "last"):
            if m in d:
                x = np.array([d[m][k][0] > d[m][k][i] for k in keys], float); df = x - o
                line += f" | {m} {x.mean():.3f} (Δ {df.mean():+.3f}±{df.std(ddof=1) / np.sqrt(len(df)):.3f})"
        print(line)
