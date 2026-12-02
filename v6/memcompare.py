"""QLM-BLOCK-PARITY-001 qualification: memory v1 against v2 for one arm, through the engine, on the
select split (dev 1000-2999). Per-token bits (v2 - v1: mean, quantiles, by position band), the
share of positions whose selected memory keys differ (compared by key coordinates, since v2
renumbers keys), and the memory output's change. Not a result: a qualification measurement.

    <qlm venv python> -E -P -u v6/memcompare.py CKPT_V1 CKPT_V2 DIR N
Prototype status: experiment harness; qualification: memory semantics v1 against v2 (qlm-block::memory); uses
qlm-block::model.
"""
import json, math, os, sys

import numpy as np
import qlm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "..", "v2"))
import ckpt  # noqa: E402
import core  # noqa: E402

c1, c2, DDIR, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
core.setup(DDIR, N)
(_, a1, v), (_, a2, _) = ckpt.load(c1), ckpt.load(c2)
m1, m2 = qlm.BlockModel(c1), qlm.BlockModel(c2)
END = len(v)
d = m1.d
seqs = [[core.wid[w] for w in core.dev[i]] + [END] for i in range(1000, 3000)]
b1, b2, same, fdiff, pos = [], [], [], [], []
for s in seqs:
    o1, o2 = m1.run(s), m2.run(s)
    b1.append(-o1["logp"] / math.log(2))
    b2.append(-o2["logp"] / math.log(2))
    for t in range(len(s)):
        k1 = {tuple(a1["keys"][k]) for k in o1["memory_keys"][t]}
        k2 = {tuple(a2["keys"][k]) for k in o2["memory_keys"][t]}
        same.append(k1 == k2)
    f1, f2 = o1["states"][:, -d:], o2["states"][:, -d:]
    fdiff.append(np.linalg.norm(f2 - f1, axis=1) / np.maximum(np.maximum(np.linalg.norm(f1, axis=1), np.linalg.norm(f2, axis=1)), 1e-12))  # symmetric: v1 outputs can be ~0
    pos += list(range(len(s)))
b1, b2, same, fdiff, pos = np.concatenate(b1), np.concatenate(b2), np.array(same), np.concatenate(fdiff), np.array(pos)
dd = b2 - b1
res = {"v1": c1, "v2": c2, "tokens": len(dd), "bits_v1": float(b1.mean()), "bits_v2": float(b2.mean()), "mean_v2_minus_v1": float(dd.mean()),
       "quantiles_v2_minus_v1": {q: float(np.quantile(dd, q)) for q in (0.01, 0.1, 0.5, 0.9, 0.99)},
       "by_position": {k: float(dd[m].mean()) for k, m in (("0-1", pos <= 1), ("2-4", (pos >= 2) & (pos <= 4)), ("5+", pos >= 5))},
       "positions_with_different_selected_keys": float(1 - same.mean()),
       "memory_output_relative_change": {"median": float(np.median(fdiff)), "p90": float(np.quantile(fdiff, 0.9))},
       "K_v1": int(len(a1["keys"])), "K_v2": int(len(a2["keys"])), "tau_v1": float(a1["tau"][0]), "tau_v2": float(a2["tau"][0])}
print(json.dumps(res))
