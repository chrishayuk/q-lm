"""EXPLORATORY (2026-12-07, QLM-ARCH-007): why TinyStories does not pay for entity-addressed copying. For the round-2
configuration hops 1, gamma 1 (kv, recency 0.5, cache on), split the per-token bits change on the 100 dev stories by
whether the target word was boosted (s > 0) and by the boosted set's probability under the model."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ARCH_TOPK", "0")
from eptr_backend import EptrBackend  # noqa: E402

be = EptrBackend("docs/tables/explore/candidates/ekv-h1-g1.json")
lines = open("data/ts/dev.txt").read().splitlines()
sid = [int(x) for x in open("data/ts/dev.txt.story")]
stories = {}
for i, (l, s) in enumerate(zip(lines, sid)):
    stories.setdefault(s, []).append((i, l))
picked = [" ".join(l for _, l in v) for v in stories.values() if v[0][0] >= 3000][:100]
rows = []
for text in picked:
    ids = be.encode(text)
    s = be.session(len(ids) + 2)
    for t in ids:
        lp0 = np.asarray(s.inner.next_log_probs())
        sc = s._copy()
        if sc is not None:
            sc = sc[: len(lp0)].copy()
            if be.kv and s.cur:
                pass  # _copy applies kv already
            z = lp0 + be.gamma * sc
            lp1 = z - (z.max() + np.log(np.exp(z - z.max()).sum()))
            pS = float(np.exp(lp0)[sc > 0].sum())
            rows.append((sc[t] > 0, (lp0[t] - lp1[t]) / np.log(2), pS))
        s.inner.push_unscored(int(t))
        s._advance(t)
r = np.array([(a, b, c) for a, b, c in rows], dtype=float)
hit, d, pS = r[:, 0] > 0, r[:, 1], r[:, 2]
print(f"positions with a boost: {len(r)}; target boosted at {hit.mean():.3f} of them")
print(f"bits change: boosted targets {d[hit].mean():+.3f} (n {hit.sum()}), other targets {d[~hit].mean():+.3f} (n {(~hit).sum()})")
print(f"model's probability of the boosted set: mean {pS.mean():.3f}; of which the target's share when boosted "
      f"{np.mean([1.0]) if False else float('nan')}")
print(f"net per boosted position {d.mean():+.4f} bits; break-even hit rate {(-d[~hit].mean()) / (d[hit].mean() - d[~hit].mean()):.3f}")
