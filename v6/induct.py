"""EXPLORATORY (2026-12-07, QLM-ARCH-009): induction copy. At position t, every earlier position j whose preceding
tokens match the current suffix (length L = 1, 2, 3+) proposes the token that followed it, tokens[j+1]. That is an
associative (graph) match over the token history, with no learned representation. Each candidate x gets the feature
f(x) = (longest match L, rare(x)). The log-linear re-weighting is
lp'(x) = lp(x) + g[f(x)] - log Z, where g has 6 gains fitted by maximum likelihood on TinyStories dev.
That is the pre-training objective; nothing is fitted on any benchmark.
Collect once with the frozen engine, then fit and evaluate offline.
    python3 v6/induct.py SPEC.json OUT.npz"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from engine_candidate import CandidateBackend
import lamdev as LD  # noqa: E402  (LAMBADA dev rows)

be = CandidateBackend(sys.argv[1]); M = be.model
lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
st = {}
for i, (s, l) in enumerate(zip(sid, lines)):
    st.setdefault(s, []).append((i, l))
ts = [" ".join(l for _, l in v) for v in st.values() if v[0][0] >= 3000][:100]
W = be.engine  # noqa
b = None


def cands(toks, t):
    """{x: (L, dist)}: candidates proposed by matches of the suffix ending at t-1."""
    out = {}
    last = toks[t - 1]
    for j in range(t - 2, -1, -1):
        if toks[j] != last or j + 1 >= t:
            continue
        L = 1
        while L < 3 and j - L >= 0 and toks[j - L] == toks[t - 1 - L]:
            L += 1
        x = toks[j + 1]
        if x not in out or out[x][0] < L:
            out[x] = (L, t - 1 - j)
    return out


def collect(text, every=True):
    toks = be.encode(text)
    s = be.session(len(toks) + 8)
    recs = []
    for t, y in enumerate(toks):
        if t >= 2 and (every or t == len(toks) - 1):
            lp = np.asarray(s.next_log_probs())
            c = cands(toks, t)
            top = np.argsort(-lp)[:30]
            recs.append((y, float(lp[y]), {x: (L, d, float(lp[x])) for x, (L, d) in c.items()}, [(int(i), float(lp[i])) for i in top]))
        s.push_unscored(y)
    return recs


t0 = time.time()
TS = [collect(x + " .") for x in ts]
print("TS collected", sum(map(len, TS)), "positions", round(time.time() - t0), "s", flush=True)
LA = []
for t in LD.rows:
    LA.append(collect(t, every=False)[-1:])
print("LAMBADA dev collected", round(time.time() - t0), "s", flush=True)
import pickle
pickle.dump({"TS": TS, "LA": LA, "unk": be.unk}, open(sys.argv[2], "wb"))
