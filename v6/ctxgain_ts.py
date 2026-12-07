"""EXPLORATORY (2026-12-07 overnight, QLM-CTX-TS-001): in-domain context use on TinyStories development stories.

BENCH-001's context-use measure on our own data: for each story (dev.txt stories whose first sentence is at index
>= 3000, so never the early-stopping rows 0-999; 3 to 12 sentences), the LAST sentence is scored
  own    after the story's own earlier sentences,
  other  after the earlier sentences of the next selected story (a fixed derangement: story i takes story i+1's),
  none   with no earlier sentences.
Reported: per-token nats of the last sentence under each, earlier_gain = own - other (BENCH-001's 'earlier' swap), and
whole-story bits per token (own context throughout: the in-domain perplexity, END included).
Backends: an engine checkpoint dir (qlm.load, story_session: story memory on) or a research state through
v6/research_backend.py. Same tokens for both (dev.txt is already tokenised).

    QLM_REPR=<engine> python3 v6/ctxgain_ts.py --engine ckpt/...      |  --research runs/explore/bnd005-dv3.npz [--noread]
Prototype status: evaluation only."""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--engine")
ap.add_argument("--research")
ap.add_argument("--spec", help="engine candidate spec (v6/engine_candidate.py)")
ap.add_argument("--bind", action="store_true", help="research state uses the binding read (v6/hist_bind.py)")
ap.add_argument("--noread", action="store_true")
ap.add_argument("--stories", type=int, default=300)
ap.add_argument("--out", required=True)
A = ap.parse_args()
sys.path.insert(0, HERE)

if A.spec:
    from engine_candidate import build

    M, ENG, _ = build(A.spec)
    END, index = M.END, M.index

    def session():
        return ENG.story_session(4096, None)
    name = A.spec
elif A.engine:
    import qlm

    M = qlm.load(os.path.join(ROOT, A.engine), offline=True)
    END, index = M.END, M.index

    def session():
        return M.engine.story_session(4096, None)
    name = A.engine
else:
    from research_backend import ResearchBackend

    be = ResearchBackend(A.research, read=not A.noread, bind=A.bind)
    END, index = be.END, be.index

    def session():
        return be.session(4096)
    name = be.checkpoint_id

unk = index.get("<unk>")
lines = open(os.path.join(ROOT, "data/ts/dev.txt")).read().splitlines()
sid = [int(x) for x in open(os.path.join(ROOT, "data/ts/dev.txt.story"))]
stories = {}
for i, (l, s) in enumerate(zip(lines, sid)):
    stories.setdefault(s, []).append(i)
sel = [v for v in stories.values() if v[0] >= 3000 and 3 <= len(v) <= 12][:A.stories]
toks = lambda i: [index.get(w, unk) for w in lines[i].split()]  # noqa: E731


def run(ctx_rows, last_row):
    """(nats of each token of the context, nats of each token of the last sentence, END included)."""
    s = session()
    cn = []
    for r in ctx_rows:
        for t in toks(r) + [END]:
            cn.append(-s.push(int(t)))
    ln = [-s.push(int(t)) for t in toks(last_row) + [END]]
    return cn, ln


res = {"own": [], "other": [], "none": []}
story_nats, story_toks = 0.0, 0
for k, v in enumerate(sel):
    other = sel[(k + 1) % len(sel)]
    cn, ln = run(v[:-1], v[-1])
    story_nats += sum(cn) + sum(ln)
    story_toks += len(cn) + len(ln)
    res["own"].append(np.mean(ln))
    res["other"].append(np.mean(run(other[:-1], v[-1])[1]))
    res["none"].append(np.mean(run([], v[-1])[1]))
    if k % 50 == 0:
        print(k, {a: round(float(np.mean(b)), 4) for a, b in res.items()}, flush=True)
o, x, z = (np.array(res[c]) for c in ("own", "other", "none"))
out = {"note": __doc__.split("\n")[0], "model": name, "stories": len(sel),
       "last_sentence_nats_per_token": {"own": float(o.mean()), "other": float(x.mean()), "none": float(z.mean())},
       "earlier_gain_nats_per_token": float((x - o).mean()), "earlier_gain_se": float((x - o).std(ddof=1) / np.sqrt(len(o))),
       "gain_vs_none": float((z - o).mean()),
       "story_bits_per_token": story_nats / story_toks / np.log(2), "story_ppl": float(np.exp(story_nats / story_toks)),
       "tokens": story_toks}
json.dump(out, open(os.path.join(ROOT, A.out), "w"), indent=1)
print(json.dumps(out, indent=1))
