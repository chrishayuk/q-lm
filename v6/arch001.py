"""EXPLORATORY (2026-12-07, QLM-ARCH-001): where does binding fail in dv3-ro100k, and what would fix it?

Frozen reference: dv3-ro100k (G3 sentence model H2xL+R, distance-aware 3-sentence story read, INT, readout refitted on
~100k sentences; runs/explore/bnd005-dv3-ro100k.npz), run by the numpy GenModel (no engine story cache).

DEV probe only (BENCH-001's sealed BIND-T is not used here): entity pools are the DEV half of BIND-T's pools.json, with
templates that BIND-T does not use. Every item has a twin asking about the other entity with the same two options, so a
model that ignores who is asked scores 50% and margin 0. Classes:
  COPY   "{a} sat in the {x} ."                                    -> "{a} slept in the"        x | y (y absent)
  LOC    "{a} sat in the {x} . {b} sat in the {y} ."               -> "{a} slept in the"        x | y
  CARRY  "{a} has the {o1} . {b} has the {o2} . {a} sat in the {x} . {b} sat in the {y} ."
                                                                     -> "the {o1} stayed in the" x | y   (two hops)
  ATTR   "{a} has a {c1} {o} . {b} has a {c2} {o} ."               -> "{a} likes the"           c1 | c2

Interventions at the cloze position (the read's output r is added to the state's second block, as in GenModel):
  base      the model as is
  oval      r + VP[gold]                 oracle VALUE: is the answer expressible through the read's value pathway?
  osent     r replaced by the mean value of the supporting sentence's words (oracle SENTENCE address)
  ent       r + gain * (entity-matched read): sentences weighted by exact identity overlap of SALIENT words between the
            query prefix and each sentence (salience: readout-bias rarity, parameter-free; identity: word equality, a
            graph match), values as the model's own VP (I + M_d)
  ent2      two successive reads: the sentences found by read 1 supply the salient words of read 2's query (a
            contextual state transition: what was retrieved becomes what is looked for)
Reported: accuracy, pair accuracy, mean margin (nats).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_argv = sys.argv
sys.argv = [sys.argv[0]]
import gen003 as G3  # noqa: E402
import hist as HH  # noqa: E402
sys.argv = _argv

STATE = os.environ.get("ARCH_STATE", "runs/explore/bnd005-dv3-ro100k.npz")
vocab = open(os.path.join(G3.FRCK, "vocab.txt")).read().splitlines()
index = {w: i for i, w in enumerate(vocab)}
GM = HH.GenModel(G3, "H2xL+R", STATE, "runs/explore/bnd001-PREV@H2xLR.npy", len(vocab))
D = G3.D
POOLS = json.load(open(os.path.expanduser("~/chris-source/qlm-bench-artifacts/sealed/bind-t/pools.json")))["dev"]
COLORS = "red blue green yellow pink purple white black brown orange".split()
BIAS = GM.st["W"][-1][:len(vocab)]
SAL = BIAS.max() - BIAS  # rarity (readout-bias proxy for -log p(w)); words every sentence shares cancel in the softmax


def ids(s):
    return [index[w] for w in s.split()]


def items(rng, n):
    out = []
    N, P, O = POOLS["names"], POOLS["places"], POOLS["objects"]
    for k in range(n):
        a, b = rng.choice(N, 2, replace=False)
        x, y = rng.choice(P, 2, replace=False)
        o1, o2 = rng.choice(O, 2, replace=False)
        c1, c2 = rng.choice(COLORS, 2, replace=False)
        out.append(("COPY", k, [f"{a} sat in the {x} ."], f"{a} slept in the", x, y, 0))
        out.append(("COPY", k, [f"{a} sat in the {y} ."], f"{a} slept in the", y, x, 0))
        f = [f"{a} sat in the {x} .", f"{b} sat in the {y} ."]
        if rng.random() < 0.5:
            f = f[::-1]
        out.append(("LOC", k, f, f"{a} slept in the", x, y, f.index(f"{a} sat in the {x} .")))
        out.append(("LOC", k, f, f"{b} slept in the", y, x, f.index(f"{b} sat in the {y} .")))
        h = [f"{a} has the {o1} .", f"{b} has the {o2} ."]
        m = [f"{a} sat in the {x} .", f"{b} sat in the {y} ."]
        if rng.random() < 0.5:
            m = m[::-1]
        ctx = h + m
        out.append(("CARRY", k, ctx, f"the {o1} stayed in the", x, y, ctx.index(f"{a} sat in the {x} .")))
        out.append(("CARRY", k, ctx, f"the {o2} stayed in the", y, x, ctx.index(f"{b} sat in the {y} .")))
        o = o1
        f = [f"{a} has a {c1} {o} .", f"{b} has a {c2} {o} ."]
        if rng.random() < 0.5:
            f = f[::-1]
        out.append(("ATTR", k, f, f"{a} likes the", c1, c2, f.index(f"{a} has a {c1} {o} .")))
        out.append(("ATTR", k, f, f"{b} likes the", c2, c1, f.index(f"{b} has a {c2} {o} .")))
    return out


def content(s):
    return [w for w in ids(s) if w < len(vocab) and vocab[w] != "."]


def value(toks, d):
    """the model's value of tokens said d sentences back (d clipped to the read's window)."""
    d = min(d, GM.win - 1)
    v = GM.VP[toks].mean(0)
    return v + v @ GM.st["M"][d]


def ent_read(ctx, prefix_words, gain_hops=(1,), tau=1.0):
    """sentence weights from salient-word identity overlap with the query; hops: successive reads."""
    sents = [content(s) for s in ctx]
    q = {w: SAL[w] for w in prefix_words if w < len(vocab)}
    w_all = np.zeros(len(sents))
    for hop in range(max(gain_hops)):
        m = np.array([sum(q.get(w, 0.0) for w in set(s)) for s in sents])
        wt = np.exp(tau * (m - m.max())) * (m > 0)
        wt = wt / wt.sum() if wt.sum() > 0 else wt
        if hop + 1 in gain_hops:
            w_all += wt
        # the state transition: what read `hop` found becomes what read `hop + 1` looks for
        q2 = dict(q)
        for i, s in enumerate(sents):
            for w in set(s):
                if SAL[w] > 0:
                    q2[w] = q2.get(w, 0.0) + wt[i] * SAL[w]
        q = q2
    r = np.zeros(D)
    for i, s in enumerate(sents):
        if w_all[i] > 0:
            r += w_all[i] * value(np.array(s), len(sents) - 1 - i)
    return r


def logp(ctx, prefix, extra=None, replace=None):
    GM.reset()
    for s in ctx:
        GM.push(ids(s))
    seq = ids(prefix) + [G3.V]
    F, X = GM._state(seq)
    t = len(seq) - 1
    x = X[t].copy()
    h = GM.hist[::-1]
    toks = np.concatenate([z[0] for z in h]) if h else np.zeros(0, dtype=np.int64)
    dist = np.concatenate([np.full(len(z[0]), d) for d, z in enumerate(h)]) if h else np.zeros(0, dtype=np.int64)
    sums = [z[1] for z in h] if GM.use_t else []
    r = HH.read_one(GM.st, F["X0"][t, D:], toks, dist, sums, GM.VP, G3.EMB)
    if replace is not None:
        r = replace
    if extra is not None:
        r = r + extra
    x[D:2 * D] += r
    s_ = (x - GM.mu) / GM.sd
    x[:GM.DO] += ((s_ @ GM.th["P"]) * (s_ @ GM.th["R"])) @ GM.th["O"]
    z = x @ GM.st["W"][:-1] + GM.st["W"][-1]
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def run(n=60, gains=(1.0, 3.0)):
    rng = np.random.default_rng(20261207)
    its = items(rng, n)
    res = {}
    for cls, k, ctx, prefix, ans, foil, sup in its:
        a, f = index[ans], index[foil]
        conds = {"base": {}, "oval": {"extra": GM.VP[a]},
                 "osent": {"replace": value(np.array(content(ctx[sup])), len(ctx) - 1 - sup)}}
        pw = ids(prefix)
        for g in gains:
            conds[f"ent x{g:g}"] = {"extra": g * ent_read(ctx, pw)}
            conds[f"ent2 x{g:g}"] = {"extra": g * ent_read(ctx, pw, gain_hops=(1, 2))}
        for c, kw in conds.items():
            lp = logp(ctx, prefix, **kw)
            res.setdefault((cls, c), []).append((k, lp[a] - lp[f]))
    out = {}
    for (cls, c), v in sorted(res.items()):
        m = np.array([x[1] for x in v])
        pairs = {}
        for k, x in v:
            pairs.setdefault(k, []).append(x > 0)
        out[f"{cls} {c}"] = {"acc": float((m > 0).mean()), "pair": float(np.mean([all(p) for p in pairs.values()])),
                             "margin": float(m.mean()), "se": float(m.std(ddof=1) / np.sqrt(len(m)))}
        print(f"{cls:6s} {c:10s} acc {out[f'{cls} {c}']['acc']:.3f} pair {out[f'{cls} {c}']['pair']:.3f} "
              f"margin {m.mean():+.2f} ± {out[f'{cls} {c}']['se']:.2f}", flush=True)
    return out


if __name__ == "__main__":
    for w in POOLS["names"] + POOLS["places"] + POOLS["objects"] + COLORS + "sat slept has likes stayed".split():
        assert w in index, w
    o = run(int(os.environ.get("ARCH_N", "60")))
    os.makedirs("docs/tables/explore", exist_ok=True)
    json.dump(o, open(os.environ.get("ARCH_OUT", "docs/tables/explore/arch-001.json"), "w"), indent=1)
