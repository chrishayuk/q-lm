"""EXPLORATORY (2026-12-07, QLM-ARCH-002): what does the entity-matched read (ARCH-001's `ent`, `ent2`) cost or gain on
TinyStories? Paired per-token bits on TinyStories DEV stories (data/ts/dev.txt, stories whose first line index >= 3000,
the first ARCH_STORIES of them; sentences with out-of-vocabulary words are skipped in every condition alike).
Every condition shares the base model's state; only the added read differs. Next-token bits of every word and END.
Memory for the entity read: all earlier sentences of the story (the window read keeps its 3).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch001 as A1  # noqa: E402

GM, G3, D, index = A1.GM, A1.G3, A1.D, A1.index
N = int(os.environ.get("ARCH_STORIES", "120"))
GAINS = [float(g) for g in os.environ.get("ARCH_GAINS", "0.5,1,2").split(",")]

lines = open("data/ts/dev.txt").read().splitlines()
sid = [int(x) for x in open("data/ts/dev.txt.story")]
stories = {}
for i, (l, s) in enumerate(zip(lines, sid)):
    stories.setdefault(s, []).append((i, l))
picked = [v for v in stories.values() if v[0][0] >= 3000][:N]


def parts(ctx, prefix_ids):
    """the base state's pieces at the next position: x (before the read), r (the window read), ent reads."""
    GM.reset()
    for s in ctx:
        GM.push(A1.ids(s))
    seq = list(prefix_ids) + [G3.V]
    F, X = GM._state(seq)
    t = len(seq) - 1
    h = GM.hist[::-1]
    toks = np.concatenate([z[0] for z in h]) if h else np.zeros(0, dtype=np.int64)
    dist = np.concatenate([np.full(len(z[0]), d) for d, z in enumerate(h)]) if h else np.zeros(0, dtype=np.int64)
    sums = [z[1] for z in h] if GM.use_t else []
    r = A1.HH.read_one(GM.st, F["X0"][t, D:], toks, dist, sums, GM.VP, G3.EMB)
    e1 = A1.ent_read(ctx, list(prefix_ids)) if ctx else np.zeros(D)
    e2 = A1.ent_read(ctx, list(prefix_ids), gain_hops=(1, 2)) if ctx else np.zeros(D)
    return X[t].copy(), r, e1, e2


def out_lp(x, r):
    x = x.copy()
    x[D:2 * D] += r
    s_ = (x - GM.mu) / GM.sd
    x[:GM.DO] += ((s_ @ GM.th["P"]) * (s_ @ GM.th["R"])) @ GM.th["O"]
    z = x @ GM.st["W"][:-1] + GM.st["W"][-1]
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def main():
    conds = ["base"] + [f"ent x{g:g}" for g in GAINS] + [f"ent2 x{g:g}" for g in GAINS]
    bits = {c: [] for c in conds}
    ctxpos = {c: [] for c in conds}  # tokens with at least one earlier sentence
    for story in picked:
        ctx = []
        for _, line in story:
            ws = line.split()
            if any(w not in index for w in ws):
                ctx.append(line) if False else None
                continue
            ids = A1.ids(line)
            targets = ids + [G3.V]
            for t in range(len(targets)):
                x, r, e1, e2 = parts(ctx, ids[:t])
                y = targets[t]
                res = {"base": out_lp(x, r)[y]}
                for g in GAINS:
                    res[f"ent x{g:g}"] = out_lp(x, r + g * e1)[y]
                    res[f"ent2 x{g:g}"] = out_lp(x, r + g * e2)[y]
                for c in conds:
                    b = -res[c] / np.log(2)
                    bits[c].append(b)
                    if ctx:
                        ctxpos[c].append(b)
            ctx.append(line)
    base, bctx = np.array(bits["base"]), np.array(ctxpos["base"])
    print(f"stories {len(picked)}, tokens {len(base)} ({len(bctx)} with earlier sentences); base {base.mean():.4f} bits/token")
    for c in conds[1:]:
        d, dc = np.array(bits[c]) - base, np.array(ctxpos[c]) - bctx
        print(f"{c:9s} all {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f}   with context {dc.mean():+.4f} ± "
              f"{dc.std(ddof=1) / np.sqrt(len(dc)):.4f} bits/token")


if __name__ == "__main__":
    main()
