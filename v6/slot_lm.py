"""EXPLORATORY (overnight 2026-12-03, ENTITY-SLOT-001 on natural stories): do v6/entity_slots.py's entity slots help
prediction on real story text, on top of the cache? One parameter, fitted on dev 0-999 stories; select read.
Per sentence of a story: slots and their attention-attached evidence from the story's EARLIER sentences
(v6/entity_slots.py slots_of); at each position, the active-slot distribution from the current sentence prefix
(v6/entity_slots.py route: the most recent slot mention, overridden by confident later pronoun-like evidence; uniform
with neither); logits z_cache + beta * slot_bump (active slot's evidence and the slot word itself up, the other slots'
down). Model: 100k H1@10 with the dev-fitted cache + trigger (v6/gen_bind.py's cache arm).
Readings: select bits vs cache; on targets that are slot words (names), on pronoun-like evidence words, and others.
Usage: python3 v6/slot_lm.py. Output: docs/tables/explore/slot-lm.json.
Prototype status: mechanism prototype; entity slots on natural text -> not ported; parity: none."""
import json, math, os, sys

import numpy as np
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
ES = os.path.join(HERE, "entity_slots.py")
G5 = {"__file__": ES, "__name__": "entity_slot_defs"}
exec(compile(open(ES).read().split("\nitems = [json.loads(l)")[0], ES, "exec"), G5)
slots_of, route, ci, si, IX, vocab, e, END, G3 = (G5[k] for k in ("slots_of", "route", "ci", "si", "IX", "vocab", "e", "END", "G3"))
M, PMI, np_pairs, is_stop, V1 = G3["M"], G3["PMI"], G3["np_pairs"], G3["is_stop"], G3["V1"]
bc, bs, bt = G3["bc"], G3["bs"], G3["bt"]


def chunks_of(split):
    if split == "sel":
        rows = [tuple(map(int, l.split("\t")[:3])) for l in open("data/ts/story001/select-chunks.tsv").read().splitlines()[1:]]
        return rows, e.sel, 1000
    rows = [tuple(map(int, l.split("\t"))) for l in open("data/ts/story001/prompts.tsv").read().splitlines() if not l.startswith("#")]
    return rows, e.fit, 0


def table(split):
    rows, sents, l0 = chunks_of(split)
    out = []
    for ci_, (story, first, n) in enumerate(rows):
        lines = [first + k - l0 for k in range(n) if 0 <= first + k - l0 < len(sents)]
        S = [list(sents[li]) for li in lines]
        Z = M["seqs"](S, np_pairs(S))
        off = np.cumsum([0] + [len(s) for s in S])
        hist = {}
        for k, s in enumerate(S):
            ctx = [[vocab[w] for w in S_ if w != END] for S_ in S[:k]]
            slots = slots_of(ctx) if ctx else {}
            trig = [w for w in hist if not is_stop[w]]
            bump = np.zeros(V1)
            if hist:
                ws = np.fromiter(hist.keys(), int, len(hist))
                bump[ws] = np.where(is_stop[ws], bs, bc) * np.log1p(np.fromiter(hist.values(), float, len(hist)))
            if trig:
                bump += bt * np.asarray(PMI[trig].mean(0)).ravel()
            for t in range(len(s)):
                y = s[t]
                zc = Z[off[k] + t] + bump
                zc = zc - zc.max()
                sb = np.zeros(V1)
                if slots:
                    a = route(slots, s[:t])
                    for kk, ak in a.items():
                        mine = set(slots[kk]) | {kk}
                        others = set().union(*[set(v) | {k2} for k2, v in slots.items() if k2 != kk]) - mine if len(slots) > 1 else set()
                        sb[list(mine)] += ak
                        if others:
                            sb[list(others)] -= ak
                nz = np.flatnonzero(sb)
                out.append((ci_, y, zc, sb[nz], nz, y in ci, y in si, len(slots)))
            for w in s:
                if w != END:
                    hist[w] = hist.get(w, 0) + 1
    return out


def bits(T, beta):
    o = np.empty(len(T))
    for i, (_, y, zc, sv, nz, *_r) in enumerate(T):
        if len(nz) == 0 or beta == 0:
            o[i] = (np.logaddexp.reduce(zc) - zc[y]) / math.log(2)
            continue
        z = zc.copy()
        z[nz] += beta * sv
        o[i] = (np.logaddexp.reduce(z) - z[y]) / math.log(2)
    return o


TF, TS = table("fit"), table("sel")
o = minimize_scalar(lambda b: float(bits(TF, b).mean()), bounds=(0, 4), method="bounded")
beta = float(o.x)
b0, b1 = bits(TS, 0.0), bits(TS, beta)
d = b1 - b0
g = np.array([t[0] for t in TS])
isslot = np.array([t[5] for t in TS])
isev = np.array([t[6] for t in TS])
hasslots = np.array([t[7] > 0 for t in TS])


def boot(x, gg, n=5000):
    ug, inv = np.unique(gg, return_inverse=True)
    s, c = np.bincount(inv, x), np.bincount(inv)
    r = np.random.default_rng(0)
    bs_ = []
    for _ in range(n):
        k = r.integers(0, len(ug), len(ug))
        bs_.append(s[k].sum() / c[k].sum())
    return [float(x.mean()), float(np.quantile(bs_, 0.025)), float(np.quantile(bs_, 0.975))]


res = {"note": __doc__.split("\n")[0], "beta_dev": beta, "dev_bits": [float(bits(TF, 0.0).mean()), float(o.fun)], "select_bits": [float(b0.mean()), float(b1.mean())],
       "change": {"overall": boot(d, g), "targets that are slot words": boot(d[isslot], g[isslot]), "pronoun-like evidence words": boot(d[isev & ~isslot], g[isev & ~isslot]),
                  "other words": boot(d[~isslot & ~isev], g[~isslot & ~isev]), "positions with slots": boot(d[hasslots], g[hasslots])},
       "share_positions_with_slots": float(hasslots.mean())}
json.dump(res, open("docs/tables/explore/slot-lm.json", "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)
