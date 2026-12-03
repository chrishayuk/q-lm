"""QLM-WORKING-GRAPH-002 (docs/qlm-working-graph-002-plan.md): a decoder over the
accumulated graph state, and pass selection by the decoder's gain on top of the
full model.

The decoder, per feature type tau on the current node after all passes:
    P_tau(y) = sum_v w_v (C_tau[v][y] + BETA p_uni(y)) / (N_tau[v] + BETA) + (1 - sum_v w_v) p_uni(y)
counted on the decoder stories (training stories 300 to 690 at n = 10,000,
disjoint from the 300 lift stories). The full model's cached probability and
every P_tau are mixed with one weight vector per position bucket, by EM on
data/ts-sel rows 1000-1999; rows 2000-2999 score.

Modes:
  compose  passes are composed: pass p may read earlier passes' writes
  indep    R-indep: each kept operation reads original features only, never
           another's writes (more feature types, no composition)
  frozen   compose with no writes onto earlier nodes

A candidate's written feature is computed exactly as Graph.write would write it
onto the current node (a fresh type: scaled to total at most 1, top 16, >= 0.01);
nothing else reads it within its own scoring walk, so all of a pass's candidates
share one walk (checked with --check).

    python3 -I -u v4/decoder.py SEL_DIR N DUMP compose|indep|frozen [MAX_PASSES] [--check]
"""
import collections, math, os, sys, time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "v2"))
sys.path.insert(0, here)
import core, wgraph

args = sys.argv[1:]
CHECK = "--check" in args
args = [x for x in args if x not in ("--check", "--identity")]
d, n, dump, mode = args[0], int(args[1]), args[2], args[3]
MAX_PASSES = int(args[4]) if len(args) > 4 else 3
IDENTITY = "--identity" in sys.argv  # the identity-projection control: written features predict their own values
frozen = mode == "frozen"
indep = mode == "indep"
MIN_GAIN = 0.001
BETA = 1.0
NB = 7
bucket = lambda t: min(t, 6)

core.setup(d, n)
V, END, wid, dev = core.V, core.END, core.wid, core.dev
hard, C, _ = core.learn(np.arange(V), 256, 1)
cls = lambda w: int(hard[w]) if w < len(hard) else -1
uni = collections.Counter(w for s in core.enc for w in s + [END])
N = sum(uni.values())
p_uni = lambda w: (uni[w] + 0.01) / (N + 0.01 * (V + 1))

ids_train = [int(x) for x in open(f"{d}/train.txt.story")][:n]
cut = int(0.9 * len(core.enc))
all_st = wgraph.stories_of(core.enc[:cut], ids_train[:cut])
if ids_train[cut - 1] == ids_train[cut] if cut < len(ids_train) else False:
    all_st = all_st[:-1]  # the last story is cut by the 90% boundary
LIFT = int(os.environ.get("LIFT_STORIES", 300))  # WG-003 revision 2: nested lift samples
lift_st = all_st[:LIFT]
dec_st = all_st[int(os.environ.get("DEC_FROM", LIFT)):]  # decoder stories start after the lift stories (disjoint)
assert int(os.environ.get("DEC_FROM", LIFT)) >= LIFT, "decoder stories must not overlap the lift stories"
if os.environ.get("DEC_STORIES"):  # nested decoder-count samples (revision 5): the first k decoder stories
    dec_st = dec_st[: int(os.environ["DEC_STORIES"])]

sid = [int(x) for x in open(f"{d}/dev.txt.story")]
base = {}
for line in open(dump):
    i, t, p = line.split()
    base[(int(i), int(t))] = float(p)
sel = []
for i in range(1000, 3000):
    seq = [wid[w] for w in dev[i]] + [END]
    if sel and sid[i] == sid[i - 1] and sel[-1][-1][0] == i - 1:
        sel[-1].append((i, seq))
    else:
        sel.append([(i, seq)])


def written(g, c, lift):
    """The feature candidate c = (q, k) would write onto the current node (Graph.run + Graph.write)."""
    addr = g.address(0, c[0], c[1], lift)
    vt = c[2] if len(c) > 2 else "w"
    tot = sum(addr.values())
    if tot <= 0:
        return {}
    strength = tot / (tot + 1.0)
    wv = collections.defaultdict(float)
    for nn, s in addr.items():
        for v, w in (g.nodes[nn]["f"]["w"] if vt == "w" else {g.nodes[nn]["succ"]: 1.0}).items():
            wv[v] += strength * s / tot * w
    z = max(1.0, sum(wv.values()))
    sc = sorted(((v, w / z) for v, w in wv.items()), key=lambda x: -x[1])
    return {v: w for v, w in sc[: wgraph.MAX_FEAT] if w >= wgraph.PRUNE}


def walk(stories, ops, lifts, extra, rows_of):
    """Walk stories with the composed passes ops; at every position yield (key, token, feats),
    feats: type -> {value: weight} for the original types, the composed passes' writes on the
    current node, and each extra (independent or candidate) operation's write, keyed by its name."""
    for story in stories:
        g = wgraph.Graph(ops, lifts, cls, frozen)
        for key, seq in rows_of(story):
            for t, tok in enumerate(seq):
                feats = {}
                if g.nodes:
                    g.run()
                    f = g.nodes[-1]["f"]
                    for typ in list(wgraph.ORIGINAL) + [f"p{j}" for j in range(1, len(ops) + 1)]:
                        feats[typ] = f.get(typ, {})
                    for name, (c, lift) in extra.items():
                        feats[name] = written(g, c, lift)
                yield (key, t), tok, feats
                g.add(tok, END)


train_rows = lambda story: [(None, s + [END]) for s in story]
sel_rows = lambda story: story


def count_lifts(ops, lifts, cands):
    """wgraph.count_lift for each candidate (q, k) after the composed passes, in one walk."""
    hits = {c: collections.Counter() for c in cands}
    trials = {c: collections.Counter() for c in cands}
    for story in lift_st:
        g = wgraph.Graph(ops, lifts, cls, frozen)
        toks = [t for s in story for t in s + [END]]
        for t, tok in enumerate(toks):
            if t >= 2:
                g.run()
                qn = len(g.nodes) - 1
                for c in cands:
                    qf = g.nodes[qn]["f"].get(c[0], {})
                    h, tr = hits[c], trials[c]
                    for nn in range(qn):
                        succ = g.nodes[nn]["succ"]
                        for kv, kw in g.nodes[nn]["f"].get(c[1], {}).items():
                            for qv, qw in qf.items():
                                tr[(qv, kv)] += qw * kw
                                if succ == tok:
                                    h[(qv, kv)] += qw * kw
            g.add(tok, END)
    out = {}
    for c in cands:
        h, tr = hits[c], trials[c]
        h0 = sum(h.values()) / max(sum(tr.values()), 1e-12)
        out[c] = {key: ((h[key] + wgraph.ALPHA * h0) / (m + wgraph.ALPHA)) / h0 for key, m in tr.items()
                  if (h[key] + wgraph.ALPHA * h0) / (m + wgraph.ALPHA) > h0} if h0 > 0 else {}
    return out


def decoder_counts(ops, lifts, extra):
    """C[type][v][y] and N[type][v] on the decoder stories."""
    Cn = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    Nn = collections.defaultdict(collections.Counter)
    for _, tok, feats in walk(dec_st, ops, lifts, extra, train_rows):
        for typ, vals in feats.items():
            for v, w in vals.items():
                Cn[typ][v][tok] += w
                Nn[typ][v] += w
    return Cn, Nn


def decode_rows(ops, lifts, extra, Cn, Nn):
    """Per selection token: (key, bucket, [P_type(token) for each type in a fixed order])."""
    types = list(wgraph.ORIGINAL) + [f"p{j}" for j in range(1, len(ops) + 1)] + list(extra)
    rows = []
    for key, tok, feats in walk(sel, ops, lifts, extra, sel_rows):
        pu = p_uni(tok)
        ps = []
        for typ in types:
            vals = feats.get(typ, {})
            p, m = 0.0, 0.0
            ident = IDENTITY and typ not in wgraph.ORIGINAL
            for v, w in vals.items():
                # learned: what the feature value predicts; identity: the value itself, with the write's
                # weight (the stage-1 readout's mass, after the write's scaling and pruning)
                p += w * ((v == tok) if ident else (Cn[typ][v][tok] + BETA * pu) / (Nn[typ][v] + BETA))
                m += w
            ps.append(p + (1 - m) * pu)
        rows.append((key, bucket(key[1]), ps))
    return types, rows


def score(rows, cols):
    """Bucketed EM over the full model + the decoder's types in cols; bits on rows 2000-2999."""
    J = 1 + len(cols)
    W = np.full((NB, J), 1.0 / J)
    fit = [(b, np.array([base[k]] + [ps[c] for c in cols])) for k, b, ps in rows if k[0] < 2000]
    ev = [(b, np.array([base[k]] + [ps[c] for c in cols])) for k, b, ps in rows if k[0] >= 2000]
    for _ in range(40):
        acc = np.zeros((NB, J)) + 1e-9
        for b, pv in fit:
            x = pv * W[b]
            acc[b] += x / x.sum()
        W = acc / acc.sum(1, keepdims=True)
    return -sum(math.log2(max(float(W[b] @ pv), 1e-300)) for b, pv in ev) / len(ev), W


def candidates(p):
    if indep:
        qt, kt = list(wgraph.ORIGINAL), list(wgraph.ORIGINAL)
    else:
        qt = list(wgraph.ORIGINAL) + [f"p{j}" for j in range(1, p)]
        kt = list(wgraph.ORIGINAL) + ([] if frozen else [f"p{j}b" for j in range(1, p)])
    return [(q, k, v) for q in qt for k in kt if not (q in ("ps", "ss") and k in ("ps", "ss")) for v in ("w", "succ")]


ev_keys = [k for k in base if 2000 <= k[0] < 3000]
base_bits = -sum(math.log2(base[k]) for k in ev_keys) / len(ev_keys)
print(f"{d} n={n} {mode}{' identity projection' if IDENTITY else ''}: {len(lift_st)} lift stories, {len(dec_st)} decoder stories (disjoint), "
      f"{sum(len(s) for s in sel)} selection sentences; full model alone {base_bits:.4f} bits on {len(ev_keys)} scoring tokens")

if CHECK:  # the shared walk's candidate features against Graph's own write, at pass 2 after (w, w)
    lift_st, dec_st, sel = lift_st[:20], dec_st[:5], sel[:2]
    ops0 = [("w", "w")]
    l0 = [wgraph.count_lift(lift_st, [], [], "w", "w", cls, END)]
    cs = [("p1", "w", "w"), ("p1", "p1b", "succ"), ("w", "p1b", "w"), ("w", "w", "succ"), ("p1", "w", "succ")]
    cl = count_lifts(ops0, l0, sorted({c[:2] for c in cs}))
    cl = {c: cl[c[:2]] for c in cs}
    worst, nfeat = 0.0, 0
    for c in cs:
        mine = [f.get("x", {}) for _, _, f in walk(sel, ops0, l0, {"x": (c, cl[c])}, sel_rows)]
        ref = []
        for story in sel:
            g = wgraph.Graph(ops0 + [c], l0 + [cl[c]], cls, frozen)
            for _, seq in story:
                for tok in seq:
                    if g.nodes:
                        g.run()
                        ref.append(dict(g.nodes[-1]["f"].get("p2", {})))
                    else:
                        ref.append({})
                    g.add(tok, END)
        assert len(mine) == len(ref)
        for a_, b_ in zip(mine, ref):
            assert set(a_) == set(b_), f"{c}: written values differ"
            for v in a_:
                worst = max(worst, abs(a_[v] - b_[v]))
            nfeat += len(a_)
    print(f"CHECK: candidate writes match Graph.write exactly in support; worst weight difference {worst:.1e} over {nfeat} written values")
    sys.exit(0 if worst < 1e-12 else 1)

t0 = time.time()
ops, lifts, extra = [], [], {}  # composed passes; independent kept operations (indep mode)
Cn, Nn = decoder_counts(ops, lifts, extra)
types, rows = decode_rows(ops, lifts, extra, Cn, Nn)
r0_bits, W0 = score(rows, list(range(len(types))))
print(f"R0 (decoder over the original features {types}): {r0_bits:.4f} (gain {base_bits - r0_bits:+.4f} over the full model); {time.time() - t0:.0f}s")
best_bits = r0_bits
for p in range(1, MAX_PASSES + 1):
    t1 = time.time()
    cs = candidates(p)
    if indep:  # an operation already kept is not a candidate again (its feature would be counted twice)
        cs = [c for c in cs if f"x{c[0]}:{c[1]}:{c[2]}" not in extra]
    qk = sorted({c[:2] for c in cs})
    cl = count_lifts(ops, lifts, qk) if not indep else count_lifts([], [], qk)
    ext = {f"x{q}:{k}:{v}": ((q, k, v), cl[(q, k)]) for q, k, v in cs}
    allx = dict(extra, **ext)
    Cn, Nn = decoder_counts(ops, lifts, allx)
    types, rows = decode_rows(ops, lifts, allx, Cn, Nn)
    keep_cols = [j for j, t in enumerate(types) if not t.startswith("x") or t in extra]
    res = []
    for name in ext:
        b, W = score(rows, keep_cols + [types.index(name)])
        res.append((b, name))
        print(f"    pass {p}: {name[1:]} {b:.4f} (gain {best_bits - b:+.4f} over the current decoder, {base_bits - b:+.4f} over the full model), {len(ext[name][1])} lifts")
    b, name = min(res)
    print(f"  pass {p}: {len(cs)} candidates, {time.time() - t1:.0f}s")
    if best_bits - b < MIN_GAIN:
        print(f"  pass {p}: best {name[1:]} {b:.4f} gains {best_bits - b:.4f} < {MIN_GAIN}; stop")
        break
    c, lift = ext[name]
    if indep:
        extra[name] = (c, lift)
    else:
        ops.append(c)
        lifts.append(lift)
    best_bits = b
    print(f"  pass {p} kept {name[1:]}: {b:.4f} (R{p}; gain {r0_bits - b:+.4f} over R0, {base_bits - b:+.4f} over the full model)")
kept = [":".join(o) for o in ops] if not indep else [x[1:] for x in extra]
print(f"selected ({mode}): {'+'.join(kept) or 'none'}; R0 {r0_bits:.4f}; final {best_bits:.4f}; full model alone {base_bits:.4f}; {time.time() - t0:.0f}s")
