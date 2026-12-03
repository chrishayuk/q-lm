"""QLM-WORKING-GRAPH-001 stage 1, revision 2 (docs/qlm-working-graph-001-plan.md):
working-graph operations selected by their gain on top of the full model.

- The full model (v2 + B3 + D at N sentences) is frozen: its probability of every
  token of the selection stories is read from a dump made by
  `composite.py data/ts-sel N ... --dump` (rows 1000-2999 of data/ts-sel/dev.txt,
  whole training stories from sentence 300,000 onward, never seen by the model).
- A candidate's distribution is mixed with that probability, one weight per
  position bucket, fitted by EM on rows 1000-1999; its gain is the drop in bits
  on rows 2000-2999.
- Every candidate at a pass reads only original features and earlier passes'
  writes, and nothing reads its own writes during its scoring, so all of a
  pass's candidates are scored in one walk with the earlier passes computed once
  (exact; checked against wgraph.Graph with --check).
- Lifts are counted on the same sample composite.py uses (the first WG_STORIES
  stories of the first 90% of the N training sentences).

    python3 -I -u v4/select2.py SEL_DIR N DUMP greedy|beam [frozen] [--check]
"""
import collections, math, os, sys, time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "v2"))
sys.path.insert(0, here)
import core, wgraph

args = sys.argv[1:]
CHECK = "--check" in args
args = [x for x in args if x != "--check"]
d, n, dump, mode = args[0], int(args[1]), args[2], args[3]
frozen = len(args) > 4 and args[4] == "frozen"
BEAM, MAX_PASSES, MIN_GAIN = (1, 8, 0.001) if mode == "greedy" else (4, 3, 0.001)

core.setup(d, n)
V, END, wid, dev = core.V, core.END, core.wid, core.dev
hard, C, _ = core.learn(np.arange(V), 256, 1)  # composite.py's classes[0]
cls = lambda w: int(hard[w]) if w < len(hard) else -1
uni = collections.Counter(w for s in core.enc for w in s + [END])
N = sum(uni.values())
p_uni = lambda w: (uni[w] + 0.01) / (N + 0.01 * (V + 1))  # composite.py's Model(None, enc).p_uni

ids_train = [int(x) for x in open(f"{d}/train.txt.story")][:n]
cut = int(0.9 * len(core.enc))
sample = wgraph.stories_of(core.enc[:cut], ids_train[:cut])[: int(os.environ.get("WG_STORIES", 300))]

# Selection rows: sentences 1000-2999 of the selection dev file, grouped by story.
sid = [int(x) for x in open(f"{d}/dev.txt.story")]
base = {}
for line in open(dump):
    i, t, p = line.split()
    base[(int(i), int(t))] = float(p)
stories = []  # each: list of (row i, token ids + END)
for i in range(1000, 3000):
    seq = [wid[w] for w in dev[i]] + [END]
    if stories and sid[i] == sid[i - 1] and stories[-1][-1][0] == i - 1:
        stories[-1].append((i, seq))
    else:
        stories.append([(i, seq)])
assert all((i, t) in base for st in stories for i, seq in st for t in range(len(seq))), "dump does not cover the rows"
assert all(st[0][0] in (1000, 2000) or sid[st[0][0]] != sid[st[0][0] - 1] for st in stories)
bucket = lambda t: min(t, 6)


def candidates(p):
    qt = list(wgraph.ORIGINAL) + [f"p{j}" for j in range(1, p)]
    kt = list(wgraph.ORIGINAL) + ([] if frozen else [f"p{j}b" for j in range(1, p)])
    return [(q, k) for q in qt for k in kt if not (q in ("ps", "ss") and k in ("ps", "ss"))]


def count_lifts(ops, lifts, cands):
    """wgraph.count_lift for every candidate, sharing one walk (earlier passes run once)."""
    hits = {c: collections.Counter() for c in cands}
    trials = {c: collections.Counter() for c in cands}
    for story in sample:
        g = wgraph.Graph(ops, lifts, cls, frozen)
        toks = [t for s in story for t in s + [END]]
        for t, tok in enumerate(toks):
            if t >= 2:
                g.run()
                qn = len(g.nodes) - 1
                for (q, k) in cands:
                    qf = g.nodes[qn]["f"].get(q, {})
                    if not qf:
                        continue
                    h, tr = hits[(q, k)], trials[(q, k)]
                    for nn in range(qn):
                        succ = g.nodes[nn]["succ"]
                        for kv, kw in g.nodes[nn]["f"].get(k, {}).items():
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


def cand_probs(ops, lifts, cands, clifts):
    """Per candidate, its probability of every selection token, from one shared walk.
    Matches WGComp.probs_ctx with the candidate as the final pass."""
    out = {c: [] for c in cands}
    for story in stories:
        g = wgraph.Graph(ops, lifts, cls, frozen)
        for i, seq in story:
            for t, tok in enumerate(seq):
                if g.nodes:
                    g.run()  # earlier passes (their writes are what candidates may read)
                    for c in cands:
                        addr = g.address(len(ops) + 1, c[0], c[1], clifts[c])
                        e, tot = collections.defaultdict(float), 0.0
                        for nn, s in addr.items():
                            y = g.nodes[nn]["succ"]
                            if y is not None:
                                e[y] += s
                                tot += s
                        pg = (e.get(tok, 0.0) + wgraph.BETA * p_uni(tok)) / (tot + wgraph.BETA)
                        out[c].append((i, t, max(pg, 1e-12)))
                else:
                    for c in cands:
                        out[c].append((i, t, max(p_uni(tok), 1e-12)))
                g.add(tok, END)
    return out


def mix_bits(rows):
    """rows: (i, t, p_graph). Bucketed 2-component EM on rows 1000-1999; bits on 2000-2999."""
    lam = np.full(7, 0.1)
    fit = [(bucket(t), base[(i, t)], pg) for i, t, pg in rows if i < 2000]
    for _ in range(40):
        acc, cnt = np.zeros(7), np.zeros(7)
        for b, pb, pg in fit:
            r = lam[b] * pg / (lam[b] * pg + (1 - lam[b]) * pb)
            acc[b] += r
            cnt[b] += 1
        lam = np.where(cnt > 0, acc / np.maximum(cnt, 1), lam)
    ev = [(bucket(t), base[(i, t)], pg) for i, t, pg in rows if i >= 2000]
    with_ = -sum(math.log2(lam[b] * pg + (1 - lam[b]) * pb) for b, pb, pg in ev) / len(ev)
    return with_, lam


ev_tokens = [(i, t) for (i, t) in base if 2000 <= i < 3000]
base_bits = -sum(math.log2(base[k]) for k in ev_tokens) / len(ev_tokens)
print(f"{d} n={n} {mode}{' frozen' if frozen else ''}: lifts on {len(sample)} training stories; "
      f"{sum(len(s) for s in stories)} selection sentences in {len(stories)} stories; "
      f"full model alone on the scoring stories {base_bits:.4f} bits ({len(ev_tokens)} tokens)")

if CHECK:
    # The shared walk against wgraph.Graph, one candidate at a time, on 3 stories, at
    # pass 2 after (w, w) and at pass 3 after (w, w) + (p1, w): the candidates that read
    # written features, current-node (p1, p2) and backward (p1b, p2b), included.
    stories, sample = stories[:3], sample[:20]
    worst = 0.0
    for ops0, cs in ((["w:w"], ["p1:w", "p1:p1b", "w:p1b", "c:p1b", "w:w"]),
                     (["w:w", "p1:w"], ["p2:w", "p2:p2b", "p2:p1b", "p1:p2b", "w:p2b", "p1:p1b"])):
        ops0 = [tuple(o.split(":")) for o in ops0]
        cs = [tuple(c.split(":")) for c in cs]
        assert all(c in candidates(len(ops0) + 1) for c in cs)
        l0 = []
        for j, (q, k) in enumerate(ops0):
            l0.append(wgraph.count_lift(sample, ops0[:j], l0[:j], q, k, cls, END))
        cl = count_lifts(ops0, l0, cs)
        shared = cand_probs(ops0, l0, cs, cl)
        for c in cs:
            assert cl[c] == wgraph.count_lift(sample, ops0, l0, c[0], c[1], cls, END), f"lift mismatch {c}"
            assert cl[c], f"no lifts for {c}: the path is not exercised"
            ref = []
            for story in stories:
                g = wgraph.Graph(ops0 + [c], l0 + [cl[c]], cls, frozen)
                for i, seq in story:
                    for t, tok in enumerate(seq):
                        dd = g.dist(p_uni) if g.nodes else {"__rest__": 1.0}
                        ref.append(max(dd.get(tok, dd["__rest__"] * p_uni(tok)), 1e-12))
                        g.add(tok, END)
            assert len(ref) == len(shared[c])
            w_ = max(abs(a_[2] - b_) / b_ for a_, b_ in zip(shared[c], ref))
            moved = sum(abs(a_[2] - p_uni(seq_tok)) > 1e-12 for a_, seq_tok in zip(shared[c], [tk for st in stories for _, sq in st for tk in sq]))
            print(f"  after {ops0}: {c} {len(cl[c])} lifts, {moved} of {len(ref)} predictions differ from the unigram, worst relative difference {w_:.1e}")
            worst = max(worst, w_)
    print(f"CHECK: lifts identical; worst relative difference in probabilities {worst:.1e}")
    sys.exit(0 if worst < 1e-9 else 1)

t0 = time.time()
beam = [((), (), base_bits)]
best = ((), (), base_bits)
for p in range(1, MAX_PASSES + 1):
    ext = []
    for ops, lifts, bits in beam:
        cs = candidates(p)
        t1 = time.time()
        cl = count_lifts(list(ops), list(lifts), cs)
        pr = cand_probs(list(ops), list(lifts), cs, cl)
        for c in cs:
            b, lam = mix_bits(pr[c])
            ext.append((ops + (c,), lifts + (cl[c],), b))
            print(f"    pass {p} after {list(ops) or 'nothing'}: ({c[0]}, {c[1]}) {b:.4f} (gain {bits - b:+.4f} over its parent, "
                  f"{base_bits - b:+.4f} over the full model), {len(cl[c])} lifts, weights {' '.join(f'{x:.3f}' for x in lam)}")
        print(f"  pass {p} after {list(ops) or 'nothing'}: {len(cs)} candidates, {time.time() - t1:.0f}s")
    ext.sort(key=lambda x: x[2])
    if mode == "greedy":
        top = ext[0]
        if beam[0][2] - top[2] < MIN_GAIN:
            print(f"  pass {p}: best {list(top[0])} {top[2]:.4f} gains {beam[0][2] - top[2]:.4f} < {MIN_GAIN}; stop")
            break
        beam = [top]
    else:
        beam = ext[:BEAM]
    for e in beam:
        if best[2] - e[2] >= MIN_GAIN:  # a longer composition must beat the best by 0.001 (ties go to the shorter)
            best = e
    print(f"  pass {p} kept: " + "; ".join(f"{list(o)} {b:.4f}" for o, _, b in beam) + f" ({time.time() - t0:.0f}s)")
print(f"selected: {'+'.join(q + ':' + k for q, k in best[0])} {best[2]:.4f} (full model alone {base_bits:.4f}, gain {base_bits - best[2]:.4f}); {time.time() - t0:.0f}s")
