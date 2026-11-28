"""QLM-WORKING-GRAPH-003 (docs/qlm-working-graph-003-plan.md): conjunctions, a first
graph-native FFN.

Reuses v4/decoder.py's data, lifts, walks and scoring (its top part is executed
here). Arm A: the identity graph with the given addressing pass(es) (successor
values, decoded by identity) plus R0's learned original-feature decoders.

    python3 -I -u v4/conj.py SEL_DIR N DUMP OPS     e.g. OPS = w:w:succ
"""
import collections, math, os, sys, time

here = os.path.dirname(os.path.abspath(__file__))
ops_arg = sys.argv[4]
sys.argv = ["decoder.py"] + sys.argv[1:4] + ["compose"]
src = open(os.path.join(here, "decoder.py")).read()
src = src[: src.index("if CHECK:")]
G = {"__file__": os.path.join(here, "decoder.py"), "__name__": "conj"}
exec(compile(src, "decoder.py", "exec"), G)
wgraph, cls, p_uni, END, BETA = G["wgraph"], G["cls"], G["p_uni"], G["END"], G["BETA"]
lift_st, dec_st, sel, score, count_lifts, base_bits = G["lift_st"], G["dec_st"], G["sel"], G["score"], G["count_lifts"], G["base_bits"]
ORIG = list(wgraph.ORIGINAL)

ops = [tuple(o.split(":")) for o in ops_arg.split("+")]
lifts = []
for j, op in enumerate(ops):
    lifts.append(wgraph.count_lift(lift_st, ops[:j], lifts[:j], op[0], op[1], cls, END))
P = f"p{len(ops)}"  # the last addressing pass's written successors (the conjunctions' retrieved input)
PASSES = [f"p{j}" for j in range(1, len(ops) + 1)]  # every pass's write is decoded by identity, as its own component


def bound(vals):
    """Graph.write's bounds for a fresh type: scaled to total <= 1, top 16, each >= 0.01."""
    z = max(1.0, sum(vals.values()))
    sc = sorted(((v, w / z) for v, w in vals.items()), key=lambda x: -x[1])
    return {v: w for v, w in sc[: wgraph.MAX_FEAT] if w >= wgraph.PRUNE}


def cimg(vals):
    out = collections.defaultdict(float)
    for v, w in vals.items():
        out[("c", cls(v))] += w
    return dict(out)


def conj(fa, fb):
    return bound({(a, b): wa * wb for a, wa in fa.items() for b, wb in fb.items()})


# Conjunction candidates: (u, v). Retrieved: u original, v in {P, cP}. E: u < v, both original.
RET = [(u, v) for u in ORIG for v in (P, "c" + P)]
EOR = [(u, v) for i, u in enumerate(ORIG) for v in ORIG[i + 1:]]
CANDS = RET + EOR


def state(g):
    """Feature dict at the current node: originals, written passes, the class image of P, and every candidate conjunction."""
    f = g.nodes[-1]["f"]
    st = {t: f.get(t, {}) for t in ORIG + [f"p{j}" for j in range(1, len(ops) + 1)]}
    st["c" + P] = cimg(st[P])
    for u, v in CANDS:
        st[f"j:{u}:{v}"] = conj(st[u], st[v])
    return st


def walk(stories, rows_of, extra_pass=None):
    """Yield (key, tok, state). extra_pass = (conj name, (q, k, lift)): the conjunction is written onto the
    current node as type j1 and a further pass addresses through it, its successors written as 'd'."""
    for story in stories:
        g = wgraph.Graph(ops, lifts, cls, False)
        for key, seq in rows_of(story):
            for t, tok in enumerate(seq):
                st = {}
                if g.nodes:
                    g.run()
                    st = state(g)
                    for name, (q, k, lift) in (extra_pass or {}).items():
                        if q.startswith("j:"):
                            g.write(len(g.nodes) - 1, "j1", st[q])
                            q = "j1"
                        st[name] = G["written"](g, (q, k, "succ"), lift)
                yield (key, t), tok, st
                g.add(tok, END)


train_rows = lambda story: [(None, s + [END]) for s in story]
sel_rows = lambda story: story


def counts(extra_pass=None):
    C1 = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    N1 = collections.defaultdict(collections.Counter)
    for _, tok, st in walk(dec_st, train_rows, extra_pass):
        for typ, vals in st.items():
            for v, w in vals.items():
                C1[typ][v][tok] += w
                N1[typ][v] += w
    return C1, N1


def learned(Cn, Nn, typ, vals, tok, pu):
    p, m = 0.0, 0.0
    for v, w in vals.items():
        p += w * (Cn[typ][v][tok] + BETA * pu) / (Nn[typ][v] + BETA)
        m += w
    return p + (1 - m) * pu


def learned_backoff(Cn, Nn, typ, btyp, vals, tok, pu):
    """P(y | a, b) backing off to the learned P(y | b) (b's own type btyp), then the unigram."""
    p, m = 0.0, 0.0
    for (a, b), w in vals.items():
        pb = (Cn[btyp][b][tok] + BETA * pu) / (Nn[btyp][b] + BETA)
        p += w * (Cn[typ][(a, b)][tok] + BETA * pb) / (Nn[typ][(a, b)] + BETA)
        m += w
    return p + (1 - m) * pu


def identity(vals, tok, pu):
    m = sum(vals.values())
    return vals.get(tok, 0.0) + (1 - m) * pu


def rows(Cn, Nn, extra_pass=None):
    """Columns: R0's four learned types, identity of P, then each candidate conjunction (learned, backoff),
    then each extra pass's identity."""
    names = [f"r0:{t}" for t in ORIG] + [f"id:{q}" for q in PASSES] + [f"j:{u}:{v}" for u, v in CANDS] + [f"id:{n}" for n in (extra_pass or {})]
    out = []
    for key, tok, st in walk(sel, sel_rows, extra_pass):
        pu = p_uni(tok)
        if not st:
            out.append((key, G["bucket"](key[1]), [pu] * len(names)))
            continue
        ps = [learned(Cn, Nn, t, st[t], tok, pu) for t in ORIG] + [identity(st[q], tok, pu) for q in PASSES]
        for u, v in CANDS:
            ps.append(learned_backoff(Cn, Nn, f"j:{u}:{v}", v, st[f"j:{u}:{v}"], tok, pu))
        for n in (extra_pass or {}):
            ps.append(identity(st[n], tok, pu))
        out.append((key, G["bucket"](key[1]), ps))
    return names, out


t0 = time.time()
print(f"WG-003 n={G['n']} ops {ops}: {len(lift_st)} lift stories, {len(dec_st)} decoder stories; full model alone {base_bits:.4f}")
Cn, Nn = counts()
names, R = rows(Cn, Nn)
A = list(range(len(ORIG) + len(PASSES)))
a_bits, _ = score(R, A)
print(f"A (identity graph + R0): {a_bits:.4f} (gain {base_bits - a_bits:+.4f} over the full model); {time.time() - t0:.0f}s")
res = {}
for j in range(len(A), len(names)):
    b, W = score(R, A + [j])
    res[names[j]] = b
    print(f"    conjunction {names[j][2:]}: {b:.4f} (gain {a_bits - b:+.4f} over A); weights {' '.join(f'{x:.3f}' for x in W[:, -1])}")
bc_name = min((n for n in res if tuple(n[2:].split(":")) in RET), key=res.get)
if os.environ.get("FIX_CONJ"):  # revision 3: the conjunction fixed across a comparison (e.g. c:p1), not reselected
    bc_name = "j:" + os.environ["FIX_CONJ"]
e_name = min((n for n in res if tuple(n[2:].split(":")) in EOR), key=res.get)
bc, e = res[bc_name], res[e_name]
print(f"BC: {bc_name[2:]} {bc:.4f} (gain {a_bits - bc:+.4f} over A); E: {e_name[2:]} {e:.4f} (gain {a_bits - e:+.4f} over A); BC - E {bc - e:+.4f}")

# D: a further pass addressing through the written conjunction; D-ctrl: through P directly. Identity-decoded.
bcj = names.index(bc_name)


def lifts_through(qname):
    """Lift tables for (qname, k) over k in ORIG (+ P's backward type), qname a conjunction or P,
    counted on the lift stories with the conjunction written onto each current node as j1."""
    ks = ORIG + [f"{P}b"]
    hits = {k: collections.Counter() for k in ks}
    trials = {k: collections.Counter() for k in ks}
    L2 = int(os.environ.get("LIFT2_STORIES", len(lift_st)))  # revision 3: the second pass's own lift sample
    assert int(os.environ.get("DEC_FROM", len(lift_st))) >= L2, "decoder stories must not overlap the second pass's lift stories"
    for story in G["all_st"][:L2]:
        g = wgraph.Graph(ops, lifts, cls, False)
        toks = [t for s in story for t in s + [END]]
        for t, tok in enumerate(toks):
            if t >= 2:
                g.run()
                qn = len(g.nodes) - 1
                if qname.startswith("j:"):
                    g.write(qn, "j1", state(g)[qname])
                    qf = g.nodes[qn]["f"].get("j1", {})
                else:
                    qf = g.nodes[qn]["f"].get(qname, {})
                for k in ks:
                    for nn in range(qn):
                        succ = g.nodes[nn]["succ"]
                        for kv, kw in g.nodes[nn]["f"].get(k, {}).items():
                            for qv, qw in qf.items():
                                trials[k][(qv, kv)] += qw * kw
                                if succ == tok:
                                    hits[k][(qv, kv)] += qw * kw
            g.add(tok, END)
    out = {}
    for k in ks:
        h, tr = hits[k], trials[k]
        h0 = sum(h.values()) / max(sum(tr.values()), 1e-12)
        out[k] = {key: ((h[key] + wgraph.ALPHA * h0) / (m + wgraph.ALPHA)) / h0 for key, m in tr.items()
                  if (h[key] + wgraph.ALPHA * h0) / (m + wgraph.ALPHA) > h0} if h0 > 0 else {}
    return out


# D: through the conjunction, conjunction decoded; D-ctrl: through P, no conjunction;
# D-ctrl-j: through P with the conjunction still decoded (isolates computing with the constructed feature)
for label, qname, cols in (("D", bc_name, A + [bcj]), ("D-ctrl", P, A), ("D-ctrl-j", P, A + [bcj])):
    t1 = time.time()
    lt = lifts_through(qname)
    best = None
    for k, lift in lt.items():
        ep = {f"{label}:{k}": (qname, k, lift)}
        Cn2, Nn2 = counts(ep)
        names2, R2 = rows(Cn2, Nn2, ep)
        b, W = score(R2, [names2.index(names[c]) for c in cols] + [len(names2) - 1])
        print(f"    {label} pass ({qname}, {k}, succ): {b:.4f}, {len(lift)} lifts, weights {' '.join(f'{x:.3f}' for x in W[:, -1])}")
        if best is None or b < best[0]:
            best = (b, k)
    ref, rn = (a_bits, "A") if label == "D-ctrl" else (bc, "BC")
    print(f"{label}: best ({qname}, {best[1]}, succ) {best[0]:.4f} (gain {ref - best[0]:+.4f} over {rn}); {time.time() - t1:.0f}s")
print(f"done; {time.time() - t0:.0f}s")
