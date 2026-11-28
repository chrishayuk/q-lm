"""WG-003 revision 4: is the conjunction decoder BC transformation or gated copying?

Decomposes BC's gain over A by the next token's relation to the retrieved
values (top, other, absent, none), and scores learned copy-gate controls
(gate-w, gate-c) against BC. Same data and rows as v4/conj.py.

    python3 -I -u v4/conj_decomp.py SEL_DIR N DUMP OPS CONJ     e.g. w:c:succ w:p1
"""
import collections, math, os, sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
conj_arg, ops_arg = sys.argv[5], sys.argv[4]
conj_name = "j:" + conj_arg
u_type, v_type = conj_arg.split(":")
argv = sys.argv[:5]
sys.argv = argv
src = open(os.path.join(here, "conj.py")).read()
src = src[: src.index("t0 = time.time()")]
C = {"__file__": os.path.join(here, "conj.py"), "__name__": "decomp"}
exec(compile(src, "conj.py", "exec"), C)
G, ORIG, PASSES, P = C["G"], C["ORIG"], C["PASSES"], C["P"]
walk, sel, dec_st, p_uni, base, bucket = C["walk"], C["sel"], C["dec_st"], C["p_uni"], G["base"], G["bucket"]

# Decoder counts (as conj.py) and copy-gate counts, on the decoder stories.
Cn, Nn = C["counts"]()
gate = {t: [collections.Counter(), collections.Counter()] for t in ("w", "c")}
for _, tok, st in walk(dec_st, C["train_rows"]):
    if not st:
        continue
    vals = st[P]
    hit, tot = vals.get(tok, 0.0), sum(vals.values())
    for t in ("w", "c"):
        for a, wa in st[t].items():
            gate[t][0][a] += wa * hit
            gate[t][1][a] += wa * tot
g0 = {t: sum(gate[t][0].values()) / max(sum(gate[t][1].values()), 1e-12) for t in gate}
gfun = {t: (lambda a, t=t: (gate[t][0][a] + 5 * g0[t]) / (gate[t][1][a] + 5)) for t in gate}

cols = [f"r0:{t}" for t in ORIG] + [f"id:{q}" for q in PASSES] + ["bc", "gate-w", "gate-c"]
rows, groups = [], []
for key, tok, st in walk(sel, C["sel_rows"]):
    pu = p_uni(tok)
    if not st:
        rows.append((key, bucket(key[1]), [pu] * len(cols)))
        groups.append("none")
        continue
    ps = [C["learned"](Cn, Nn, t, st[t], tok, pu) for t in ORIG] + [C["identity"](st[q], tok, pu) for q in PASSES]
    ps.append(C["learned_backoff"](Cn, Nn, conj_name, v_type, st[conj_name], tok, pu))
    vals = st[P]
    m = sum(vals.values())
    for t in ("w", "c"):
        g = sum(wa * gfun[t](a) for a, wa in st[t].items())
        ps.append(g * vals.get(tok, 0.0) + (1 - g * m) * pu)
    rows.append((key, bucket(key[1]), ps))
    if not vals:
        groups.append("none")
    elif tok == max(vals, key=vals.get):
        groups.append("top")
    elif tok in vals:
        groups.append("other")
    else:
        groups.append("absent")

A = list(range(len(ORIG) + len(PASSES)))
ix = {n: i for i, n in enumerate(cols)}


def fit_eval(use):
    """Bucketed EM on rows < 2000 (as score()); per-row bits on the scoring rows."""
    J = 1 + len(use)
    W = np.full((7, J), 1.0 / J)
    data = [(k, b, np.array([base[k]] + [ps[c] for c in use])) for k, b, ps in rows]
    for _ in range(40):
        acc = np.zeros((7, J)) + 1e-9
        for k, b, pv in data:
            if k[0] < 2000:
                x = pv * W[b]
                acc[b] += x / x.sum()
        W = acc / acc.sum(1, keepdims=True)
    return {k: -math.log2(max(float(W[b] @ pv), 1e-300)) for k, b, pv in data if k[0] >= 2000}


arms = {"A": A, "A+BC": A + [ix["bc"]], "A+gate-w": A + [ix["gate-w"]], "A+gate-c": A + [ix["gate-c"]],
        "A+gate-w+BC": A + [ix["gate-w"], ix["bc"]]}
bits = {a: fit_eval(u) for a, u in arms.items()}
ev = [k for k, _, _ in rows if k[0] >= 2000]
grp = {k: g for (k, _, _), g in zip(rows, groups)}
print(f"WG-003 decomposition n={G['n']} ops {ops_arg} conjunction {conj_arg}; scoring tokens {len(ev)}; "
      f"copy rate g0: w {g0['w']:.3f}, c {g0['c']:.3f}")
for a in arms:
    print(f"  {a:>12}: {sum(bits[a][k] for k in ev) / len(ev):.4f}")
tot_gain = {a: sum(bits['A'][k] - bits[a][k] for k in ev) for a in arms if a != "A"}
for gname in ("top", "other", "absent", "none"):
    ks = [k for k in ev if grp[k] == gname]
    if not ks:
        continue
    line = f"  {gname:>7}: {len(ks):5d} tokens ({len(ks) / len(ev):.1%})"
    for a in ("A+BC", "A+gate-w", "A+gate-c"):
        gsum = sum(bits["A"][k] - bits[a][k] for k in ks)
        line += f" | {a} mean gain {gsum / len(ks):+.4f}, share {gsum / tot_gain[a] if tot_gain[a] else float('nan'):.1%}"
    print(line)
