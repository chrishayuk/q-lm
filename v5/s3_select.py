"""S3.0 rule selection (plan revision 3), cross-fitted on a partition disjoint from everything else.

Base: S2-multi's fitted signed decoder (weights frozen). For each candidate set of rules, one
weight per rule is fitted by Newton on development 3000-3999, and the gain is held-out bits on
4000-4999.

Exact and cheap: every rule feature is a constant background plus sparse overrides, and the
background cancels in the softmax. So p'(y) ∝ p_base(y) exp(sum_k theta_k o_k(y)) needs p_base
only on the union U of the supports, plus one aggregate row for the rest (mass 1 - P_base(U),
offset 0).

    <qlm venv python> -E -P -u v5/s3_select.py data/ts 100000 --arm V --keys K --buckets --weights S2M.npy [--parity]
Prototype status: experiment harness; cross-fitted selection of S3 rules on the signed decoder; uses
qlm-wgraph::decoder.
"""
import itertools, math, os, sys, time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]


def take(flag, default=None):
    if flag in args:
        i = args.index(flag)
        v = args[i + 1]
        del args[i:i + 2]
        return v
    return default


WEIGHTS = take("--weights")
SMOOTH = take("--s3-smooth", "const")
PARITY = "--parity" in args
if PARITY:
    args.remove("--parity")
FIT = (int(take("--fit-from", 3000)), int(take("--fit-to", 4000)))
SCORE = (FIT[1], int(take("--score-to", 5000)))
sys.argv = [os.path.join(here, "..", "v2", "generate.py")] + args
src = open(os.path.join(here, "..", "v2", "generate.py")).read()
G = {"__name__": "s3select", "__file__": os.path.join(here, "..", "v2", "generate.py")}
exec(compile(src[: src.index("if CHECK:\n    # Parity")], "generate.py", "exec"), G)
sys.path.insert(0, here)
import descriptors, hmm as _hmm, qlm, s2joint, s3 as _s3  # noqa: E402
_s3.SMOOTH = SMOOTH

dev, wid, END, V, bucket = G["g"]["dev"], G["wid"], G["END"], G["V"], G["bucket"]
enc = G["g"]["enc"]
n_train = len(enc)
t0 = time.time()
b0 = G["g"]["Model"](None, enc)
block = s2joint.Block(enc, V, "multi", G["classes"][0].hard, b0.p_uni, wid, log=lambda *a: None)
dec = qlm.Decoder(V + 1)
bld = descriptors.Builder(G, dec, block)
W = np.load(WEIGHTS) if WEIGHTS else None
H = _hmm.HMM.load(f"data/ts/hmm-{n_train}-50.npz", wid)
S3 = _s3.S3(enc, V, G["classes"][0].hard, H, _s3.CANDIDATES, block.s2.C1, block.s2.N1, block.U)
print(f"setup and counts {time.time() - t0:.0f}s; base: S2-multi signed decoder {WEIGHTS}")
RULES = _s3.CANDIDATES


def merged_reads(prefix):
    a, heads = block.reads(prefix)
    m = {}
    for h in heads:
        for b, al in h:
            m[b] = m.get(b, 0.0) + al
    return [(al, b) for b, al in m.items()]


def collect(lo, hi):
    """Per position: base log p(ref), and the rows (aggregate + union of supports) with base mass
    and each rule's offset o_k."""
    out = []
    for i in range(lo, hi):
        ids = [wid[w] for w in dev[i]] + [END]
        roles = S3.roles(np.array(ids))
        for t, y in enumerate(ids):
            p = np.asarray(dec.distribution(bld.features(ids[:t]), list(W[bucket(t)])))
            st = S3.state(ids[:t], merged_reads(ids[:t]), roles[:t])
            ds = [S3.descriptor(r, st) for r in RULES]
            supp = np.unique(np.concatenate([d[5] for d in ds])) if any(len(d[5]) for d in ds) else np.zeros(0, np.int64)
            O = np.zeros((len(supp) + 1, len(RULES)), np.float32)
            for k, d in enumerate(ds):
                if len(d[5]):
                    O[1 + np.searchsorted(supp, d[5]), k] = d[6] - d[0]
            m = np.r_[max(1.0 - p[supp].sum(), 0.0), p[supp]]
            j = np.searchsorted(supp, y)
            ref = 1 + j if j < len(supp) and supp[j] == y else 0
            out.append((math.log(max(p[y], 1e-300)), m, O, ref))
    return out


def ll(data, ks, th):
    """Log-likelihood, gradient and Hessian in theta for rule subset ks."""
    L, g, Hm = 0.0, np.zeros(len(ks)), np.zeros((len(ks), len(ks)))
    for lp, m, O, ref in data:
        o = O[:, ks].astype(np.float64)
        s = o @ th
        mx = s.max()
        e = m * np.exp(s - mx)
        z = e.sum()
        q = e / z
        L += lp + s[ref] - (mx + math.log(z))  # ref 0 (outside U): offset 0, log p_base(y) - log Z
        eo = q @ o
        g += o[ref] - eo
        Hm -= (o * q[:, None]).T @ o - np.outer(eo, eo)
    return L, g, Hm


def fit(data, ks):
    th = np.zeros(len(ks))
    Lc, g, Hm = ll(data, ks, th)
    for _ in range(30):
        step = np.linalg.solve(Hm - 1e-6 * np.eye(len(ks)), -g)
        a = 1.0
        while True:
            L2, g2, H2 = ll(data, ks, th + a * step)
            if L2 >= Lc - 1e-9 or a < 1e-4:
                break
            a /= 2
        done = L2 - Lc < 1e-7 * len(data)
        th, Lc, g, Hm = th + a * step, L2, g2, H2
        if done:
            break
    return th


def bits(data, ks, th):
    if not ks:
        return -sum(d[0] for d in data) / len(data) / math.log(2)
    return -ll(data, ks, th)[0] / len(data) / math.log(2)


if PARITY:  # descriptor against the independent dense formula, on real prefixes
    worst = 0.0
    for i in range(FIT[0], FIT[0] + 30):
        ids = [wid[w] for w in dev[i]] + [END]
        roles = S3.roles(np.array(ids))
        for t in range(len(ids)):
            st = S3.state(ids[:t], merged_reads(ids[:t]), roles[:t])
            for r in RULES:
                cst, _, _, _, _, supp, vals = S3.descriptor(r, st)
                f = np.full(V + 1, cst)
                f[supp] = vals
                worst = max(worst, float(np.max(np.abs(f - S3.dense(r, st)))))
    print(f"S3 descriptor parity over 30 sentences x {len(RULES)} rules: worst absolute difference {worst:.1e}")
    # the sparse-normaliser log-likelihood against the full softmax, under random rule weights
    J = len(bld.features([]))
    W = np.full((7, J), 1.0 / J)
    rng = np.random.default_rng(3)
    th = rng.normal(0.5, 0.4, len(RULES))
    data = collect(FIT[0], FIT[0] + 10)
    worst2, k = 0.0, 0
    for i in range(FIT[0], FIT[0] + 10):
        ids = [wid[w] for w in dev[i]] + [END]
        roles = S3.roles(np.array(ids))
        for t, y in enumerate(ids):
            p = np.asarray(dec.distribution(bld.features(ids[:t]), list(W[bucket(t)])))
            st = S3.state(ids[:t], merged_reads(ids[:t]), roles[:t])
            sc = sum(th[j] * S3.dense(r, st) for j, r in enumerate(RULES))
            q = p * np.exp(sc - sc.max())
            dense_lp = math.log(q[y] / q.sum())
            sparse_lp = ll([data[k]], list(range(len(RULES))), th)[0]
            worst2 = max(worst2, abs(dense_lp - sparse_lp))
            k += 1
    print(f"sparse normaliser against the full softmax over {k} positions: worst log-probability difference {worst2:.1e}")
    ok = worst < 1e-9 and worst2 < 1e-5
    print("S3 PARITY OK" if ok else "S3 PARITY FAILED")
    sys.exit(0 if ok else 1)


tc = time.time()
A = collect(*FIT)
B = collect(*SCORE)
rows = sum(len(d[1]) for d in A + B)
print(f"positions: fit {len(A)} (development {FIT[0]}-{FIT[1] - 1}), score {len(B)} ({SCORE[0]}-{SCORE[1] - 1}); {rows} rows; {time.time() - tc:.0f}s")
base = bits(B, [], None)
print(f"base (S2-multi signed) on the score partition: {base:.4f} bits")
gain = {}
print("single rules: held-out gain (bits per token), fitted weight")
for k, r in enumerate(RULES):
    th = fit(A, [k])
    gain[r] = base - bits(B, [k], th)
    print(f"  {r}: {gain[r]:+.4f} (theta {th[0]:+.3f})")
sel, cur = [], base
while len(sel) < 4:
    best = None
    for k, r in enumerate(RULES):
        if r in sel:
            continue
        ks = [RULES.index(x) for x in sel] + [k]
        b = bits(B, ks, fit(A, ks))
        if best is None or b < best[1]:
            best = (r, b)
    if best is None or cur - best[1] < 0.003:
        break
    sel.append(best[0])
    print(f"greedy: + {best[0]} -> {best[1]:.4f} ({cur - best[1]:+.4f})")
    cur = best[1]
print(f"GREEDY SELECTED: {','.join(sel) if sel else '(none)'}; {base - cur:+.4f} bits over the base")
pairs = []
for x, z in itertools.combinations(range(len(RULES)), 2):
    ks = [x, z]
    pairs.append((base - bits(B, ks, fit(A, ks)), RULES[x], RULES[z]))
pairs.sort(reverse=True)
print("joint pairs (top 5): " + "; ".join(f"{a}+{b} {g:+.4f} (alone {gain[a]:+.4f}, {gain[b]:+.4f}; synergy {g - gain[a] - gain[b]:+.4f})" for g, a, b in pairs[:5]))
print(f"total {time.time() - t0:.0f}s")
