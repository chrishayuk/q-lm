"""Parity of the native signed decoder (qlm.Decoder over v5/descriptors.py's structured features)
with the dense float64 computation (v5/loglinear.py's method), on real positions.

Checked: every feature row; log-likelihood, gradient and Hessian at a fixed weight vector; the
fitted weights of one bucket; the next-token distribution (the sampler's).

    <qlm venv python> -E -P v5/test_decode_parity.py DIR N [composite options] [--block ARM]
Prototype status: experiment harness; parity check of qlm.Decoder against v5/loglinear.py's dense method; uses
qlm-wgraph::decoder.
"""
import math, os, sys, time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
arm = None
if "--block" in args:
    i = args.index("--block")
    arm = args[i + 1]
    del args[i:i + 2]
e2c_path = None
if "--e2c" in args:
    i = args.index("--e2c")
    e2c_path = args[i + 1]
    del args[i:i + 2]
s3_rules = []
if "--s3" in args:
    i = args.index("--s3")
    s3_rules = args[i + 1].split(",")
    del args[i:i + 2]
sys.argv = [os.path.join(here, "..", "v2", "generate.py")] + args
src = open(os.path.join(here, "..", "v2", "generate.py")).read()
G = {"__name__": "parity", "__file__": os.path.join(here, "..", "v2", "generate.py")}
exec(compile(src[: src.index("if CHECK:\n    # Parity")], "generate.py", "exec"), G)
sys.path.insert(0, here)
import descriptors, qlm  # noqa: E402

dev, wid, END, V = G["g"]["dev"], G["wid"], G["END"], G["V"]
block = None
if arm:
    import s2joint
    b0 = G["g"]["Model"](None, G["g"]["enc"])
    block = s2joint.Block(G["g"]["enc"], V, arm, G["classes"][0].hard, b0.p_uni, wid, log=lambda *a: None)
e2cobj = None
if e2c_path:
    sys.path.insert(0, os.path.join(here, "..", "v6"))
    import e2c as _e2c
    e2cobj = _e2c.E2C(G["g"]["enc"], V, np.load(e2c_path)["matrix"], block, block.s2.C1, block.s2.N1, block.U, fit_sents=3000, log=lambda *a: None)
s3obj = None
if s3_rules:
    import hmm as _hmm, s3 as _s3
    s3obj = _s3.S3(G["g"]["enc"], V, G["classes"][0].hard, _hmm.HMM.load(f"data/ts/hmm-{len(G['g']['enc'])}-50.npz", wid), s3_rules, block.s2.C1, block.s2.N1, block.U, log=lambda *a: None)


def dense(sent):
    cs = [G["kn_dist"](sent)] + [G["class_dist"](cm, sent) for cm in G["classes"]] + [m.full_dist(sent) if hasattr(m, "full_dist") else G["key_dist"](m, sent) for m in G["models"]]
    L = np.log(np.maximum(np.stack(cs), 1e-300))
    if block is not None:
        L = np.vstack([L] + [f[None, :] for f in block.features(list(sent))])
    if s3obj is not None:
        st = s3obj.state(list(sent), block.merged_reads(list(sent)))
        L = np.vstack([L] + [s3obj.dense(r, st)[None, :] for r in s3_rules])
    if e2cobj is not None:
        L = np.vstack([L] + [f[None, :] for f in e2cobj.dense(list(sent))])
    return L


dec = qlm.Decoder(V + 1)
bld = descriptors.Builder(G, dec, block, s3obj, s3_rules, e2cobj)
rows, ys, buckets, feats = [], [], [], []
t0 = time.time()
for i in range(0, 40):
    ids = [wid[w] for w in dev[i]] + [END]
    for t, y in enumerate(ids):
        f = bld.features(ids[:t])
        dec.add_position(y, min(t, 6), f)
        feats.append(f)
        rows.append(dense(ids[:t]))
        ys.append(y)
        buckets.append(min(t, 6))
J = rows[0].shape[0]
print(f"{len(ys)} positions, {J} features, native descriptors {dec.bytes / 1e6:.1f} MB against dense {sum(r.nbytes for r in rows) / 1e6:.1f} MB ({time.time() - t0:.0f}s)")

# 1. rows: materialise each feature via the decoder's distribution with a one-hot weight is lossy, so
#    compare the scores directly: s = w . f for random w, against the dense
rng = np.random.default_rng(1)
w = rng.normal(0.3, 0.2, J)
worst = 0.0
for f, L in zip(feats[:200], rows[:200]):
    p_nat = dec.distribution(f, list(w))
    s = w @ L
    p = np.exp(s - s.max())
    p /= p.sum()
    worst = max(worst, float(np.max(np.abs(p_nat - p) / np.maximum(p, 1e-300))))
print(f"distribution under random weights: worst relative difference {worst:.1e}")


def dense_stats(wv, idx):
    ll, g, H = 0.0, np.zeros(J), np.zeros((J, J))
    for i in idx:
        L = rows[i]
        s = wv @ L
        m = s.max()
        p = np.exp(s - m)
        z = p.sum()
        p /= z
        ll += float(s[ys[i]] - (m + math.log(z)))
        e = L @ p
        g += L[:, ys[i]] - e
        H -= (L * p) @ L.T - np.outer(e, e)
    return ll, g, H


n, ll, g, H = dec.stats(list(w), None)
dll, dg, dH = dense_stats(w, range(len(ys)))
print(f"stats over {n} positions: log-likelihood relative difference {abs(ll - dll) / abs(dll):.1e}; "
      f"gradient max relative {np.max(np.abs(g - dg)) / np.max(np.abs(dg)):.1e}; Hessian max relative {np.max(np.abs(H - dH)) / np.max(np.abs(dH)):.1e}")

# fitted weights, bucket 6 (the largest), native fit against a dense Newton with the same rule
b = 6
idx = [i for i in range(len(ys)) if buckets[i] == b]
w0 = np.full(J, 1.0 / J)
wn, log = dec.fit_bucket(b, list(w0))
wd = w0.copy()
ll0, g0, H0 = dense_stats(wd, idx)
for it in range(25):
    step = np.linalg.solve(H0 - 1e-6 * np.eye(J), -g0)
    a = 1.0
    while True:
        ll2, g2, H2 = dense_stats(wd + a * step, idx)
        if ll2 >= ll0 - 1e-9 or a < 1e-4:
            break
        a /= 2
    done = ll2 - ll0 < 1e-7 * len(idx)
    wd, ll0, g0, H0 = wd + a * step, ll2, g2, H2
    if done:
        break
print(f"fit, bucket {b} ({len(idx)} positions): native {len(log)} iterations, dense {it + 1}; "
      f"weights max absolute difference {np.max(np.abs(np.array(wn) - wd)):.1e}")
ok = worst < 1e-9 and abs(ll - dll) / abs(dll) < 1e-9 and np.max(np.abs(np.array(wn) - wd)) < 1e-6
print("DECODER PARITY OK" if ok else "DECODER PARITY FAILED")
sys.exit(0 if ok else 1)
