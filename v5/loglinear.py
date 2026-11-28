"""QLM-BLOCK-001 S4a (docs/qlm-block-001-plan.md, revision 1): signed component-level decoding.

    P(y) ∝ exp(Σ_j w_{j,b} log P_j(y))

Components P_j are the scored model's own (built by v2/composite.py through v2/generate.py,
whose full distributions match the scorer to 4e-16). One signed weight per component and
position bucket b, fitted by damped Newton on the fit split (development 0 to 999); the
components stay fixed. Scored on the select split (1000 to 2999) against the same model's
mixture.

    python3 -I -u v5/loglinear.py DIR N [composite.py options]
"""
import math, os, sys, time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.argv = [os.path.join(here, "..", "v2", "generate.py")] + sys.argv[1:]
src = open(os.path.join(here, "..", "v2", "generate.py")).read()
cut = src.index("if CHECK:\n    # Parity")
G = {"__name__": "loglinear", "__file__": os.path.join(here, "..", "v2", "generate.py")}
exec(compile(src[:cut], "generate.py", "exec"), G)
dev, wid, END, V = G["g"]["dev"], G["wid"], G["END"], G["V"]
models, classes = G["models"], G["classes"]
assert not any(getattr(m, "story", False) for m in models), "S4a here is sentence-level: no story components"
bucket = G["bucket"]
NB = 7


def comps_at(sent):
    cs = [G["kn_dist"](sent)] + [G["class_dist"](cm, sent) for cm in classes] + [m.full_dist(sent) if hasattr(m, "full_dist") else G["key_dist"](m, sent) for m in models]
    return np.log(np.maximum(np.stack(cs), 1e-300)).astype(np.float32)  # J x (V + 1)


t0 = time.time()
fit_rows = range(0, 1000)
L, Y, B = [], [], []
for i in fit_rows:
    ids = [wid[w] for w in dev[i]] + [END]
    for t, y in enumerate(ids):
        L.append(comps_at(ids[:t]))
        Y.append(y)
        B.append(bucket(t))
L, Y, B = np.stack(L), np.array(Y), np.array(B)
J = L.shape[1]
print(f"fit split: {len(Y)} positions, {J} components, {L.nbytes / 1e9:.1f} GB of log-probabilities; {time.time() - t0:.0f}s")


def stats(w, idx):
    """Log-likelihood, gradient and Hessian over positions idx for weights w (J)."""
    ll, g, H = 0.0, np.zeros(J), np.zeros((J, J))
    for c in range(0, len(idx), 256):
        ix = idx[c:c + 256]
        Lc = L[ix].astype(np.float64)  # n x J x V
        s = np.einsum("njv,j->nv", Lc, w)
        m = s.max(1, keepdims=True)
        p = np.exp(s - m)
        z = p.sum(1, keepdims=True)
        p /= z
        logz = (m + np.log(z)).ravel()
        ly = Lc[np.arange(len(ix)), :, Y[ix]]  # n x J
        ll += float((ly @ w - logz).sum())
        e = np.einsum("nv,njv->nj", p, Lc)
        g += (ly - e).sum(0)
        H -= np.einsum("nv,njv,nkv->jk", p, Lc, Lc, optimize=True) - e.T @ e
    return ll, g, H


W = np.zeros((NB, J))
for b in range(NB):
    idx = np.flatnonzero(B == b)
    w = np.full(J, 1.0 / J)  # start at the geometric mean of the components
    ll, g, H = stats(w, idx)
    for it in range(25):
        step = np.linalg.solve(H - 1e-6 * np.eye(J), -g)
        a = 1.0
        while True:  # backtracking: Newton on a concave log-likelihood, damped for safety
            ll2, g2, H2 = stats(w + a * step, idx)
            if ll2 >= ll - 1e-9 or a < 1e-4:
                break
            a /= 2
        done = ll2 - ll < 1e-7 * len(idx)
        w, ll, g, H = w + a * step, ll2, g2, H2
        if done:
            break
    W[b] = w
    print(f"  bucket {b}: {len(idx)} positions, {it + 1} Newton steps, fit {-ll / len(idx) / math.log(2):.4f} bits; "
          f"negative weights {int((w < 0).sum())} of {J} (most negative {w.min():+.3f}, largest {w.max():+.3f})")
del L

# Score the select split: signed log-linear against the model's own mixture (same components).
Wmix = G["W"]
tot_ll, tot_mix, n, by = 0.0, 0.0, 0, {}
for i in range(1000, 3000):
    ids = [wid[w] for w in dev[i]] + [END]
    for t, y in enumerate(ids):
        Lp = comps_at(ids[:t]).astype(np.float64)
        b = bucket(t)
        s = W[b] @ Lp
        m = s.max()
        lp = s[y] - (m + math.log(np.exp(s - m).sum()))
        mix = float(Wmix[b] @ np.exp(Lp[:, y]))
        tot_ll += -lp / math.log(2)
        tot_mix += -math.log2(mix)
        k = "0-1" if t < 2 else "2-4" if t <= 4 else "5+"
        e = by.setdefault(k, [0.0, 0.0, 0])
        e[0] += -lp / math.log(2)
        e[1] += -math.log2(mix)
        e[2] += 1
        n += 1
print(f"select split, {n} tokens: mixture {tot_mix / n:.4f}, signed log-linear {tot_ll / n:.4f} ({tot_ll / n - tot_mix / n:+.4f}); "
      + "; ".join(f"{k}: {v[1] / v[2]:.4f} -> {v[0] / v[2]:.4f}" for k, v in sorted(by.items())) + f"; {time.time() - t0:.0f}s")
np.save(os.path.join(os.environ.get("OUT_DIR", "."), f"s4a-weights-{G["g"]["a"].n}.npy"), W)
