"""Fit/evaluate induction-copy gains offline from v6/induct.py's collection. Features per candidate: match length L
(1, 2, 3+) x rare (readout-bias rarity above the vocabulary median), optional recency. Fit: TinyStories dev stories
0-59 (max likelihood); report held-out TS stories 60-99 and LAMBADA dev greedy accuracy."""
import pickle, sys
import numpy as np
from scipy.optimize import minimize
D = pickle.load(open(sys.argv[1], "rb"))
z = np.load("runs/explore/bnd005-dv3-ro100k.npz"); B = z["W"][-1]; SAL = B.max() - B; RARE = SAL > np.median(SAL)
UNK = D["unk"]
NF = 6


def feat(x, L):
    return (min(L, 3) - 1) * 2 + int(x < len(RARE) and RARE[x])


def prep(recs):
    P = []
    for y, ly, c, top in recs:
        xs = [x for x in c if x != UNK]
        f = np.array([feat(x, c[x][0]) for x in xs], int); l = np.array([c[x][2] for x in xs])
        yi = xs.index(y) if y in xs else -1
        nonS = next((v for i, v in top if i not in c), -1e9); nonSid = next((i for i, v in top if i not in c), -1)
        P.append((y, ly, f, l, yi, nonS, nonSid, np.array(xs)))
    return P


def nll(g, P):
    tot = 0.0; grad = np.zeros(NF)
    for y, ly, f, l, yi, *_ in P:
        if len(f) == 0:
            tot -= ly; continue
        pS = np.exp(l); e = np.exp(g[f]); Z = 1 - pS.sum() + (pS * e).sum()
        tot -= ly + (g[f[yi]] if yi >= 0 else 0) - np.log(Z)
        w = pS * e / Z
        grad += np.bincount(f, w, NF)
        if yi >= 0:
            grad[f[yi]] -= 1
    return tot / len(P), grad / len(P)


def acc(g, P):
    a = []
    for y, ly, f, l, yi, nonS, nonSid, xs in P:
        if y == UNK:
            a.append(0); continue
        if len(f) == 0:
            a.append(int(nonSid == y)); continue
        v = l + g[f]; k = int(np.argmax(v))
        best = xs[k] if v[k] > nonS else nonSid
        a.append(int(best == y))
    return np.mean(a)


TS = [prep(r) for r in D["TS"]]; tr = [p for s in TS[:60] for p in s]; te = [p for s in TS[60:] for p in s]
LA = [p for s in D["LA"] for p in prep(s)]
g0 = np.zeros(NF)
r = minimize(nll, g0, args=(tr,), jac=True, method="L-BFGS-B")
g = r.x
L2 = np.log(2)
print("gains [L1 common, L1 rare, L2 c, L2 r, L3+ c, L3+ r]:", np.round(g, 3))
print(f"TS held-out bits/token: base {nll(g0, te)[0] / L2:.4f} fitted {nll(g, te)[0] / L2:.4f} delta {(nll(g, te)[0] - nll(g0, te)[0]) / L2:+.4f}")
print(f"LAMBADA dev acc: base {acc(g0, LA):.4f} fitted {acc(g, LA):.4f}; nll base {nll(g0, LA)[0]:.3f} fitted {nll(g, LA)[0]:.3f}")
for s in (1.5, 2.0, 3.0):
    print(f"  scaled x{s}: TS delta {(nll(g * s, te)[0] - nll(g0, te)[0]) / L2:+.4f}  LAMBADA acc {acc(g * s, LA):.4f}")
np.save(sys.argv[1] + ".g.npy", g)
