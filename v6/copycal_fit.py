"""ARCH-012 fit: online copy-channel calibration. m' = sigmoid((1 + a1) logit m + a0 + b * d), with d the document's
shrunk running (hit - mass) so far: sum_{s<t}(hit_s - m_s) / (n + kappa). Within-S and within-non-S distributions are
kept (zero-sum inside each). Fitted by max likelihood on fit stories; reported on the held-out 100 (bits/token, all
positions with a non-empty S, and per token over the whole stories)."""
import pickle, sys
import numpy as np
from scipy.optimize import minimize
D = pickle.load(open(sys.argv[1], "rb"))


def arrays(docs, kappa):
    H, L, Mm, Dd = [], [], [], []
    for d in docs:
        hs = ms = 0.0; n = 0
        for h, l, m in d:
            m = min(max(m, 1e-6), 1 - 1e-6)
            H.append(h); L.append(l); Mm.append(m); Dd.append((hs - ms) / (n + kappa))
            hs += h; ms += m; n += 1
    return np.array(H, float), np.array(L), np.array(Mm), np.array(Dd)


def nll(p, A):
    H, L, Mm, Dd = A; a0, a1, b = p
    z = (1 + a1) * np.log(Mm / (1 - Mm)) + a0 + b * Dd
    lm2 = -np.logaddexp(0, -z); l1m2 = -np.logaddexp(0, z)
    new = L + H * (lm2 - np.log(Mm)) + (1 - H) * (l1m2 - np.log(1 - Mm))
    return -new.mean()


for kappa in (5.0, 20.0):
    F = arrays(D["fit"], kappa); T = arrays(D["held"], kappa)
    for name, free in (("global a0,a1", [1, 1, 0]), ("+ online doc b", [1, 1, 1])):
        f = lambda q: nll(np.array(q) * free, F)
        p = minimize(f, np.zeros(3), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 2000}).x * free
        d = (nll(p, T) - nll(np.zeros(3), T)) / np.log(2)
        print(f"kappa {kappa:4g} {name:16s} params {np.round(p, 3)} held-out delta {d:+.4f} bits/position (n {len(T[0])}); fit delta {(nll(p, F) - nll(np.zeros(3), F)) / np.log(2):+.4f}")
