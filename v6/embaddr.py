"""QLM-EMBED-001 E2a: feature-addressed attention. Relevance is bilinear in learned embeddings,

    r(a, k) = [e_a, 1]^T M [e_k, 1]  (with biases),

so every word pair gets a relevance, not only pairs measured at least MIN_N times. M (d x d) is
fitted by weighted least squares to S2's cross-fitted relevance, the positive part of each pair's mean gain (gains on half B of the training
sentences, decoder counts on half A; weight = the pair's count), with 20% of pairs held out to
report the fit. The read is still the addressed word, decoded by S2's counts; only *how nodes are
found* changes. Addressing follows S2's rule: the top TOP earlier nodes with r > 0, alpha = r / (sum r + 1).
Prototype status: mechanism prototype; bilinear feature-addressed relevance [e_a, 1]^T M [e_k, 1], fitted by
weighted least squares -> bilinear addressing now in qlm-block::address (FBLOCK form); this fit is not ported;
parity: none.
"""
import math, os, sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "v5"))
import s2 as _s2  # noqa: E402


class EmbAddr(_s2.S2):
    def __init__(self, enc, V, E, cls=None, p_uni=None, wid=None, log=print, chunk=20000, seed=0):
        super().__init__(enc, V, "identity", cls=cls, p_uni=p_uni, wid=wid, log=log, keep_gains=True)
        E = np.asarray(E, dtype=np.float64)
        E = np.hstack([E, np.ones((len(E), 1))])  # a constant feature: per-query and per-key biases, and a global one
        self.E, d = E, E.shape[1]
        keys = [k for k, m in self.M_raw.items() if m >= _s2.MIN_N and k[0] >= 0 and k[0] < len(E) and k[1] < len(E)]
        a = np.array([k[0] for k in keys])
        b = np.array([k[1] for k in keys])
        m = np.array([self.M_raw[k] for k in keys], dtype=np.float64)
        g = np.maximum(np.array([self.G_raw[k] for k in keys]) / m, 0.0)  # S2's relevance is the positive part of the gain
        del self.G_raw, self.M_raw
        hold = np.random.default_rng(seed).random(len(keys)) < 0.2
        XtX, Xty = np.zeros((d * d, d * d)), np.zeros(d * d)
        for lo in range(0, len(keys), chunk):
            sl = np.arange(lo, min(lo + chunk, len(keys)))
            sl = sl[~hold[sl]]
            X = (E[a[sl]][:, :, None] * E[b[sl]][:, None, :]).reshape(len(sl), d * d)
            XtX += (X * m[sl, None]).T @ X
            Xty += (X * m[sl, None]).T @ g[sl]
        lam = 1e-3 * np.trace(XtX) / (d * d)
        self.Mb = np.linalg.solve(XtX + lam * np.eye(d * d), Xty).reshape(d, d)
        pred = np.einsum("ij,jk,ik->i", E[a], self.Mb, E[b])
        r2 = lambda s_: 1 - np.sum(m[s_] * (g[s_] - pred[s_]) ** 2) / np.sum(m[s_] * (g[s_] - np.average(g[s_], weights=m[s_])) ** 2)
        pos = (g > 0) & hold
        agree = np.mean((pred[hold] > 0) == (g[hold] > 0))
        from scipy.stats import spearmanr
        rho = spearmanr(pred[hold], g[hold]).statistic
        self.fit_report = (f"bilinear relevance (d {d}): {len(keys)} measured pairs; weighted R^2 fit {r2(~hold):.3f}, held out {r2(hold):.3f}; "
                           f"held-out rank correlation {rho:.3f}; sign agreement {agree:.1%}; measured-positive held-out pairs predicted positive {np.mean(pred[pos] > 0):.1%}")
        log(self.fit_report)

    def _reads(self, prefix):
        t = len(prefix)
        a = prefix[-1] if prefix else _s2.START
        earlier = prefix[:-1]
        if not earlier or a < 0 or a >= len(self.E):
            return a, []
        q = self.E[a] @ self.Mb
        ks = np.array(earlier)
        ok = ks < len(self.E)
        r = np.zeros(len(ks))
        r[ok] = self.E[ks[ok]] @ q
        sc = sorted([(float(r[j]), j, int(ks[j])) for j in range(len(ks)) if r[j] > 0], key=lambda x: (-x[0], x[1]))[:_s2.TOP]
        z = sum(x[0] for x in sc) + 1.0
        return a, [(x[0] / z, x[2]) for x in sc]
