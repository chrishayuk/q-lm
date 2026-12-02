"""QLM-EMBED-001 E2c v0: the embedding-native block (plan revision 1).

Words only at the boundaries:
1. enter: e(w), a static learned embedding (rows normalised; START is the zero vector);
2. persistent state: h_t = normalise(sum_{j < t-1} GAMMA^(t-1-j) e(w_j)), carried node to node;
3. attention reads embeddings: r_t = sum_b alpha_b e(b) over S2-multi's reads;
4. contextual state s_t = [e(w_{t-1}); e(w_{t-2}); h_t; r_t], written to the node;
5. transformation: G k-means codebooks (K codes each) over views of s_t, the learned
   construction states, giving several overlapping discrete features per node;
6. decode: each code's counted evidence, log P(y | code) - log P(y | a), in the structured form
   (background plus sparse overrides), into the signed decoder.

Controls: ctl = "random" (random embeddings of the same shape), "nohist" (h = 0), "noread" (r = 0).
Prototype status: mechanism prototype; E2c v0 block: decayed history state, read embeddings, k-means codebooks
decoded by the signed decoder -> not ported (superseded by v6/fblock.py); parity: none.
"""
import time

import numpy as np
from sklearn.cluster import MiniBatchKMeans

GAMMA, K, BETA = 0.7, 1024, 1.0
VIEWS = {"cur.prev": (0, 1), "cur.hist": (0, 2), "cur.read": (0, 3), "all": (0, 1, 2, 3)}


class E2C:
    def __init__(self, enc, V, E, block, C1, N1, U, fit_sents=40000, ctl="", log=print, seed=0):
        self.V1, self.END = V + 1, V
        E = np.asarray(E, dtype=np.float64)[:V]
        if ctl == "random":
            E = np.random.default_rng(seed).normal(0, 1, E.shape)
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        self.E = np.vstack([E, np.zeros((2, E.shape[1]))])  # END row (never an input), START row
        self.d, self.ctl, self.block = E.shape[1], ctl, block
        self.C1, self.N1, self.U = C1, N1, U
        t0 = time.time()
        X, Y = [], []
        for i, s in enumerate(enc[:fit_sents]):
            seq = list(s) + [self.END]
            for t, y in enumerate(seq):
                X.append(self.state(seq[:t]))
                Y.append(y)
            if i % 10000 == 9999:
                log(f"E2c states: {i + 1} sentences, {len(X)} positions ({time.time() - t0:.0f}s)")
        X, Y = np.array(X, dtype=np.float32), np.array(Y)
        self.km, self.counts, self.n = {}, {}, {}
        for g, parts in VIEWS.items():
            Xg = self._view(X, parts)
            km = MiniBatchKMeans(K, random_state=seed, batch_size=8192, n_init=3, max_iter=100).fit(Xg)
            codes = km.predict(Xg)
            c = np.zeros((K, self.V1), np.int32)
            np.add.at(c, (codes, Y), 1)
            self.km[g], self.counts[g], self.n[g] = km, c, c.sum(1)
            used = np.count_nonzero(self.n[g])
            log(f"E2c codebook {g}: {used} of {K} codes used; median positions per code {int(np.median(self.n[g][self.n[g] > 0]))}")
        log(f"E2c fitted on {len(X)} positions from {min(fit_sents, len(enc))} training sentences, d {self.d}, ctl '{ctl}' ({time.time() - t0:.0f}s)")

    def _view(self, X, parts):
        d = self.d
        return np.hstack([X[:, p * d:(p + 1) * d] for p in parts])

    def state(self, prefix):
        d, E = self.d, self.E
        t = len(prefix)
        cur = E[prefix[-1]] if t >= 1 else E[-1]
        prev = E[prefix[-2]] if t >= 2 else E[-1]
        h = np.zeros(d)
        if t >= 3 and self.ctl != "nohist":
            ids = np.array(prefix[:-2])
            w = GAMMA ** np.arange(len(ids) - 1, -1, -1)
            h = w @ E[ids]
            h /= max(np.linalg.norm(h), 1e-12)
        r = np.zeros(d)
        if t >= 2 and self.ctl != "noread":
            for al, b in self.block.merged_reads(list(prefix)):
                r += al * E[b]
        return np.concatenate([cur, prev, h, r])

    def codes(self, prefix):
        s = self.state(prefix)[None, :].astype(np.float32)
        return {g: int(self.km[g].predict(self._view(s, parts))[0]) for g, parts in VIEWS.items()}

    def _pa(self, prefix):
        a = prefix[-1] if prefix else -1
        c1, n1 = self.C1[a], self.N1[a]
        pa = np.array(self.U, dtype=np.float64) * BETA
        for y, c in c1.items():
            pa[y] += c
        return pa / (n1 + BETA)

    def descriptors(self, prefix):
        pa = self._pa(prefix)
        out = []
        for g, code in self.codes(prefix).items():
            c, n = self.counts[g][code], int(self.n[g][code])
            supp = np.flatnonzero(c)
            cst = float(np.log(BETA / (n + BETA)))
            vals = np.log((c[supp] + BETA * pa[supp]) / (n + BETA)) - np.log(pa[supp])
            out.append((cst, -1, -1, None, None, supp.astype(np.int64), vals))
        return out

    def dense(self, prefix):
        pa = self._pa(prefix)
        return [np.log((self.counts[g][code] + BETA * pa) / (self.n[g][code] + BETA)) - np.log(pa)
                for g, code in self.codes(prefix).items()]
