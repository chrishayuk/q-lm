"""EXPLORATORY (2026-12-06, QLM-BND-005): a DISTANCE-AWARE read of the story's last WIN sentences.

COHERENCE-002: a read over the last three sentences (PREV values, PQC addressing) halves character breaks and buys them
back as restatement loops: the value of a word says WHAT was mentioned, not HOW LONG AGO, so the readout cannot tell
"an entity of this story" (reuse it) from "what was just said" (do not say it again). Here the read knows the distance:

    r_t += sum_j b_tj  VP[w_j] (I + M_d(j))            j over the tokens of the last WIN sentences, d(j) = 1..WIN back
    b_tj = softmax_j( (q_t Q).(e(w_j) K) + q_t.U[:, d(j)] + beta[d(j)] )
    r_t += sum_d  m_(i-d) T_d                           (TR) m_s: the mean first-block state of sentence s (standardised)

  M_d (D x D per distance): the value's transformation depends on how many sentences back the word was said
       (M = 0: BND-002's read over the window). Not absorbed by a readout refit: each distance has its own map.
  U, beta: the addressing may prefer a distance, by context (U) and overall (beta).
  T_d (192 x D per distance): a learned STATE TRANSITION -- what the state of an earlier sentence, as a whole, says about
       the next ones (its content is "what happened", not which words to copy).
All are weighted reads and linear maps of named quantities (no activation, no hidden stack), learned by local credit:
through the frozen readout, and through the INT block (v6/block2.py) when it is downstream (its bilinear form's
derivative is closed-form). VP is BND-001's table, frozen.
Prototype status: mechanism prototype (numpy reference); engine port pending."""
import numpy as np
import scipy.sparse as sp

DS = 192


def shapes(groups, D, DQ, win, r=8):
    full = {"Q": (DQ, r), "K": (D, r), "U": (DQ, win), "beta": (win,), "M": (win, D, D), "T": (win, DS, D)}
    return [(k, full[k]) for k in ("Q", "K", "U", "beta", "M", "T") if k in groups]


def zeros(D, DQ, win, r=8):
    return {k: np.zeros(s) for k, s in shapes(("Q", "K", "U", "beta", "M", "T"), D, DQ, win, r)}


def story_prev(sid, win):
    """prev[i, d-1]: the sentence d back in the same story, or -1."""
    n = len(sid)
    prev = np.full((n, win), -1, dtype=np.int64)
    sid = np.asarray(sid)
    for d in range(1, win + 1):
        ok = np.arange(n) >= d
        ok[d:] &= sid[d:] == sid[:-d]
        prev[ok, d - 1] = np.flatnonzero(ok) - d
    return prev


class Hist:
    """The read's structure for a list of sentences in story order (fit and dev frames)."""

    def __init__(self, seqs, sid, qf, Xb_std, VP, EMB, nvocab, win):
        self.win, self.VP, self.EMB, self.qf = win, VP, EMB, np.ascontiguousarray(qf)
        self.D, self.DQ = VP.shape[1], qf.shape[1]
        lens = np.array([len(s) for s in seqs])
        off = np.r_[0, np.cumsum(lens)]
        self.n = int(off[-1])
        prev = story_prev(sid, win)
        content = [np.asarray([x for x in s if x < nvocab], dtype=np.int64) for s in seqs]
        pos, w, dist = [], [], []
        for i in range(len(seqs)):
            toks, ds = [], []
            for d in range(win, 0, -1):
                j = prev[i, d - 1]
                if j >= 0 and len(content[j]):
                    toks.append(content[j])
                    ds.append(np.full(len(content[j]), d - 1))
            if toks:
                toks, ds = np.concatenate(toks), np.concatenate(ds)
                rows = np.arange(off[i], off[i + 1])
                pos.append(np.repeat(rows, len(toks)))
                w.append(np.tile(toks, len(rows)))
                dist.append(np.tile(ds, len(rows)))
        cat = lambda x: np.concatenate(x) if x else np.zeros(0, dtype=np.int64)  # noqa: E731
        self.pos, self.w, self.dist = cat(pos), cat(w), cat(dist)
        self.starts = np.flatnonzero(np.r_[True, self.pos[1:] != self.pos[:-1]]) if len(self.pos) else np.zeros(0, dtype=np.int64)
        self.segpos = self.pos[self.starts]
        self.mask = [np.flatnonzero(self.dist == d) for d in range(win)]
        # sentence summaries (TR): the mean standardised first-block state of each sentence
        self.SUM = np.add.reduceat(Xb_std, off[:-1], axis=0) / lens[:, None]
        sent = np.repeat(np.arange(len(seqs)), lens)
        self.sidx = prev[sent]  # n x win
        self.rows = [np.flatnonzero(self.sidx[:, d] >= 0) for d in range(win)]

    def forward(self, th):
        n, V2 = self.n, self.VP.shape[0]
        qq, EK = self.qf @ th["Q"], self.EMB @ th["K"]
        qU = self.qf @ th["U"]
        sc = (qq[self.pos] * EK[self.w]).sum(1) + qU[self.pos, self.dist] + th["beta"][self.dist]
        mx = np.zeros(n)
        mx[self.segpos] = np.maximum.reduceat(sc, self.starts)
        ex = np.exp(sc - mx[self.pos])
        b = ex / np.bincount(self.pos, ex, minlength=n)[self.pos]
        R = np.zeros((n, self.D))
        BV = []
        for d in range(self.win):
            m = self.mask[d]
            A = sp.csr_matrix((b[m], (self.pos[m], self.w[m])), shape=(n, V2))
            BV.append(A @ self.VP)
            R += BV[d] + BV[d] @ th["M"][d]
            if np.any(th["T"][d]):
                R[self.rows[d]] += self.SUM[self.sidx[self.rows[d], d]] @ th["T"][d]
        return R, {"b": b, "BV": BV, "qq": qq, "EK": EK}

    def backward(self, th, c, g, groups, chunk=1000000):
        """g = dL/dr (n x D). Gradients of the groups asked for, as a dict."""
        n, V2, b = self.n, self.VP.shape[0], c["b"]
        out = {}
        if "M" in groups:
            out["M"] = np.stack([c["BV"][d].T @ g for d in range(self.win)])
        if "T" in groups:
            out["T"] = np.stack([self.SUM[self.sidx[self.rows[d], d]].T @ g[self.rows[d]] for d in range(self.win)])
        if any(k in groups for k in ("Q", "K", "U", "beta")):
            a = np.empty(len(self.pos))
            for d in range(self.win):
                VM = self.VP + self.VP @ th["M"][d]
                m = self.mask[d]
                for i in range(0, len(m), chunk):
                    j = m[i:i + chunk]
                    a[j] = np.einsum("ij,ij->i", g[self.pos[j]], VM[self.w[j]])
            abar = np.bincount(self.pos, b * a, minlength=n)
            ds = b * (a - abar[self.pos])
            Dm = sp.csr_matrix((ds, (self.pos, self.w)), shape=(n, V2))
            if "Q" in groups:
                out["Q"] = self.qf.T @ (Dm @ c["EK"])
            if "K" in groups:
                out["K"] = self.EMB.T @ (Dm.T @ c["qq"])
            if "U" in groups:
                out["U"] = np.stack([self.qf.T @ np.bincount(self.pos[m], ds[m], minlength=n) for m in self.mask], axis=1)
            if "beta" in groups:
                out["beta"] = np.array([ds[m].sum() for m in self.mask])
        return out


def read_one(th, q, toks, dist, sums, VP, EMB):
    """The read at ONE position (generation): q its first-pass state (DQ), toks/dist the window's tokens and their
    distances (0 = previous sentence), sums[d] the summary of the sentence d+1 back (or None)."""
    r = np.zeros(VP.shape[1])
    if len(toks):
        sc = (q @ th["Q"]) @ (EMB[toks] @ th["K"]).T + (q @ th["U"])[dist] + th["beta"][dist]
        b = np.exp(sc - sc.max())
        b /= b.sum()
        for d in range(th["M"].shape[0]):
            m = dist == d
            if m.any():
                v = b[m] @ VP[toks[m]]
                r += v + v @ th["M"][d]
    for d, s in enumerate(sums):
        if s is not None:
            r += s @ th["T"][d]
    return r


class GenModel:
    """The sentence model with the story read, the INT block and the readout of one bnd005 state file, for generation:
    logits(prefix) at the next position, given the story's earlier sentences (push() after each one)."""

    def __init__(self, G3, arm, state_path, vp_path, nvocab, norm="runs/explore/blk001-norm.npz"):
        import block2
        z = np.load(state_path)
        self.st = {k: z[k] for k in z.files}
        self.G3, self.arm, self.nvocab, self.win, self.D = G3, arm, nvocab, int(self.st["win"]), G3.D
        self.VP = np.load(vp_path).reshape(G3.V + 2, G3.D)
        n = np.load(norm)
        self.mu, self.sd = n["mu"], n["sd"]
        self.th = block2.unpack("INT", self.st["INT"], m=len(self.st["INT"]) // (2 * DS + block2.DO))
        self.DO = block2.DO
        self.use_t = bool(np.any(self.st["T"]))
        self.hist = []

    def reset(self):
        self.hist = []

    def _state(self, seq):
        F = self.G3.frame(self.G3.pairs_safe([seq]), [seq], self.G3.pF, p2=self.G3.p2_of(self.arm))
        return F, self.G3.X_of(F, self.G3.theta(self.arm))

    def push(self, ids):
        """A completed sentence of the story (token ids, END excluded)."""
        if not ids:
            return
        sm = ((self._state(list(ids) + [self.G3.V])[1] - self.mu) / self.sd).mean(0) if self.use_t else None
        self.hist = (self.hist + [(np.asarray([w for w in ids if w < self.nvocab], dtype=np.int64), sm)])[-self.win:]

    def logits(self, prefix, all_positions=False):
        seq = list(prefix) + ([] if all_positions else [self.G3.V])
        F, X = self._state(seq)
        h = self.hist[::-1]  # most recent first: distance index 0 = the previous sentence
        toks = np.concatenate([x[0] for x in h]) if h else np.zeros(0, dtype=np.int64)
        dist = np.concatenate([np.full(len(x[0]), d) for d, x in enumerate(h)]) if h else np.zeros(0, dtype=np.int64)
        sums = [x[1] for x in h] if self.use_t else []
        D = self.D
        out = []
        for t in (range(len(seq)) if all_positions else [len(prefix)]):
            x = X[t].copy()
            x[D:2 * D] += read_one(self.st, F["X0"][t, D:], toks, dist, sums, self.VP, self.G3.EMB)
            s_ = (x - self.mu) / self.sd
            x[:self.DO] += ((s_ @ self.th["P"]) * (s_ @ self.th["R"])) @ self.th["O"]
            out.append(x @ self.st["W"][:-1] + self.st["W"][-1])
        return np.array(out) if all_positions else out[0]
