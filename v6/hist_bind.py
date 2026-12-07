"""EXPLORATORY (2026-12-07 overnight, QLM-BND-006): a BINDING story read: keys from where a word was said, not only
which word it was.

QLM-COMP-001 found BND-005's read is a distance-tagged bag of words: its key is e(w)K, the word's identity, so in
"mia went to the park . ben went to the school . mia was at the ___" park and school are addressed alike and the
read cannot prefer mia's place (binding margin 0; one-hop 0 exactly). Here each remembered token j also has a
CONTEXTUAL key: its own first-block state s_j (standardised; the state that predicted it, so it holds what led to it,
e.g. "mia went to the"), mapped by C:

    b_tj = softmax_j( (q_t Q).(e(w_j) K) + (q_t Qc).(s_j C) + q_t.U[:, d(j)] + beta[d(j)] )

Values are unchanged (VP[w_j] (I + M_d)). Qc (DQ x RC), C (DS x RC): an explicit bilinear addressing of named states
(permitted: bilinear addressing, softmax-normalised retrieval, weighted reads), learned by local credit through the
frozen INT block and readout, as BND-005. Qc = C = 0 is BND-005 exactly.
Prototype status: mechanism prototype (numpy reference)."""
import numpy as np
import scipy.sparse as sp

import hist as H

DS = H.DS


class HistBind(H.Hist):
    def __init__(self, seqs, sid, qf, Xb_std, VP, EMB, nvocab, win):
        super().__init__(seqs, sid, qf, Xb_std, VP, EMB, nvocab, win)
        lens = np.array([len(s) for s in seqs])
        off = np.r_[0, np.cumsum(lens)]
        prev = H.story_prev(sid, win)
        rows_of = [off[j] + np.flatnonzero(np.asarray(s) < nvocab) for j, s in enumerate(seqs)]
        src = []
        for i in range(len(seqs)):  # the same order as Hist's (pos, w, dist) construction
            toks = [rows_of[prev[i, d - 1]] for d in range(win, 0, -1) if prev[i, d - 1] >= 0 and len(rows_of[prev[i, d - 1]])]
            if toks:
                src.append(np.tile(np.concatenate(toks), lens[i]))
        self.src = np.concatenate(src) if src else np.zeros(0, dtype=np.int64)
        assert len(self.src) == len(self.pos)
        self.S = np.ascontiguousarray(Xb_std)

    def forward(self, th):
        if "C" not in th or not np.any(th["C"]):
            return super().forward(th)
        n, V2 = self.n, self.VP.shape[0]
        qq, EK = self.qf @ th["Q"], self.EMB @ th["K"]
        qU = self.qf @ th["U"]
        qc, SC = self.qf @ th["Qc"], self.S @ th["C"]
        sc = (qq[self.pos] * EK[self.w]).sum(1) + (qc[self.pos] * SC[self.src]).sum(1) + qU[self.pos, self.dist] + th["beta"][self.dist]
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
        return R, {"b": b, "BV": BV, "qq": qq, "EK": EK, "qc": qc, "SC": SC}

    def backward(self, th, c, g, groups, chunk=1000000):
        base = [k for k in groups if k not in ("Qc", "C")]
        need = any(k in groups for k in ("Q", "K", "U", "beta", "Qc", "C"))
        out = super().backward(th, c, g, base) if base else {}
        if not any(k in groups for k in ("Qc", "C")):
            return out
        assert need
        n, b = self.n, c["b"]
        a = np.empty(len(self.pos))
        for d in range(self.win):
            VM = self.VP + self.VP @ th["M"][d]
            m = self.mask[d]
            for i in range(0, len(m), chunk):
                j = m[i:i + chunk]
                a[j] = np.einsum("ij,ij->i", g[self.pos[j]], VM[self.w[j]])
        abar = np.bincount(self.pos, b * a, minlength=n)
        ds = b * (a - abar[self.pos])
        Dm = sp.csr_matrix((ds, (self.pos, self.src)), shape=(n, n))
        qc = c.get("qc", self.qf @ th["Qc"])
        SC = c.get("SC", self.S @ th["C"])
        if "Qc" in groups:
            out["Qc"] = self.qf.T @ (Dm @ SC)
        if "C" in groups:
            out["C"] = self.S.T @ (Dm.T @ qc)
        return out


def read_one(th, q, toks, dist, svec, sums, VP, EMB):
    """The binding read at ONE position: as hist.read_one, with svec (len(toks) x DS) the remembered tokens' states."""
    r = np.zeros(VP.shape[1])
    if len(toks):
        sc = (q @ th["Q"]) @ (EMB[toks] @ th["K"]).T + (q @ th["U"])[dist] + th["beta"][dist]
        if "C" in th and np.any(th["C"]):
            sc = sc + (q @ th["Qc"]) @ (svec @ th["C"]).T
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


class GenModelBind(H.GenModel):
    """GenModel with the binding read: push() also keeps each remembered token's standardised first-block state."""

    def push(self, ids):
        if not ids:
            return
        X = self._state(list(ids) + [self.G3.V])[1]
        S = (X - self.mu) / self.sd
        keep = np.flatnonzero(np.asarray(ids) < self.nvocab)
        sm = S.mean(0) if self.use_t else None
        self.hist = (self.hist + [(np.asarray(ids, dtype=np.int64)[keep], sm, S[keep])])[-self.win:]

    def read(self, q):
        h = self.hist[::-1]
        if not h:
            return np.zeros(self.D)
        toks = np.concatenate([x[0] for x in h])
        dist = np.concatenate([np.full(len(x[0]), d) for d, x in enumerate(h)])
        svec = np.concatenate([x[2] for x in h])
        sums = [x[1] for x in h] if self.use_t else []
        return read_one(self.st, q, toks, dist, svec, sums, self.VP, self.G3.EMB)

    def logits(self, prefix, all_positions=False):
        seq = list(prefix) + ([] if all_positions else [self.G3.V])
        F, X = self._state(seq)
        D = self.D
        out = []
        for t in (range(len(seq)) if all_positions else [len(prefix)]):
            x = X[t].copy()
            x[D:2 * D] += self.read(F["X0"][t, D:])
            s_ = (x - self.mu) / self.sd
            x[:self.DO] += ((s_ @ self.th["P"]) * (s_ @ self.th["R"])) @ self.th["O"]
            out.append(x @ self.st["W"][:-1] + self.st["W"][-1])
        return np.array(out) if all_positions else out[0]
