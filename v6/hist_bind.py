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
FUNC = set("the a an and to was he she it they of in his her said is with on for that had were at you i but so be not "
           "very then one day their them we me my up all too could would did do saw went time".split())


def content_mask(vocab):
    """Content words (alphabetic, not a function word), with END and the extra row False: BND-005's definition."""
    return np.array([w.isalpha() and w not in FUNC for w in vocab] + [False, False])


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

    def extra(self, th):
        """Further per-pair addressing scores (subclasses); 0 here."""
        return 0.0

    def forward(self, th):
        n, V2 = self.n, self.VP.shape[0]
        qq, EK = self.qf @ th["Q"], self.EMB @ th["K"]
        qU = self.qf @ th["U"]
        sc = (qq[self.pos] * EK[self.w]).sum(1) + qU[self.pos, self.dist] + th["beta"][self.dist] + self.extra(th)
        qc = SC = None
        if "C" in th and np.any(th["C"]):
            qc, SC = self.qf @ th["Qc"], self.S @ th["C"]
            sc = sc + (qc[self.pos] * SC[self.src]).sum(1)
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

    OWN = ("Qc", "C")

    def extra_grads(self, ds, groups):
        return {}

    def backward(self, th, c, g, groups, chunk=1000000):
        base = [k for k in groups if k not in self.OWN]
        out = super().backward(th, c, g, base) if base else {}
        if not any(k in groups for k in self.OWN):
            return out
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
        out.update(self.extra_grads(ds, groups))
        if not any(k in groups for k in ("Qc", "C")):
            return out
        Dm = sp.csr_matrix((ds, (self.pos, self.src)), shape=(n, n))
        qc = c["qc"] if c.get("qc") is not None else self.qf @ th["Qc"]
        SC = c["SC"] if c.get("SC") is not None else self.S @ th["C"]
        if "Qc" in groups:
            out["Qc"] = self.qf.T @ (Dm @ SC)
        if "C" in groups:
            out["C"] = self.S.T @ (Dm.T @ qc)
        return out


class HistLink(HistBind):
    """QLM-BND-007: MENTION LINKS. Sentences are linked when they share a content word (a graph over the story's
    sentences). A remembered token j (in sentence s) gets the addressing score
        G1[d] * link1(t, s) + G2[d] * link2(t, s)
    link1: s shares a content word with the current sentence's prefix (words before t);
    link2: s is not linked directly but shares a content word with a window sentence s' that is (two hops).
    G1, G2 (window each): learned scalars by local credit, as the rest of the read. Explicit named features of a sentence
    graph (permitted: graph operations, explicit conjunctions, weighted reads); nothing task-specific."""

    OWN = ("Qc", "C", "G1", "G2")

    def __init__(self, seqs, sid, qf, Xb_std, VP, EMB, nvocab, win, content):
        super().__init__(seqs, sid, qf, Xb_std, VP, EMB, nvocab, win)
        lens = np.array([len(s) for s in seqs])
        prev = H.story_prev(sid, win)
        cw = [set(int(x) for x in s if x < len(content) and content[x]) for s in seqs]
        l1, l2 = [], []
        for i in range(len(seqs)):
            ss = [prev[i, d - 1] for d in range(win, 0, -1) if prev[i, d - 1] >= 0 and any(x < nvocab for x in seqs[prev[i, d - 1]])]
            if not ss:
                continue
            nt = [sum(1 for x in seqs[j] if x < nvocab) for j in ss]
            # first[k]: the first prefix length after which sentence ss[k] is linked (inf if never)
            first = []
            for j in ss:
                f = next((t + 1 for t, x in enumerate(seqs[i]) if int(x) in cw[j]), 10 ** 9)
                first.append(f)
            share = [[bool(cw[a] & cw[b]) and a != b for b in ss] for a in ss]
            for t in range(lens[i]):
                d1 = [t >= f for f in first]
                d2 = [(not d1[k]) and any(d1[m] and share[k][m] for m in range(len(ss))) for k in range(len(ss))]
                l1.append(np.repeat(np.array(d1, dtype=float), nt))
                l2.append(np.repeat(np.array(d2, dtype=float), nt))
        self.l1 = np.concatenate(l1) if l1 else np.zeros(0)
        self.l2 = np.concatenate(l2) if l2 else np.zeros(0)
        assert len(self.l1) == len(self.pos), (len(self.l1), len(self.pos))

    def extra(self, th):
        out = 0.0
        if "G1" in th:
            out = out + th["G1"][self.dist] * self.l1 + th["G2"][self.dist] * self.l2
        return out

    def extra_grads(self, ds, groups):
        o = {}
        for k, l in (("G1", self.l1), ("G2", self.l2)):
            if k in groups:
                o[k] = np.array([(ds[m] * l[m]).sum() for m in self.mask])
        return o


def links(prefix, sents, content):
    """link1, link2 per window sentence (oldest first) for a prefix (token ids): as HistLink."""
    cw = [set(int(x) for x in s if x < len(content) and content[x]) for s in sents]
    pre = set(int(x) for x in prefix)
    d1 = [bool(c & pre) for c in cw]
    d2 = [(not d1[k]) and any(d1[m] and bool(cw[k] & cw[m]) and k != m for m in range(len(sents))) for k in range(len(sents))]
    return np.array(d1, dtype=float), np.array(d2, dtype=float)


def read_one(th, q, toks, dist, svec, sums, VP, EMB, l1=None, l2=None):
    """The binding read at ONE position: as hist.read_one, with svec (len(toks) x DS) the remembered tokens' states
    and l1, l2 their mention links (per token; HistLink)."""
    r = np.zeros(VP.shape[1])
    if len(toks):
        sc = (q @ th["Q"]) @ (EMB[toks] @ th["K"]).T + (q @ th["U"])[dist] + th["beta"][dist]
        if "G1" in th and l1 is not None:
            sc = sc + th["G1"][dist] * l1 + th["G2"][dist] * l2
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

    content = None  # set for a HistLink state: boolean per vocabulary id

    def read(self, q, prefix=()):
        h = self.hist[::-1]
        if not h:
            return np.zeros(self.D)
        toks = np.concatenate([x[0] for x in h])
        dist = np.concatenate([np.full(len(x[0]), d) for d, x in enumerate(h)])
        svec = np.concatenate([x[2] for x in h])
        sums = [x[1] for x in h] if self.use_t else []
        l1 = l2 = None
        if "G1" in self.st:
            a, b = links(prefix, [x[0] for x in h], self.content)
            l1 = np.concatenate([np.full(len(x[0]), a[k]) for k, x in enumerate(h)])
            l2 = np.concatenate([np.full(len(x[0]), b[k]) for k, x in enumerate(h)])
        return read_one(self.st, q, toks, dist, svec, sums, self.VP, self.G3.EMB, l1, l2)

    def logits(self, prefix, all_positions=False):
        seq = list(prefix) + ([] if all_positions else [self.G3.V])
        F, X = self._state(seq)
        D = self.D
        out = []
        for t in (range(len(seq)) if all_positions else [len(prefix)]):
            x = X[t].copy()
            x[D:2 * D] += self.read(F["X0"][t, D:], seq[:t])
            s_ = (x - self.mu) / self.sd
            x[:self.DO] += ((s_ @ self.th["P"]) * (s_ @ self.th["R"])) @ self.th["O"]
            out.append(x @ self.st["W"][:-1] + self.st["W"][-1])
        return np.array(out) if all_positions else out[0]
