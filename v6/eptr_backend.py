"""EXPLORATORY (2026-12-07, QLM-ARCH-003 candidate): an engine candidate plus an ENTITY-ADDRESSED COPY channel, as a
BENCH-001 research backend (loader `v6/eptr_backend.py:EptrBackend`, checkpoint = an eptr spec JSON):

    {"base_spec": "docs/tables/explore/candidates/dv3-ro100k-engine.json", "gamma": 2.0, "hops": 2,
     "salience_state": "runs/explore/bnd005-dv3-ro100k.npz"}

log p'(w) = log p_engine(w) + gamma s(w) - log Z (log-linear). s(w) is the largest weight of an earlier sentence that
contains w (weights scaled so the best sentence has 1). A sentence's weight is a softmax over sentences of the identity
overlap of rarity-weighted words with the current sentence's prefix. With `hops` successive reads, what read k finds is
added to read k+1's query. The only free parameters are gamma and hops, chosen on TinyStories dev bits. Salience is the
rarity given by the engine readout's bias, and word identity is equality. The engine model, including its own story
cache, is unchanged.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class EptrBackend:
    lossy_text = True

    def __init__(self, spec_path):
        import sys
        sys.path.insert(0, HERE)
        from engine_candidate import CandidateBackend
        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            self.spec = json.load(open(spec_path if os.path.isabs(spec_path) else os.path.join(cwd, spec_path)))
            self.inner = CandidateBackend(self.spec["base_spec"])
            W = np.load(self.spec["salience_state"])["W"]
        finally:
            os.chdir(cwd)
        self.gamma, self.hops = float(self.spec["gamma"]), int(self.spec["hops"])
        self.rho = float(self.spec.get("rho", 0.5))
        self.kv = bool(self.spec.get("kv", False))  # copy only words NOT already in the current prefix (key != value)
        self.recency = float(self.spec.get("recency", 0.0))  # sentence logit -= recency * sentences back
        self.topk = int(self.spec.get("topk", 0))  # > 0: boost only within the model's own top-k next words
        self.zerosum = bool(self.spec.get("zerosum", False))  # re-weight within the remembered words, mass kept
        self.carry = bool(self.spec.get("carry", False))  # query-state carry-over across a sentence boundary
        self.names_not_values = bool(self.spec.get("names_not_values", False))  # names address; they are not retrieved
        self.sharp = bool(self.spec.get("sharp", False))  # gate the read by the sharpness of its sentence weights
        self.resolve = bool(self.spec.get("resolve", False))  # ARCH-026: pronouns address their referent's sentences
        self.gamma_hi = float(self.spec["gamma_hi"]) if "gamma_hi" in self.spec else None  # ARCH-030
        self.k1_gate = float(self.spec.get("k1_gate", 1.0))
        b = W[-1][: self.inner.END]
        self.sal = np.r_[b.max() - b, 0.0]
        for k in ("END", "unk", "n_vocab", "empty_context_prefix", "words", "encode", "decode"):
            setattr(self, k, getattr(self.inner, k))
        if self.names_not_values or self.resolve:
            from entcons import name_mask
            self.namemask = name_mask(self)
        if self.resolve:
            self.gender, self.pron = name_classes(self)
        self.dot = self.inner.model.index["."]
        self.checkpoint_id = (f"eboost(gamma={self.gamma:g},hops={self.hops},rho={self.rho:g},kv={int(self.kv)},"
                              f"recency={self.recency:g},topk={self.topk},zerosum={int(self.zerosum)},carry={int(self.carry)},"
                              f"nnv={int(self.names_not_values)},sharp={int(self.sharp)},resolve={int(self.resolve)},"
                              f"gamma_hi={self.gamma_hi})+{self.inner.checkpoint_id}")
        self.path = spec_path

    def session(self, max_tokens):
        return _Session(self, self.inner.session(max_tokens))


def name_classes(be, thr=0.8):
    """ARCH-026: each name's pronoun class from the training text. Class A = he/his/him, B = she/her; a name's class
    is the class of the first pronoun after it, counted over the corpus (kept if at least thr of its pronouns agree)."""
    path = os.path.join(ROOT, "runs/explore/arch026-gender.npz")
    M = be.inner.model
    A = {M.index[w] for w in ("he", "his", "him") if w in M.index}
    B = {M.index[w] for w in ("she", "her") if w in M.index}
    pron = {t: 1 for t in A} | {t: 2 for t in B}
    if os.path.exists(path):
        return np.load(path)["g"], pron
    names = set(np.flatnonzero(be.namemask).tolist())
    cnt = np.zeros((be.n_vocab, 3))
    for line in open(os.path.join(ROOT, "data/ts/train.txt")):
        last = None
        for w in line.lower().split():
            i = M.index.get(w)
            if i is None:
                continue
            if i in names:
                last = i
            elif i in pron and last is not None:
                cnt[last, pron[i]] += 1; last = None
    tot = cnt[:, 1] + cnt[:, 2]
    g = np.zeros(be.n_vocab, np.int8)
    ok = tot >= 10
    g[ok & (cnt[:, 1] >= thr * tot)] = 1
    g[ok & (cnt[:, 2] >= thr * tot)] = 2
    np.savez(path, g=g)
    return g, pron


class _Session:
    def __init__(self, be, inner):
        self.be, self.inner, self.sents, self.cur = be, inner, [], []
        self.keys, self.res, self.last = [], set(), {}

    def _copy(self):
        """s(w): the largest weight of an earlier sentence containing w. Read k (k = 0..hops-1) has weight rho**k; read
        k+1 looks only for words new in what read k found, in sentences not yet read; weights are softmax
        probabilities over sentences (sum 1 per read)."""
        be = self.be
        self.gate = 0.0
        if not self.sents:
            return None
        sents = [set(k) for k in self.keys] if be.resolve else [set(s) for s in self.sents]
        q = {w: be.sal[w] for w in self.cur if w != be.unk and w < be.END}
        for w in self.res:  # a pronoun in the current sentence queries its referent
            q[w] = max(q.get(w, 0.0), be.sal[w])
        seen, read = set(q), np.zeros(len(sents), dtype=bool)
        kvset = list(self.cur)
        if be.carry and len(sents) > 1 and not any(sum(q.get(w, 0.0) for w in t) > 0 for t in sents[:-1]):
            # query-state carry-over: the current sentence matches nothing, so the previous sentence's words are the
            # query (that sentence is the query, not a source; its words are keys, not values)
            q = {w: be.sal[w] for w in self.sents[-1] if w != be.unk and w < be.END}
            seen |= set(q); read[-1] = True; kvset += list(self.sents[-1])
        tot = np.zeros(len(sents))
        for hop in range(be.hops):
            m = np.array([sum(q.get(w, 0.0) for w in s) if not read[i] else -np.inf for i, s in enumerate(sents)])
            ok = np.isfinite(m) & (m > 0)
            if be.recency:
                m = m - be.recency * (len(sents) - 1 - np.arange(len(sents)))
            if not ok.any():
                break
            wt = np.zeros(len(sents))
            wt[ok] = np.exp(m[ok] - m[ok].max())
            wt /= wt.sum()
            if be.sharp and hop == 0:
                k = int(ok.sum())
                self.gate = be.k1_gate if k == 1 else 0.0  # one matched sentence: as sharp as a read can be
                if k > 1:  # conditional read: informative only when the query picks out few sentences
                    pw = wt[wt > 0]; H = -(pw * np.log(pw)).sum()
                    gate = max(0.0, 1.0 - H / np.log(k))
                    self.gate = gate
                    wt = wt * gate
            tot += (be.rho ** hop) * wt
            nq = {}
            for i, s in enumerate(sents):
                if wt[i] > 0:
                    for w in s - seen:
                        nq[w] = nq.get(w, 0.0) + wt[i] * be.sal[w]
            read |= wt > 0.5
            seen |= set(nq)
            q = nq
        if not tot.any():
            return None
        sc = np.zeros(be.n_vocab)
        for i, s in enumerate(self.sents):
            if tot[i] > 0:
                a = np.array(s)
                sc[a] = np.maximum(sc[a], tot[i])
        if be.kv and kvset:
            sc[np.array(kvset)] = 0.0
        if be.names_not_values:
            sc[: len(be.namemask)][be.namemask] = 0.0
        return sc

    def _gamma(self):
        """ARCH-030: read strength follows the read's own sharpness: gamma + (gamma_hi - gamma) * gate."""
        if self.be.gamma_hi is None:
            return self.be.gamma
        return self.be.gamma + (self.be.gamma_hi - self.be.gamma) * self.gate

    def next_log_probs(self):
        lp = np.asarray(self.inner.next_log_probs())
        sc = self._copy()
        if sc is None:
            return lp
        sc = sc[: len(lp)]
        if self.be.topk:
            keep = np.argpartition(-lp, self.be.topk)[: self.be.topk]
            g = np.zeros_like(sc)
            g[keep] = sc[keep]
            sc = g
        if self.be.zerosum:
            R = np.unique(np.concatenate([np.array(x) for x in self.sents]))
            R = R[R < len(lp)]
            out = lp.copy()
            lpR = lp[R]
            mR = lpR.max()
            massR = mR + np.log(np.exp(lpR - mR).sum())
            zR = lpR + self._gamma() * sc[R]
            mz = zR.max()
            out[R] = zR - (mz + np.log(np.exp(zR - mz).sum())) + massR
            return out
        z = lp + self._gamma() * sc
        m = z.max()
        return z - (m + np.log(np.exp(z - m).sum()))

    def _advance(self, tok):
        tok = int(tok)
        be = self.be
        if tok == be.END:
            s = [w for w in self.cur if w != be.dot and w != be.unk]
            if s:
                self.sents.append(s)
                self.keys.append(set(s) | self.res)
            self.cur, self.res = [], set()
        else:
            self.cur.append(tok)
            if be.resolve:
                if tok < len(be.gender) and be.gender[tok]:
                    self.last[int(be.gender[tok])] = tok
                c = be.pron.get(tok)
                if c and c in self.last:
                    self.res.add(self.last[c])

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)])
        self.inner.push_unscored(int(tok))
        self._advance(tok)
        return lp

    def push_unscored(self, tok):
        self.inner.push_unscored(int(tok))
        self._advance(tok)
