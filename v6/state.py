"""ARCH-031: contextual state with transitions (an associative memory keyed by entity, with class slots).

State. For each entity e seen in the document, a set of slots; a slot is a distributional word class (k-means over the
corpus SVD-64 embeddings, data/ts/embed-100000-svd-64.npz; the classes are not named or listed). state[e][c] holds the
latest word of class c asserted about e, with the time it was written.
Transition. At the end of each declarative sentence, its subject (the first entity token; a pronoun stands for the most
recent entity) gets every content word w of the sentence written into slot class(w), overwriting the previous value of
that class (an update, not an accumulation). Every other entity o in the sentence gets the subject written into slot
class(subject) (the reverse link: the football's holder, the kitchen's occupant). Questions (sentences ending in "?")
assert nothing and write nothing.
Focus. The entities of the current sentence (and the subject a pronoun stands for) are the focus; while the current
sentence has named none yet, the focus is the previous sentence's (a question's entities address the answer).
Read. The focus entities address their slots: every current
value v gets weight 1; values that are entities are read again (a successive read) at weight rho. The next-token
distribution is re-weighted log-linearly: lp + gamma * weight, renormalised.
Entities are corpus statistics: name-like words (entcons.name_mask) and noun-like words (preceded by a determiner or
possessive in at least `det_thr` of their occurrences), outside the 150 most frequent words.
Spec: {"ctx_state": true, "base_spec", "gamma", "rho", "k", "det_thr"}.
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DETS = ("the", "a", "an", "his", "her", "my", "their", "your")
PRONOUNS = ("he", "she", "it", "they", "him", "her", "them")


def classes(k, seed=0):
    path = os.path.join(ROOT, f"runs/explore/arch031-classes-k{k}.npy")
    if os.path.exists(path):
        return np.load(path)
    X = np.load(os.path.join(ROOT, "data/ts/embed-100000-svd-64.npz"))["matrix"].astype(np.float64)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(30):  # spherical k-means (Lloyd iterations)
        a = np.argmax(X @ C.T, axis=1)
        for j in range(k):
            m = X[a == j]
            if len(m):
                C[j] = m.sum(0) / max(np.linalg.norm(m.sum(0)), 1e-9)
    np.save(path, a)
    return a


def entity_mask(be, det_thr):
    path = os.path.join(ROOT, f"runs/explore/arch031-ent-{det_thr}.npy")
    if os.path.exists(path):
        return np.load(path)
    from entcons import name_mask
    from onlinecopy import frequent_ids
    M = be.model
    c = collections.Counter(); d = collections.Counter()
    for line in open(os.path.join(ROOT, "data/ts/train.txt")):
        w = line.lower().split()
        c.update(w)
        d.update(w[i] for i in range(1, len(w)) if w[i - 1] in DETS)
    m = np.zeros(be.n_vocab, bool)
    for w, n in c.items():
        i = M.index.get(w)
        if i is not None and w.isalpha() and n >= 20 and d[w] / n >= det_thr:
            m[i] = True
    nm = name_mask(be)
    m[: len(nm)] |= nm
    m[frequent_ids(be, 150)] = False
    np.save(path, m)
    return m


class StateBackend:
    lossy_text = True

    def __init__(self, spec_path):
        sys.path.insert(0, HERE)
        import lamdev as LD
        from onlinecopy import frequent_ids
        cwd = os.getcwd(); os.chdir(ROOT)
        try:
            self.spec = json.load(open(spec_path if os.path.isabs(spec_path) else os.path.join(cwd, spec_path)))
            self.inner = LD.load(self.spec["base_spec"])
            for k in ("END", "unk", "n_vocab", "empty_context_prefix", "encode", "decode", "words"):
                setattr(self, k, getattr(self.inner, k))
            m = self.inner
            while not hasattr(m, "model"):
                m = m.inner
            self.model = m.model
            self.cls = classes(int(self.spec["k"]))
            self.ent = entity_mask(self, float(self.spec["det_thr"]))
            self.content = np.ones(self.n_vocab, bool)
            self.content[frequent_ids(self, 150)] = False
            self.content[[self.unk, self.END]] = False
        finally:
            os.chdir(cwd)
        ix = self.model.index
        self.pron = {ix[w] for w in PRONOUNS if w in ix}
        self.qmark = ix.get("?")
        self.gamma, self.rho = float(self.spec["gamma"]), float(self.spec["rho"])
        self.carry = bool(self.spec.get("carry", False))
        self.checkpoint_id = (f"state(k={self.spec['k']},det={self.spec['det_thr']},gamma={self.gamma:g},"
                              f"rho={self.rho:g},carry={int(self.carry)})+{self.inner.checkpoint_id}")
        self.path = spec_path

    def session(self, max_tokens):
        return _StS(self, self.inner.session(max_tokens))


class _StS:
    def __init__(self, be, inner):
        self.be, self.inner = be, inner
        self.state = collections.defaultdict(dict)  # entity -> {class: (word, time)}
        self.cur, self.t, self.last_ent = [], 0, None
        self.prev_focus = []

    def _subject(self, toks):
        for w in toks:
            if self.be.ent[w] if w < len(self.be.ent) else False:
                return w
            if w in self.be.pron and self.last_ent is not None:
                return self.last_ent
        return None

    def _focus(self, toks):
        be, q = self.be, []
        for w in toks:
            if w < len(be.ent) and be.ent[w]:
                q.append(w)
            elif w in be.pron and self.last_ent is not None:
                q.append(self.last_ent)
        return q

    def _commit(self):
        be, toks = self.be, self.cur
        self.cur = []
        self.prev_focus = self._focus(toks) if be.carry else []
        if not toks or (be.qmark is not None and be.qmark in toks):
            return
        s = self._subject(toks)
        if s is None:
            return
        self.t += 1
        ents = []
        for w in toks:
            if w == s or w >= len(be.content) or not be.content[w]:
                continue
            self.state[s][int(be.cls[w])] = (w, self.t)
            if be.ent[w]:
                ents.append(w)
        for o in ents:
            self.state[o][int(be.cls[s])] = (s, self.t)
        self.last_ent = s

    def _weights(self):
        be = self.be
        q = self._focus(self.cur) or self.prev_focus
        if not q:
            return None
        wt = {}
        for e in set(q):
            for v, _ in self.state.get(e, {}).values():
                wt[v] = max(wt.get(v, 0.0), 1.0)
                if be.rho and be.ent[v]:
                    for v2, _ in self.state.get(v, {}).values():
                        if v2 != e:
                            wt[v2] = max(wt.get(v2, 0.0), be.rho)
        for e in q:
            wt.pop(e, None)
        return wt or None

    def next_log_probs(self):
        lp = np.asarray(self.inner.next_log_probs())
        wt = self._weights() if self.be.gamma else None
        if not wt:
            return lp
        out = lp.copy()
        ids = np.fromiter(wt.keys(), int); w = np.fromiter(wt.values(), float)
        keep = ids < len(out)
        out[ids[keep]] += self.be.gamma * w[keep]
        m = out.max()
        return out - (m + np.log(np.exp(out - m).sum()))

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)]); self.push_unscored(tok); return lp

    def push_unscored(self, tok):
        t = int(tok); self.inner.push_unscored(t)
        if t == self.be.END:
            self._commit()
        else:
            self.cur.append(t)
