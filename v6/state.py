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

ARCH-034, the learned read ("stats": PATH). Instead of a fixed boost, a mixture with a context-dependent weight:
    p = (1 - lam(ctx)) p_model + lam(ctx) p_state,
    p_state(v) proportional to weight(v) * P(class(v) | ctx, qword) over the focus's slot values,
    lam(ctx) = (hits(ctx) + a) / (n(ctx) + a + b),
ctx = the last two tokens, qword = the first token of the previous sentence when it was a question. n(ctx) counts the
positions of the pre-training text (stories + the QA component) where the state had values to offer after ctx, hits(ctx)
those where the next token was one of them, and the class table counts the class of the hit. The model thus learns from
data WHEN to answer from the state and WHICH slot is asked for; nothing about questions is written into it.
    python3 v6/state.py stats SPEC OUT.pkl N_STORY_LINES QA_FULL.txt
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
            if self.spec.get("ent_by_class"):  # entityhood generalises through the class (rare names join common ones)
                fq = np.zeros(self.n_vocab, bool); fq[frequent_ids(self, 150)] = True
                n = min(len(self.cls), len(self.ent))
                for c in range(int(self.spec["k"])):
                    m = np.flatnonzero(self.cls[:n] == c)
                    if len(m) and self.ent[m].mean() >= float(self.spec["ent_by_class"]):
                        self.ent[m[~fq[m]]] = True
            self.content = np.ones(self.n_vocab, bool)
            self.content[frequent_ids(self, 150)] = False
            self.content[[self.unk, self.END]] = False
            alpha = np.zeros(self.n_vocab, bool)
            for w_, i_ in self.model.index.items():
                if i_ < self.n_vocab and w_.isalpha():
                    alpha[i_] = True
            self.content &= alpha  # punctuation is never a slot value
        finally:
            os.chdir(cwd)
        ix = self.model.index
        self.pron = {ix[w] for w in PRONOUNS if w in ix}
        self.qmark = ix.get("?")
        self.colon = ix.get(":")
        self.gamma, self.rho = float(self.spec["gamma"]), float(self.spec["rho"])
        self.carry = bool(self.spec.get("carry", False))
        self.recency = float(self.spec.get("recency", 0.0))  # 0: no decay (ARCH-032); else weight recency ** age
        self.topic = bool(self.spec.get("topic", False))
        self.consume = bool(self.spec.get("consume", False))  # in-context entities: a sentence's leading content word
        self.stats = None
        if "stats" in self.spec:
            import pickle
            sp = self.spec["stats"]
            self.stats = pickle.load(open(sp if os.path.isabs(sp) else os.path.join(ROOT, sp), "rb"))
            self.lam_a, self.lam_b = float(self.spec.get("lam_a", 0.5)), float(self.spec.get("lam_b", 2.0))
            self.n_cls = int(self.spec["k"])
            self.post_k = float(self.spec.get("post_k", 0.0))
            self.beta = float(self.spec.get("beta", 0.0))
            self.use_em = bool(self.spec.get("lam_em", False))
        self.checkpoint_id = (f"state(ebc={self.spec.get('ent_by_class')},k={self.spec['k']},det={self.spec['det_thr']},gamma={self.gamma:g},"
                              f"rho={self.rho:g},carry={int(self.carry)},rec={self.recency:g},topic={int(self.topic)},consume={int(self.consume)},stats={self.spec.get('stats')},post_k={self.spec.get('post_k')},beta={self.spec.get('beta', 0)},em={int(bool(self.spec.get('lam_em')))})+{self.inner.checkpoint_id}")
        self.path = spec_path

    def session(self, max_tokens):
        return _StS(self, self.inner.session(max_tokens))


class _StS:
    def __init__(self, be, inner):
        self.be, self.inner = be, inner
        self.state = collections.defaultdict(dict)  # entity -> {class: (word, time)}
        self.cur, self.t, self.last_ent = [], 0, None
        self.prev_focus = []
        self.prev_q = None  # first token of the previous sentence, when it was a question
        self.hist = []
        self.read_key = None  # the context key at which the last pushed token was a state value (ARCH-035)
        self.used = set()  # ARCH-036: values read and emitted in the current sentence (consumed until it ends)
        self._pend = None

    def _subject(self, toks):
        be = self.be
        if be.topic:
            p = max((i + 1 for i, w in enumerate(toks) if w == be.colon), default=0)  # after a "label :"
            if p < len(toks):
                w = toks[p]
                if w in be.pron and self.last_ent is not None:
                    return self.last_ent
                if w < len(be.content) and be.content[w]:
                    return w
        for j, w in enumerate(toks):
            if j + 1 < len(toks) and toks[j + 1] == self.be.colon:
                continue  # "label :"
            if self.be.ent[w] if w < len(self.be.ent) else False:
                return w
            if w in self.be.pron and self.last_ent is not None:
                return self.last_ent
        return None

    def _focus(self, toks):
        be, q = self.be, []
        for j, w in enumerate(toks):
            if j + 1 < len(toks) and toks[j + 1] == be.colon:
                continue  # "label :"
            if (w < len(be.ent) and be.ent[w]) or (be.topic and w in self.state):
                q.append(w)
            elif w in be.pron and self.last_ent is not None:
                q.append(self.last_ent)
        return q

    def _commit(self):
        be, toks = self.be, self.cur
        self.cur = []
        self.used = set()
        self.prev_focus = self._focus(toks) if be.carry else []
        self.prev_q = None
        if toks and be.qmark is not None and be.qmark in toks:  # the question word: first token after a "label :"
            cut = max((i + 1 for i, w in enumerate(toks) if w == be.colon), default=0)
            self.prev_q = toks[cut] if cut < len(toks) else toks[0]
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
        wt, rec = {}, be.recency
        for e in set(q):
            sl = self.state.get(e, {})
            tmax = max((tw for _, tw in sl.values()), default=0)
            for v, tw in sl.values():
                a = rec ** (tmax - tw) if rec else 1.0  # newer facts about e dominate (an update)
                wt[v] = max(wt.get(v, 0.0), a)
                if be.rho and v < len(be.ent) and (be.ent[v] or v in self.state):
                    s2 = self.state.get(v, {})
                    t2 = max((tw for _, tw in s2.values()), default=0)
                    for v2, tw2 in s2.values():
                        if v2 != e:
                            wt[v2] = max(wt.get(v2, 0.0), be.rho * a * (rec ** (t2 - tw2) if rec else 1.0))
        for e in q:
            wt.pop(e, None)
        if be.consume:
            for v in self.used:
                wt.pop(v, None)
        return wt or None

    def key(self):
        h = self.hist
        return (h[-2] if len(h) > 1 else -1, h[-1] if h else -1)

    def _mix(self, lp, wt):
        be, st = self.be, self.be.stats
        k = self.key()
        n, hit = st["n"].get(k, 0), st["hit"].get(k, 0)
        lam = (hit + be.lam_a) / (n + be.lam_a + be.lam_b)
        if be.use_em and k in st.get("lam_em", {}):  # ARCH-038: maximum-likelihood mixture weight
            lam = st["lam_em"][k]
        cc = st["cls"].get((k, self.prev_q)) or st["cls"].get((k, None)) or {}
        tot = sum(cc.values())
        ids = np.fromiter(wt.keys(), int); w = np.fromiter(wt.values(), float)
        keep = ids < len(lp); ids, w = ids[keep], w[keep]
        pc = np.array([(cc.get(int(be.cls[i]), 0) + 1.0 / be.n_cls) / (tot + 1.0) for i in ids])
        ps = w * pc
        if be.beta and len(ps):  # ARCH-037: values weighted by the model's own fit to the context
            z = be.beta * lp[ids]; ps = ps * np.exp(z - z.max())
        if not len(ps) or ps.sum() <= 0:
            return lp
        ps = ps / ps.sum()
        p = (1 - lam) * np.exp(lp)
        np.add.at(p, ids, lam * ps)
        return np.log(np.maximum(p, 1e-300))

    def _post(self, lp):
        be = self.be
        pc = be.stats.get("post", {}).get(self.read_key)
        if not pc or not be.post_k:
            return lp
        n = sum(pc.values()); pmax = max(pc.values()) / n
        mu = n / (n + be.post_k) * pmax ** 2  # evidence x concentration: only a decided continuation acts
        p = (1 - mu) * np.exp(lp)
        ids = np.fromiter(pc.keys(), int); c = np.fromiter(pc.values(), float)
        keep = ids < len(p)
        np.add.at(p, ids[keep], mu * c[keep] / c[keep].sum())
        return np.log(np.maximum(p, 1e-300))

    def next_log_probs(self):
        lp = np.asarray(self.inner.next_log_probs())
        if self.be.stats is not None:
            wt = self._weights()
            self._pend = (self.key(), wt)
            out = self._mix(lp, wt) if wt else lp
            return self._post(out) if self.read_key is not None else out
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
        t = int(tok)
        if self.inner is not None:
            self.inner.push_unscored(t)
            if self.be.stats is not None:
                k, wt = self._pend if self._pend is not None else (self.key(), self._weights())
                self.read_key = k if wt and t in wt else None
                self._pend = None
                if self.read_key is not None:
                    self.used.add(t)
        self.hist.append(t)
        if t == self.be.END:
            self._commit()
        else:
            self.cur.append(t)


def build_stats(spec, out, n_lines, qa_full):
    """One pass of the state machinery (no model) over the first n_lines story sentences of data/ts/train.txt and the
    QA component's full documents; counts as in the module docstring."""
    import pickle
    be = StateBackend(spec)
    n, hit, cls = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    post = collections.defaultdict(collections.Counter)  # ARCH-035: what follows a token read from the state, by context
    lines = open(os.path.join(ROOT, "data/ts/train.txt")).read().splitlines()[:n_lines]
    sid = [int(x) for x in open(os.path.join(ROOT, "data/ts/train.txt.story"))][:n_lines]
    docs = collections.OrderedDict()
    for s_, line in zip(sid, lines):
        docs.setdefault(s_, []).append(line)
    docs = list(docs.values())
    cur = []
    for line in open(qa_full):  # QA documents: a new document starts after an answer line
        cur.append(line.strip())
        if line.startswith(("answer :", "a :")) or (len(cur) > 1 and cur[-2].endswith("?") and not line.startswith(("answer", "a :"))):
            docs.append(cur); cur = []
    for d in docs:
        s = _StS(be, None)
        last_hit = None
        for line in d:
            for t in be.encode(line.lower()) + [be.END]:
                if last_hit is not None:
                    post[last_hit][t] += 1
                last_hit = None
                wt = s._weights()
                if wt:
                    k = s.key(); n[k] += 1
                    if t in wt:
                        hit[k] += 1; last_hit = k
                        c = int(be.cls[t]); cls[(k, s.prev_q)][c] += 1; cls[(k, None)][c] += 1
                s.push_unscored(t)
    pickle.dump({"n": dict(n), "hit": dict(hit), "cls": {k: dict(v) for k, v in cls.items()},
                 "post": {k: dict(v) for k, v in post.items()}}, open(out, "wb"))
    print("contexts", len(n), "positions", sum(n.values()), "hits", sum(hit.values()))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "stats":
    sys.path.insert(0, HERE)
    build_stats(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
