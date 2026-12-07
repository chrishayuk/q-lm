"""EXPLORATORY (2026-12-07, QLM-ARCH-015): entity consistency. name(x) is corpus-derived name-likeness: the share of
x's occurrences in train.txt directly preceded by "named" is at least THR, and x occurs at least 20 times. No list of
entities. Log-linear terms: lp'(x) = lp(x) + g_new [name(x), x not yet in the document] + g_old [name(x), x in it],
active once the document has at least one completed sentence. (g_new, g_old) are fitted by max likelihood on
TinyStories dev fit stories.
    python3 v6/entcons.py collect SPEC OUT.pkl | fit OUT.pkl"""
import collections, json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
THR = 0.02


def name_mask(be):
    M = be.model if hasattr(be, "model") else be.inner.model
    c = collections.Counter(); n = collections.Counter()
    for l in open(os.path.join(os.path.dirname(HERE), "data/ts/train.txt")):
        w = l.lower().split()
        c.update(w)
        n.update(w[i + 1] for i in range(len(w) - 1) if w[i] == "named")
    m = np.zeros(be.END + 1, bool)
    for w, k in c.items():
        i = M.index.get(w)
        if i is not None and k >= 20 and n[w] / k >= THR:
            m[i] = True
    return m


def speaker_mask(be, thr=0.01, min_count=50):
    """ARCH-027: character nouns from corpus statistics: words (not names, not pronouns) directly followed by "said"
    in at least thr of their occurrences ("the girl said", "mom said"). No list of words."""
    M = be.model if hasattr(be, "model") else be.inner.model
    c = collections.Counter(); n = collections.Counter()
    for l in open(os.path.join(os.path.dirname(HERE), "data/ts/train.txt")):
        w = l.lower().split()
        c.update(w)
        n.update(w[i] for i in range(len(w) - 1) if w[i + 1] == "said")
    m = np.zeros(be.END + 1, bool)
    pron = {"he", "she", "they", "it", "i", "we", "you", "him", "her", "his", "them"}
    for w, k in c.items():
        i = M.index.get(w)
        if i is not None and w.isalpha() and w not in pron and k >= min_count and n[w] / k >= thr:
            m[i] = True
    from onlinecopy import frequent_ids
    m[frequent_ids(be, 150)] = False  # function words ("and said") are not characters
    return m


class EntBackend:
    lossy_text = True

    def __init__(self, spec_path):
        import lamdev as LD
        root = os.path.dirname(HERE); cwd = os.getcwd(); os.chdir(root)
        try:
            self.spec = json.load(open(spec_path if os.path.isabs(spec_path) else os.path.join(cwd, spec_path)))
            self.inner = LD.load(self.spec["base_spec"])
        finally:
            os.chdir(cwd)
        for k in ("END", "unk", "n_vocab", "empty_context_prefix", "encode", "decode", "words"):
            setattr(self, k, getattr(self.inner, k))
        self.model = self.inner.model if hasattr(self.inner, "model") else self.inner.inner.model
        self.names = name_mask(self); self.gn, self.go = float(self.spec["g_new"]), float(self.spec["g_old"])
        self.gc = float(self.spec.get("g_char", 0.0))  # ARCH-027: a character noun not yet in the document
        if self.gc:
            self.chars = speaker_mask(self) & ~self.names
        self.checkpoint_id = f"entcons(new={self.gn:.3g},old={self.go:.3g})+{self.inner.checkpoint_id}"
        self.path = spec_path

    def session(self, max_tokens):
        return _ES(self, self.inner.session(max_tokens))


class _ES:
    def __init__(self, be, inner):
        self.be, self.inner, self.seen, self.sents = be, inner, np.zeros(be.END + 1, bool), 0

    def next_log_probs(self):
        lp = np.asarray(self.inner.next_log_probs())
        if self.sents == 0:
            return lp
        nm = self.be.names[: len(lp)]; sn = self.seen[: len(lp)]
        out = lp + self.be.gn * (nm & ~sn) + self.be.go * (nm & sn)
        if self.be.gc:
            out = out + self.be.gc * (self.be.chars[: len(lp)] & ~sn)
        m = out.max(); return out - (m + np.log(np.exp(out - m).sum()))

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)]); self.push_unscored(tok); return lp

    def push_unscored(self, tok):
        self.inner.push_unscored(int(tok)); self.seen[int(tok)] = True
        if int(tok) == self.be.END:
            self.sents += 1


if __name__ == "__main__" and sys.argv[1] == "collect":
    import lamdev as LD
    be = LD.load(sys.argv[2]); names = name_mask(be)
    print("name-like words:", int(names.sum()), [be.model.word(i) for i in np.where(names)[0][:40]] if hasattr(be, "model") else "")
    lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
    st = {}
    for i, (s, l) in enumerate(zip(sid, lines)):
        st.setdefault(s, []).append((i, l))
    out = {}
    for part, docs in (("fit", [" ".join(l for _, l in v) for v in st.values() if v[0][0] < 3000][:80]),
                       ("held", [" ".join(l for _, l in v) for v in st.values() if v[0][0] >= 3000][:100])):
        R = []
        for d in docs:
            ids = be.encode(d + " ."); s = be.session(len(ids) + 8); seen = np.zeros(be.END + 1, bool); k = 0
            for y in ids:
                lp = np.asarray(s.next_log_probs())
                if k > 0:
                    p = np.exp(lp); nm = names[: len(lp)]; sn = seen[: len(lp)]
                    R.append((lp[y], p[nm & ~sn].sum(), p[nm & sn].sum(), int(names[y] and not seen[y]), int(names[y] and seen[y])))
                else:
                    R.append((lp[y], 0.0, 0.0, 0, 0))
                s.push_unscored(y); seen[y] = True; k += y == be.END
        out[part] = np.array(R)
    pickle.dump(out, open(sys.argv[3], "wb"))
if __name__ == "__main__" and sys.argv[1] == "fit":
    from scipy.optimize import minimize
    D = pickle.load(open(sys.argv[2], "rb"))
    def nll(g, A):
        Z = 1 - A[:, 1] - A[:, 2] + A[:, 1] * np.exp(g[0]) + A[:, 2] * np.exp(g[1])
        return -np.mean(A[:, 0] + g[0] * A[:, 3] + g[1] * A[:, 4] - np.log(Z))
    for k in ("fit", "held"):
        A = D[k]; print(k, "positions", len(A), "new-name targets", int(A[:, 3].sum()), "old-name targets", int(A[:, 4].sum()),
                        "mass new %.4f old %.4f" % (A[:, 1].mean(), A[:, 2].mean()))
    g = minimize(nll, np.zeros(2), args=(D["fit"],), method="Nelder-Mead").x
    H = D["held"]; print("g_new %.3f g_old %.3f held-out delta %+.4f bits/token" % (g[0], g[1], (nll(g, H) - nll(np.zeros(2), H)) / np.log(2)))
    json.dump({"g_new": g[0], "g_old": g[1]}, open("docs/tables/explore/arch-015.json", "w"))


class PronBackend:
    """ARCH-021 term over any backend: x in the opposite pronoun class of a single-class document gets + g.
    Classes A, B from runs/explore/arch019-fw.npz (anchors he/she, margin 1.5). Spec: {"base_spec", "g_pron"}."""
    lossy_text = True

    def __init__(self, spec_path):
        import lamdev as LD
        root = os.path.dirname(HERE); cwd = os.getcwd(); os.chdir(root)
        try:
            self.spec = json.load(open(spec_path if os.path.isabs(spec_path) else os.path.join(cwd, spec_path)))
            self.inner = LD.load(self.spec["base_spec"])
            z = np.load("runs/explore/arch019-fw.npz")
        finally:
            os.chdir(cwd)
        for k in ("END", "unk", "n_vocab", "empty_context_prefix", "encode", "decode", "words"):
            setattr(self, k, getattr(self.inner, k))
        self.model = self.inner.model
        S, ids = z["S"], z["ids"]; pos = {int(t): k for k, t in enumerate(ids)}
        he, she = pos[self.model.index["he"]], pos[self.model.index["she"]]
        self.A = np.array([int(ids[k]) for k in range(len(ids)) if ids[k] >= 0 and S[he, k] - S[she, k] > 1.5])
        self.B = np.array([int(ids[k]) for k in range(len(ids)) if ids[k] >= 0 and S[she, k] - S[he, k] > 1.5])
        self.g = float(self.spec["g_pron"])
        self.checkpoint_id = f"pron(g={self.g:.3g})+{self.inner.checkpoint_id}"
        self.path = spec_path

    def session(self, max_tokens):
        return _PS(self, self.inner.session(max_tokens))


class _PS:
    def __init__(self, be, inner):
        self.be, self.inner, self.na, self.nb = be, inner, 0, 0
        self.sA, self.sB = set(be.A.tolist()), set(be.B.tolist())

    def next_log_probs(self):
        lp = np.asarray(self.inner.next_log_probs())
        opp = self.be.B if (self.na and not self.nb) else self.be.A if (self.nb and not self.na) else None
        if opp is None:
            return lp
        out = lp.copy(); out[opp] += self.be.g
        m = out.max(); return out - (m + np.log(np.exp(out - m).sum()))

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)]); self.push_unscored(tok); return lp

    def push_unscored(self, tok):
        self.inner.push_unscored(int(tok)); t = int(tok); self.na += t in self.sA; self.nb += t in self.sB
