"""EXPLORATORY (2026-12-07, QLM-ARCH-016): progression vs restatement. Feature r_L(x) = 1 if the last L-1 tokens of
the current sentence followed by x occur in an EARLIER sentence of the document (L = 3, 4). Log-linear gains fitted by
max likelihood on TinyStories fit stories (the training data decides whether restating is penalised or rewarded).
    python3 v6/norestate.py collect SPEC OUT.pkl | fit OUT.pkl"""
import json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def cands(prev_sents, cur, L):
    """Tokens x such that cur[-(L-1):] + [x] occurs in an earlier sentence."""
    if len(cur) < L - 1:
        return set()
    ctx = tuple(cur[-(L - 1):]); out = set()
    for s in prev_sents:
        for i in range(len(s) - L + 1):
            if tuple(s[i:i + L - 1]) == ctx:
                out.add(s[i + L - 1])
    return out


class NRBackend:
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
        self.model = self.inner.model
        self.g3, self.g4 = float(self.spec["g3"]), float(self.spec["g4"])
        self.checkpoint_id = f"norestate(g3={self.g3:.3g},g4={self.g4:.3g})+{self.inner.checkpoint_id}"
        self.path = spec_path

    def session(self, max_tokens):
        return _NR(self, self.inner.session(max_tokens))


class _NR:
    def __init__(self, be, inner):
        self.be, self.inner, self.prev, self.cur = be, inner, [], [be.END]

    def next_log_probs(self):
        lp = np.asarray(self.inner.next_log_probs())
        c3 = cands(self.prev, self.cur, 3)
        if not c3:
            return lp
        out = lp.copy()
        for x in c3:
            out[x] += self.be.g3
        for x in cands(self.prev, self.cur, 4):
            out[x] += self.be.g4
        m = out.max(); return out - (m + np.log(np.exp(out - m).sum()))

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)]); self.push_unscored(tok); return lp

    def push_unscored(self, tok):
        tok = int(tok); self.inner.push_unscored(tok)
        if tok == self.be.END:
            self.prev.append(self.cur + [tok]); self.cur = [tok]
        else:
            self.cur.append(tok)


if __name__ == "__main__" and sys.argv[1] == "collect":
    import lamdev as LD
    be = LD.load(sys.argv[2])
    lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
    st = {}
    for i, (s, l) in enumerate(zip(sid, lines)):
        st.setdefault(s, []).append((i, l))
    out = {}
    for part, docs in (("fit", [" ".join(l for _, l in v) for v in st.values() if v[0][0] < 3000][:80]),
                       ("held", [" ".join(l for _, l in v) for v in st.values() if v[0][0] >= 3000][:100])):
        R = []
        for d in docs:
            ids = be.encode(d + " ."); s = be.session(len(ids) + 8); prev, cur = [], [be.END]
            for y in ids:
                lp = np.asarray(s.next_log_probs()); p = np.exp(lp)
                c3 = cands(prev, cur, 3); c4 = cands(prev, cur, 4)
                only3 = list(c3 - c4); both = list(c4 & c3); c4o = list(c4 - c3)
                R.append((lp[y], p[only3].sum(), p[both].sum(), p[c4o].sum(), int(y in c3 and y not in c4), int(y in c3 and y in c4), int(y in c4 and y not in c3)))
                s.push_unscored(y)
                if y == be.END:
                    prev.append(cur + [y]); cur = [y]
                else:
                    cur.append(y)
        out[part] = np.array(R)
    pickle.dump(out, open(sys.argv[3], "wb"))
if __name__ == "__main__" and sys.argv[1] == "fit":
    from scipy.optimize import minimize
    D = pickle.load(open(sys.argv[2], "rb"))
    def nll(g, A):
        e3, e34, e4 = np.exp(g[0]), np.exp(g[0] + g[1]), np.exp(g[1])
        Z = 1 - A[:, 1] - A[:, 2] - A[:, 3] + A[:, 1] * e3 + A[:, 2] * e34 + A[:, 3] * e4
        return -np.mean(A[:, 0] + g[0] * (A[:, 4] + A[:, 5]) + g[1] * (A[:, 5] + A[:, 6]) - np.log(Z))
    for k in ("fit", "held"):
        A = D[k]; print(k, "mass on restating tokens %.4f, targets restating %.4f" % ((A[:, 1] + A[:, 2] + A[:, 3]).mean(), (A[:, 4] + A[:, 5] + A[:, 6]).mean()))
    g = minimize(nll, np.zeros(2), args=(D["fit"],), method="Nelder-Mead").x
    H = D["held"]; print("g3 %.3f g4 %.3f held-out delta %+.4f bits/token" % (g[0], g[1], (nll(g, H) - nll(np.zeros(2), H)) / np.log(2)))
    json.dump({"g3": g[0], "g4": g[1]}, open("docs/tables/explore/arch-016.json", "w"))
