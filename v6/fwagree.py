"""EXPLORATORY (2026-12-07, QLM-ARCH-019): function-word agreement. F = the 150 most frequent alphabetic words of
train.txt. From train.txt (same data), S[u, w] = log P(w occurs in a window | u occurred earlier in it) / P(w), the window
being the current and previous sentence, clipped to [-3, 3], for u, w in F. Term: lp(x) += beta * mean over the distinct
u in F seen in the window so far of S[u, x], for x in F. beta is fitted by max likelihood on TinyStories fit stories.
    python3 v6/fwagree.py build SPEC | collect SPEC OUT.pkl | fit OUT.pkl"""
import collections, json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = "runs/explore/arch019-fw.npz"


def build(spec):
    import lamdev as LD
    be = LD.load(spec); M = be.model
    sents = [l.lower().split() for l in open("data/ts/train.txt")]
    cnt = collections.Counter(w for s in sents for w in s if w.isalpha())
    F = [w for w, _ in cnt.most_common(150)]; fi = {w: i for i, w in enumerate(F)}; n = len(F)
    co = np.zeros((n, n)); base = np.zeros(n); cu = np.zeros(n); tot = 0
    prev = []
    for s in sents:
        seen = set(fi[w] for w in prev if w in fi)
        for w in s:
            if w in fi:
                j = fi[w]
                for u in seen:
                    co[u, j] += 1
                base[j] += 1
                seen.add(j)
        for w in set(prev + s):
            pass
        tot += len(s)
        # cu[u]: number of positions at which u had been seen in the window
        seen2 = set(fi[w] for w in prev if w in fi)
        for w in s:
            for u in seen2:
                cu[u] += 1
            if w in fi:
                seen2.add(fi[w])
        prev = s
    P = base / tot
    S = np.log((co + 0.5) / (cu[:, None] + 1.0)) - np.log(P[None, :] + 1e-12)
    S = np.clip(S, -3, 3)
    ids = np.array([M.index.get(w, -1) for w in F])
    np.savez(OUT, S=S, ids=ids)
    i, j = fi["he"], fi["she"]
    print("S[he,she] %.2f S[he,his] %.2f S[she,her] %.2f S[she,he] %.2f" % (S[i, j], S[i, fi["his"]], S[j, fi["her"]], S[j, i]))


class FW:
    def __init__(self):
        z = np.load(OUT); self.S, self.ids = z["S"], z["ids"]; self.pos = {int(t): k for k, t in enumerate(self.ids) if t >= 0}

    def term(self, window_ids):
        us = sorted(set(self.pos[t] for t in window_ids if t in self.pos))
        if not us:
            return None
        return self.S[us].mean(0)


if __name__ == "__main__" and sys.argv[1] == "build":
    build(sys.argv[2])
if __name__ == "__main__" and sys.argv[1] == "collect":
    import lamdev as LD
    be = LD.load(sys.argv[2]); fw = FW(); valid = fw.ids >= 0; idv = fw.ids[valid]
    lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
    st = {}
    for i, (s, l) in enumerate(zip(sid, lines)):
        st.setdefault(s, []).append((i, l))
    out = {}
    for part, docs in (("fit", [" ".join(l for _, l in v) for v in st.values() if v[0][0] < 3000][:80]),
                       ("held", [" ".join(l for _, l in v) for v in st.values() if v[0][0] >= 3000][:100])):
        R = []
        for d in docs:
            ids = be.encode(d + " ."); s = be.session(len(ids) + 8); prev, cur = [], []
            for y in ids:
                lp = np.asarray(s.next_log_probs()); t = fw.term(prev + cur)
                if t is None:
                    R.append((lp[y], None, None, 0.0))
                else:
                    tv = t[valid]; R.append((lp[y], lp[idv], tv, float(tv[list(idv).index(y)]) if y in set(idv) else 0.0))
                s.push_unscored(y)
                if y == be.END:
                    prev, cur = cur, []
                else:
                    cur.append(y)
        out[part] = R
    pickle.dump(out, open(sys.argv[3], "wb"))
if __name__ == "__main__" and sys.argv[1] == "fit":
    from scipy.optimize import minimize_scalar
    D = pickle.load(open(sys.argv[2], "rb"))
    def nll(b, R):
        t = 0.0
        for ly, lF, tv, ty in R:
            if lF is None:
                t -= ly; continue
            pF = np.exp(lF); Z = 1 - pF.sum() + (pF * np.exp(b * tv)).sum()
            t -= ly + b * ty - np.log(Z)
        return t / len(R)
    r = minimize_scalar(nll, bounds=(-2, 3), args=(D["fit"],), method="bounded"); b = r.x
    print("beta %.3f held-out delta %+.4f bits/token" % (b, (nll(b, D["held"]) - nll(0.0, D["held"])) / np.log(2)))
    json.dump({"beta": b}, open("docs/tables/explore/arch-019.json", "w"))
