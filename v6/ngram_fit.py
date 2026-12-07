"""ARCH-014 fit: p = (1 - lam) p_qlm + lam p_ng, lam = sigmoid(a + b log(1 + n3) + c log(1 + n2)), n3/n2 the training
counts of the current 3/2-token context. Fitted on TinyStories fit stories (line < 3000, 80), reported on the held-out 100."""
import json, sys, pickle
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, "v6")
import lamdev as LD
from ngram import NGram
spec = sys.argv[1]; be = LD.load(spec); ng = NGram("runs/explore/arch014-kn4.npz")
lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
st = {}
for i, (s, l) in enumerate(zip(sid, lines)):
    st.setdefault(s, []).append((i, l))
fit = [" ".join(l for _, l in v) for v in st.values() if v[0][0] < 3000][:80]
held = [" ".join(l for _, l in v) for v in st.values() if v[0][0] >= 3000][:100]


def collect(docs):
    R = []
    for d in docs:
        ids = be.encode(d + " ."); s = be.session(len(ids) + 8); ctx = [be.END]
        for y in ids:
            lq = float(s.push(y)); pn = ng.dist(ctx)[y]; n3, n2 = ng.ctx_counts(ctx)
            R.append((lq, np.log(max(pn, 1e-12)), np.log1p(n3), np.log1p(n2), y == be.unk)); ctx.append(y)
    return np.array(R)


F, H = collect(fit), collect(held)
pickle.dump((F, H), open(sys.argv[2], "wb"))


def nll(p, A):
    lam = 1 / (1 + np.exp(-(p[0] + p[1] * A[:, 2] + p[2] * A[:, 3])))
    return -np.mean(np.logaddexp(np.log1p(-lam + 1e-12) + A[:, 0], np.log(lam + 1e-12) + A[:, 1]))


L2 = np.log(2)
print(f"held-out bits/token: QLM {-H[:, 0].mean() / L2:.4f}  KN4 alone {-H[:, 1].mean() / L2:.4f}")
for name, free in (("const lam", [1, 0, 0]), ("gated", [1, 1, 1])):
    p = minimize(lambda q: nll(np.array(q) * free, F), np.zeros(3), method="Nelder-Mead").x * free
    d = (nll(p, H) + H[:, 0].mean()) / L2
    dd = -np.logaddexp(np.log1p(-1 / (1 + np.exp(-(p[0] + p[1] * H[:, 2] + p[2] * H[:, 3]))) + 1e-12) + H[:, 0], np.log(1 / (1 + np.exp(-(p[0] + p[1] * H[:, 2] + p[2] * H[:, 3]))) + 1e-12) + H[:, 1]) / L2 + H[:, 0] / L2
    print(f"{name}: params {np.round(p, 3)} held-out delta {d:+.4f} ± {dd.std(ddof=1) / np.sqrt(len(dd)):.4f} bits/token")
    json.dump({"a": p[0], "b": p[1], "c": p[2]}, open(f"docs/tables/explore/arch-014-{name.replace(' ', '')}.json", "w"))
