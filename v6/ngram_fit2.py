"""ARCH-017: gate v2. lam = sigmoid(a + b log(1+n3) + c log(1+n2) + d log(1+n1) + e maxlp_qlm + f H_qlm), with n1 the number of
distinct followers of the last token, maxlp_qlm and H_qlm the contextual model's top log-prob and entropy. Fitted on
TinyStories fit stories only; reported on held-out TS."""
import json, sys, pickle
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, "v6")
import lamdev as LD
from ngram import NGram, B
spec = sys.argv[1]; be = LD.load(spec); ng = NGram("runs/explore/arch014-kn4.npz")
lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
st = {}
for i, (s, l) in enumerate(zip(sid, lines)):
    st.setdefault(s, []).append((i, l))
fit = [" ".join(l for _, l in v) for v in st.values() if v[0][0] < 3000][:80]
held = [" ".join(l for _, l in v) for v in st.values() if v[0][0] >= 3000][:100]


def n1(ctx):
    a, b = np.searchsorted(ng.k[2], [int(ctx[-1]) << B, (int(ctx[-1]) + 1) << B]); return float(b - a)


def collect(docs):
    R = []
    for d in docs:
        ids = be.encode(d + " ."); s = be.session(len(ids) + 8); ctx = [be.END]
        for y in ids:
            lq = np.asarray(s.next_log_probs()); pn = ng.dist(ctx)[y]; n3, n2 = ng.ctx_counts(ctx)
            p = np.exp(lq); H = -(p * lq).sum()
            R.append((lq[y], np.log(max(pn, 1e-12)), np.log1p(n3), np.log1p(n2), np.log1p(n1(ctx)), lq.max(), H))
            s.push_unscored(y); ctx = (ctx + [y])[-3:]
    return np.array(R)


F, Hd = collect(fit), collect(held)
pickle.dump((F, Hd), open("/private/tmp/claude-501/s/586850512694/scratchpad/ng2.pkl", "wb"))


def lam(p, A):
    return 1 / (1 + np.exp(-(p[0] + A[:, 2:7] @ p[1:6])))


def nll(p, A):
    l = lam(p, A); return -np.mean(np.logaddexp(np.log1p(-l + 1e-12) + A[:, 0], np.log(l + 1e-12) + A[:, 1]))


p = minimize(nll, np.zeros(6), args=(F,), method="L-BFGS-B").x
print("gate v2", np.round(p, 3), "held-out delta %+.4f bits/token" % ((nll(p, Hd) + Hd[:, 0].mean()) / np.log(2)))
print("mean lam held %.3f; lam when n2=n3=0: %.3f (n %d)" % (lam(p, Hd).mean(), lam(p, Hd)[(Hd[:, 2] == 0) & (Hd[:, 3] == 0)].mean(), ((Hd[:, 2] == 0) & (Hd[:, 3] == 0)).sum()))
json.dump(dict(zip("abcdef", map(float, p))), open("docs/tables/explore/arch-017-gate.json", "w"))
