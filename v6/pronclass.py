"""ARCH-021: pronoun-class consistency. Classes from ARCH-019's train-text co-occurrence table (anchors "he", "she" only):
A = {x in F: S[he,x] - S[she,x] > 1.5}, B = {x: S[she,x] - S[he,x] > 1.5}. Features at a position: x in B while the
document so far has A-class tokens and no B-class token (and symmetrically). One log-linear gain, fitted by max
likelihood on TinyStories fit stories; held-out reported."""
import pickle, sys, json
import numpy as np
sys.path.insert(0, "v6")
import lamdev as LD
z = np.load("runs/explore/arch019-fw.npz"); S, ids = z["S"], z["ids"]
words = open("ckpt/ctx100k-ro30000-H1@3+K4@3-coopFR/vocab.txt").read().split()
ix = {w: i for i, w in enumerate(words)}; pos = {int(t): k for k, t in enumerate(ids)}
he, she = pos[ix["he"]], pos[ix["she"]]
A = [int(ids[k]) for k in range(len(ids)) if ids[k] >= 0 and S[he, k] - S[she, k] > 1.5]
Bc = [int(ids[k]) for k in range(len(ids)) if ids[k] >= 0 and S[she, k] - S[he, k] > 1.5]
print("A:", [words[i] for i in A], "B:", [words[i] for i in Bc])
if sys.argv[1] == "collect":
    be = LD.load(sys.argv[2])
    lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
    st = {}
    for i, (s, l) in enumerate(zip(sid, lines)):
        st.setdefault(s, []).append((i, l))
    out = {}
    sA, sB = set(A), set(Bc)
    for part, docs in (("fit", [" ".join(l for _, l in v) for v in st.values() if v[0][0] < 3000][:80]),
                       ("held", [" ".join(l for _, l in v) for v in st.values() if v[0][0] >= 3000][:100])):
        R = []
        for d in docs:
            ids_ = be.encode(d + " ."); s = be.session(len(ids_) + 8); na = nb = 0
            for y in ids_:
                lp = np.asarray(s.next_log_probs()); p = np.exp(lp)
                if na and not nb:
                    m, f = p[Bc].sum(), int(y in sB)
                elif nb and not na:
                    m, f = p[A].sum(), int(y in sA)
                else:
                    m, f = 0.0, 0
                R.append((lp[y], m, f)); s.push_unscored(y); na += y in sA; nb += y in sB
        out[part] = np.array(R)
    pickle.dump(out, open(sys.argv[3], "wb"))
if sys.argv[1] == "fit":
    from scipy.optimize import minimize_scalar
    D = pickle.load(open(sys.argv[2], "rb"))
    nll = lambda g, A_: -np.mean(A_[:, 0] + g * A_[:, 2] - np.log(1 - A_[:, 1] + A_[:, 1] * np.exp(g)))
    for k in ("fit", "held"):
        X = D[k]; print(k, "opposite-class mass %.4f realised %.4f" % (X[:, 1].mean(), X[:, 2].mean()))
    g = minimize_scalar(nll, bounds=(-5, 3), args=(D["fit"],), method="bounded").x
    print("g %.3f held-out delta %+.4f bits/token" % (g, (nll(g, D["held"]) - nll(0, D["held"])) / np.log(2)))
