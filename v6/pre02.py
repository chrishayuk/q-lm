"""PRE-02 (2026-12-07, exploratory): does a higher-level prediction of the NEXT SENTENCE's representation help the
word model choose what happens next? General mechanism, nothing story-specific: a sentence representation z, and a
log-linear tilt of the frozen model's next-word distribution toward it,
    log p'(v | ctx, z) = log p(v | ctx) + beta * g_z(v) - log sum_u p(u | ctx) exp(beta * g_z(u)).
Representation (corpus statistics only): content-word vectors U from PPMI over within-sentence co-occurrence on the
training text, truncated SVD; z(s) = normalised mean of U over s's content words; g_z = U z.
Arms (PRE-01 items, frozen cr1-em underneath):
  A   baseline (beta = 0)
  B   lexical oracle: g = indicator of the TRUE sentence's content words (positive control; leaks the answer)
  C   latent oracle: z = z(TRUE)                               Crand: z of a random other-story sentence (control)
  D   learned: z_hat = ridge regression of z(s_t) on [z(s_{t-1}), mean z(s_<t), z(s_0)] (preceding context only)
beta per arm: fitted by likelihood of true next sentences on a training slice disjoint from the ridge slice.
    python3 v6/pre02.py N SPEC     env PRE02_DIM (64)"""
import os, sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lamdev as LD
import pre01 as P

TRAIN = os.path.expanduser("~/chris-source/training-corpus/pretrain/data/tinystories-v2/train.txt")
DIM = int(os.environ.get("PRE02_DIM", "64"))
BETAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def train_stories():
    by = {}
    for s, i in zip(open(TRAIN), open(TRAIN + ".story")):
        by.setdefault(int(i), []).append(s.strip())
    return [v for _, v in sorted(by.items())]


class Rep:
    def __init__(self, be, st):
        V = be.n_vocab
        self.words = [be.decode([i]) for i in range(V)]
        idx = {w: i for i, w in enumerate(self.words)}
        self.idx = idx
        cnt = np.zeros(V)
        sents = [[idx[w] for w in s.split() if w in idx] for story in st for s in story]
        for s in sents:
            np.add.at(cnt, s, 1)
        top = set(np.argsort(-cnt)[:150].tolist())
        self.content = np.array([i not in top and cnt[i] >= 5 and any(ch.isalpha() for ch in self.words[i]) for i in range(V)])
        rows, cols = [], []
        for s in sents:
            c = sorted({i for i in s if self.content[i]})
            for a in c:
                for b in c:
                    if a != b:
                        rows.append(a); cols.append(b)
        M = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(V, V)).tocsr()
        M.sum_duplicates()
        tot = M.sum(); r = np.asarray(M.sum(1)).ravel(); c = np.asarray(M.sum(0)).ravel() ** 0.75; c = c / c.sum() * tot
        M = M.tocoo()
        pmi = np.log(M.data * tot / (r[M.row] * c[M.col] + 1e-12) + 1e-12)
        keep = pmi > 0
        M = sp.coo_matrix((pmi[keep], (M.row[keep], M.col[keep])), shape=(V, V)).tocsr()
        u, s, _ = svds(M, k=DIM)
        U = u * np.sqrt(s)
        U[~self.content] = 0
        n = np.linalg.norm(U, axis=1, keepdims=True); n[n == 0] = 1
        self.U = U / n

    def z(self, sent):
        ids = [self.idx[w] for w in sent.split() if w in self.idx and self.content[self.idx[w]]]
        if not ids:
            return np.zeros(DIM)
        v = self.U[ids].mean(0); n = np.linalg.norm(v)
        return v / n if n else v

    def feats(self, ctx):
        zs = [self.z(s) for s in ctx]
        return np.concatenate([zs[-1], np.mean(zs, 0), zs[0], [1.0]])

    def lexical(self, sent):
        g = np.zeros(len(self.words))
        for w in sent.split():
            i = self.idx.get(w)
            if i is not None and self.content[i]:
                g[i] = 1.0
        return g


def transition(rep, st):
    """D2: directional association between sentences, PPMI(a in s_{t-1} -> b in s_t) over content words (the bigram
    idea one level up). Returns a sparse V x V matrix."""
    V = len(rep.words); rows, cols = [], []
    ids = lambda s: sorted({rep.idx[w] for w in s.split() if w in rep.idx and rep.content[rep.idx[w]]})
    for story in st:
        prev = None
        for sent in story:
            cur = ids(sent)
            if prev:
                for a in prev:
                    rows.extend([a] * len(cur)); cols.extend(cur)
            prev = cur
    M = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(V, V)).tocsr(); M.sum_duplicates()
    tot = M.sum(); r = np.asarray(M.sum(1)).ravel(); c = np.asarray(M.sum(0)).ravel() ** 0.75; c = c / c.sum() * tot
    M = M.tocoo(); pmi = np.log(M.data * tot / (r[M.row] * c[M.col] + 1e-12) + 1e-12); keep = (pmi > 0) & (M.data >= 3)
    return sp.coo_matrix((pmi[keep], (M.row[keep], M.col[keep])), shape=(V, V)).tocsr()


def d2(rep, T, ctx):
    ids = [rep.idx[w] for w in ctx[-1].split() if w in rep.idx and rep.content[rep.idx[w]]]
    if not ids:
        return np.zeros(len(rep.words))
    return np.asarray(T[ids].mean(0)).ravel()


def position(rep, st, nb=8):
    """P: PPMI of a content word with the sentence's index in the story (bucket min(t, nb-1)). Returns nb x V."""
    V = len(rep.words); C = np.zeros((nb, V))
    for story in st:
        for t, sent in enumerate(story):
            for w in set(sent.split()):
                i = rep.idx.get(w)
                if i is not None and rep.content[i]:
                    C[min(t, nb - 1), i] += 1
    tot = C.sum(); pm = np.log((C * tot + 1e-9) / (C.sum(1, keepdims=True) * C.sum(0, keepdims=True) + 1e-9))
    pm[C < 3] = 0
    return np.maximum(pm, 0)


def ridge(rep, st, lam=1.0):
    X, Y = [], []
    for story in st:
        for t in range(1, len(story)):
            X.append(rep.feats(story[:t])); Y.append(rep.z(story[t]))
    X, Y = np.array(X), np.array(Y)
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def positions(be, ctx, cand):
    """Per-position (full log-prob vector, target id) of cand after ctx."""
    s = be.session(4096)
    for x in P.prefix(be, ctx):  # protocol v3: ctx a list of sentences (v1 encoded a joined string with no END)
        s.push_unscored(x)
    out = []
    for x in be.encode(cand):
        out.append((np.asarray(s.next_log_probs(), dtype=np.float64), x)); s.push_unscored(x)
    return out


def tilted(pos, g, beta):
    tot = 0.0
    for lp, x in pos:
        if beta == 0:
            tot += lp[x]; continue
        a = lp + beta * g; m = a.max()
        tot += a[x] - (m + np.log(np.exp(a - m).sum()))
    return tot


if __name__ == "__main__":
    n, spec = int(sys.argv[1]), sys.argv[2]
    t0 = time.time(); be = LD.load(spec); st = train_stories()
    rep = Rep(be, st[:20000]); print(f"rep built {time.time() - t0:.0f}s", flush=True)
    W = ridge(rep, st[:5000]); T = transition(rep, st[:20000]); PM = position(rep, st[:20000])
    # ridge quality on the development items (cosine of predicted vs true next z; vs copying the last sentence)
    its = P.items(n, 1)
    cz = [(rep.feats(it["ctx"]) @ W, rep.z(it["cand"][0]), rep.z(it["ctx"][-1]), rep.z(it["cand"][1])) for it in its]
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print("ridge cos(pred,TRUE) %.3f  cos(pred,LATER) %.3f  cos(last,TRUE) %.3f" % (
        np.mean([cos(p, t) for p, t, _, _ in cz]), np.mean([cos(p, l) for p, _, _, l in cz]), np.mean([cos(l, t) for _, t, l, _ in cz])), flush=True)
    # fit beta per arm on a training slice disjoint from the ridge slice (stories 15000-15149, one cut each)
    rng = np.random.default_rng(3); fit = []
    for story in st[15000:15150]:
        if len(story) >= 4:
            t = int(rng.integers(1, len(story))); o = st[int(rng.integers(0, 5000))]
            fit.append((story[:t], story[t], o[int(rng.integers(len(o)))]))
    arms = {} if os.environ.get("PRE02_ONLY") else {}
    arms = {"B": lambda c, true, oth: rep.lexical(true), "C": lambda c, true, oth: rep.U @ rep.z(true),
            "Crand": lambda c, true, oth: rep.U @ rep.z(oth), "D": lambda c, true, oth: rep.U @ (rep.feats(c) @ W),
            "D2": lambda c, true, oth: d2(rep, T, c),
            "P": lambda c, true, oth: PM[min(len(c), len(PM) - 1)],
            "D2P": lambda c, true, oth: d2(rep, T, c) + PM[min(len(c), len(PM) - 1)]}
    ll = {a: np.zeros(len(BETAS)) for a in arms}; nw = 0
    for c, true, oth in fit:
        pos = positions(be, list(c), true); nw += len(pos)
        for a, f in arms.items():
            g = f(c, true, oth)
            ll[a] += [tilted(pos, g, b) for b in BETAS]
    beta = {}
    for a in arms:
        k = int(np.argmax(ll[a])); beta[a] = BETAS[k]
        print(f"fit {a:5s} beta {BETAS[k]:5.2f}  d bits/token vs base {-(ll[a][k] - ll[a][0]) / nw / np.log(2):+.4f}", flush=True)
    # PRE-01 items: TRUE vs distractors with the tilt (oracles built from TRUE; Crand from another story; D from context)
    rng = np.random.default_rng(5); res = {a: [] for a in ["A"] + list(arms)}
    for it in its:
        ctx = list(it["ctx"]); o = st[int(rng.integers(0, 5000))]; oth = o[int(rng.integers(len(o)))]
        pos = [positions(be, ctx, c) for c in it["cand"]]; prior = [P.score(be, "", c) for c in it["cand"]]
        nwd = [len(c.split()) for c in it["cand"]]
        res["A"].append({"raw": [tilted(p, None, 0) for p in pos], "prior": prior, "nw": nwd})
        for a, f in arms.items():
            g = f(it["ctx"], it["cand"][0], oth)
            res[a].append({"raw": [tilted(p, g, beta[a]) for p in pos], "prior": prior, "nw": nwd})
    for a, r in res.items():
        for r_ in r:
            r_["pmi"] = [x - y for x, y in zip(r_["raw"], r_["prior"])]
        P.report(f"pre02-{a}", r)
    print(f"({time.time() - t0:.0f}s)")
