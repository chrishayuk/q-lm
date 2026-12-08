"""GRAPH-PRE-05 extensions (2026-12-08), all closed form or EM over cached states (labelled research spike).

  cache  N SEED...     per PRE-01 item: the context sentences' states and the 4 candidates' states
                       -> runs/graphpre/states-sS.npz ; the training triples -> runs/graphpre/states-train.npz;
                       held-out story sequences (training text 170000-174999, not used for fitting) -> states-seq.npz
  mix    K...          05G: a MIXTURE of K linear transition operators fitted by EM (mixture of linear regressions,
                       isotropic Gaussian noise per component, constant mixing weights; no categories). Candidates are
                       scored by log p(m(c) | context) = log sum_k pi_k N(m(c); x W_k, s_k^2 I); K=1 is the single
                       operator under the same likelihood. Reports TRUE>LATER/PAST/OTHER and 4-way on sets 1 and 2.
  recur  H             05D: recursive prediction on held-out stories. From an observed pair (t-1, t), predict t+1,
                       then feed the PREDICTION back to predict t+2, ... up to horizon H; at each horizon: cosine to
                       the observed state, rank of the observed state among the story's other sentences, against the
                       same horizon predicted from observed inputs (one step from the truth) and the mean-state
                       baseline. Shows whether errors accumulate and whether re-anchoring on observations corrects them.
    python3 v6/graphpre05x.py cache 300 1 2 ;  python3 v6/graphpre05x.py mix 1 2 4 8 ;  python3 v6/graphpre05x.py recur 4"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import graphpre05 as G5  # noqa: E402  (changes directory to the repository root)

P, GM, AD, core = G5.P, G5.GM, G5.AD, G5.core
OUT = "runs/graphpre"


def cache(n, seeds):
    Mp, Mc, Mn, _, _ = G5.train_triples()
    np.savez(f"{OUT}/states-train.npz", Mp=Mp, Mc=Mc, Mn=Mn)
    gm = AD.GenModel2(G5.STATE)

    def m_of(ids):
        _, X2 = gm._block1(list(ids) + [G5.G3.V])
        return ((X2[1:len(ids) + 1] - gm.mu2) / gm.sd2).mean(0)
    for seed in seeds:
        if seed != 1:
            os.environ["PRE01_FRESH"] = "1"
        its = P.items(n, seed); os.environ.pop("PRE01_FRESH", None)
        C, Q, key = [], [], []
        for it in its:
            gm.reset(); ms = []
            for s in it["ctx"]:
                ms.append(m_of(GM.ids(s))); gm.push(GM.ids(s))
            C.append(np.stack(ms[-2:])); Q.append(np.stack([m_of(GM.ids(c)) for c in it["cand"]])); key.append((it["story"], it["t"]))
        np.savez(f"{OUT}/states-s{seed}.npz", ctx=np.stack(C), cand=np.stack(Q), key=np.array(key))
        print(f"cached set {seed}: {len(its)} items", flush=True)
    # held-out sequences: per story, the states of its sentences in order (block context as in training)
    class _A:
        slice, base = "170000:175000", "runs/explore/bnd005-dv3-ro100k.npz"
    AD.A = _A
    st1 = AD.load_base(_A.base); win = int(st1["win"])
    lines = open("data/ts/train.txt").read().split("\n")[170000:175000]
    sids = [int(x) for x in open("data/ts/train.txt.story")][170000:175000]
    END = len(core.vocab); tr, sid = [], []
    for l, s_ in zip(lines, sids):
        ws = l.split()
        if ws and all(w in core.wid for w in ws):
            tr.append([core.wid[w] for w in ws] + [END]); sid.append(s_)
    _, _, norm2, _, _ = AD.load(G5.STATE)
    fr = AD.Frame(G5.G3.frame(G5.G3.pairs_safe(tr), tr, G5.G3.pF), tr, sid, st1, win, norm2=norm2)
    M = G5.sent_means(fr, [len(s) for s in tr])
    np.savez(f"{OUT}/states-seq.npz", M=M, sid=np.asarray(sid))
    print(f"cached {len(M)} held-out sentences in {len(set(sid))} stories", flush=True)


def X_of(mp, mc):
    return np.concatenate([mc, mc - mp, [1.0]], -1) if mp.ndim == 1 else np.hstack([mc, mc - mp, np.ones((len(mc), 1))])


def em(X, Y, K, iters=60, lam=1.0, seed=0):
    """Mixture of K linear regressions Y ~ X W_k + N(0, s_k^2 I), constant pi_k. Initialised by k-means on the
    single operator's residuals (no labels)."""
    n, d = Y.shape; rng = np.random.default_rng(seed)
    W1 = G5.ridge(X, Y, lam); R = Y - X @ W1
    cen = R[rng.choice(n, K, replace=False)]
    for _ in range(10):
        z = ((R[:, None, :] - cen[None]) ** 2).sum(-1).argmin(1)
        cen = np.stack([R[z == k].mean(0) if (z == k).any() else cen[k] for k in range(K)])
    G = np.eye(K)[z]
    for it in range(iters):
        W = [np.linalg.solve(X.T @ (X * G[:, k:k + 1]) + lam * np.eye(X.shape[1]), X.T @ (Y * G[:, k:k + 1])) for k in range(K)]
        res = np.stack([((Y - X @ W[k]) ** 2).sum(1) for k in range(K)], 1)
        s2 = (G * res).sum(0) / (d * G.sum(0) + 1e-9) + 1e-6
        pi = G.mean(0) + 1e-9
        ll = np.log(pi) - 0.5 * d * np.log(s2) - 0.5 * res / s2
        G = np.exp(ll - ll.max(1, keepdims=True)); G /= G.sum(1, keepdims=True)
    return W, s2, pi


def loglik(W, s2, pi, x, ys):
    d = ys.shape[1]
    ll = np.stack([np.log(pi[k]) - 0.5 * d * np.log(s2[k]) - 0.5 * ((ys - x @ W[k]) ** 2).sum(1) / s2[k] for k in range(len(W))], 1)
    m = ll.max(1, keepdims=True)
    return (m + np.log(np.exp(ll - m).sum(1, keepdims=True)))[:, 0]


def rates(v):
    v = np.asarray(v)
    return {"4way": float((v.argmax(1) == 0).mean()), **{f">{k}": float((v[:, 0] > v[:, i]).mean()) for i, k in enumerate(P.KINDS) if i}}


def mix(Ks):
    tr = np.load(f"{OUT}/states-train.npz"); X = X_of(tr["Mp"], tr["Mc"]); Y = tr["Mn"]
    sets = {s: np.load(f"{OUT}/states-s{s}.npz") for s in (1, 2)}
    res = {}
    for K in Ks:
        t0 = time.time(); W, s2, pi = em(X, Y, K)
        tll = float(loglik(W, s2, pi, X, Y).mean())
        row = {"train_ll": tll, "pi": pi.tolist()}
        for s, d in sets.items():
            sc = [loglik(W, s2, pi, X_of(c[0], c[1]), q) for c, q in zip(d["ctx"], d["cand"])]
            row[f"set{s}"] = rates(sc)
        res[K] = row
        print(f"K={K:2d} train ll/sent {tll:9.2f} pi {np.round(np.sort(pi)[::-1], 2).tolist()} | " +
              " | ".join(f"set {s}: " + " ".join(f"{a} {b:.3f}" for a, b in row[f'set{s}'].items()) for s in (1, 2)) +
              f" ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(f"{OUT}/pre05g-mix.json", "w"), indent=1)


def recur(H):
    tr = np.load(f"{OUT}/states-train.npz"); W = G5.ridge(X_of(tr["Mp"], tr["Mc"]), tr["Mn"]); mean = tr["Mn"].mean(0)
    sq = np.load(f"{OUT}/states-seq.npz"); M, sid = sq["M"], sq["sid"]
    stories = [np.flatnonzero(sid == s) for s in dict.fromkeys(sid.tolist())]
    out = {h: {"rec_cos": [], "obs_cos": [], "mean_cos": [], "rec_rank": [], "obs_rank": [], "mean_rank": []} for h in range(1, H + 1)}

    def rank(p, idx, j):  # fraction of the story's other sentences scored below the observed one (1 = best)
        others = [k for k in idx if k != j]
        if not others:
            return None
        sc = {k: G5.cos(p, M[k]) for k in idx}
        return float(np.mean([sc[j] > sc[k] for k in others]))
    for idx in stories:
        for a in range(1, len(idx) - 1):
            prev, cur = M[idx[a - 1]], M[idx[a]]
            for h in range(1, H + 1):
                j = a + h
                if j >= len(idx):
                    break
                nxt = X_of(prev, cur) @ W; prev, cur = cur, nxt  # recursive: feed predictions back
                one = X_of(M[idx[j - 2]], M[idx[j - 1]]) @ W     # one step from observed inputs
                for name, p in (("rec", nxt), ("obs", one), ("mean", mean)):
                    out[h][f"{name}_cos"].append(G5.cos(p, M[idx[j]]))
                    r = rank(p, idx, idx[j])
                    if r is not None:
                        out[h][f"{name}_rank"].append(r)
    summ = {h: {k: float(np.mean(v)) for k, v in d.items()} | {"n": len(d["rec_cos"])} for h, d in out.items()}
    for h, d in summ.items():
        print(f"h={h} n {d['n']:5d} | cos to observed: recursive {d['rec_cos']:.3f} one-step {d['obs_cos']:.3f} mean {d['mean_cos']:.3f}"
              f" | rank among story: recursive {d['rec_rank']:.3f} one-step {d['obs_rank']:.3f} mean {d['mean_rank']:.3f}", flush=True)
    json.dump(summ, open(f"{OUT}/pre05d-recur.json", "w"), indent=1)


def kmeans(X, K, iters=25, seed=0):
    rng = np.random.default_rng(seed); cen = X[rng.choice(len(X), K, replace=False)]
    for _ in range(iters):
        z = ((X[:, None, :] - cen[None]) ** 2).sum(-1).argmin(1)
        cen = np.stack([X[z == k].mean(0) if (z == k).any() else cen[k] for k in range(K)])
    return cen, z


def mixcos(Ks):
    """05G with cosine scoring (the scale-free score GRAPH-PRE-05 uses).
      em-max   EM components (mixture of regressions, constant weights); score = max_k cos(x W_k, m(c)): each candidate
               is explained by its best transition (the component is chosen by the outcome, not the context).
      gate     contexts clustered by k-means on [m_t, m_t - m_{t-1}] (no labels); one ridge operator per cluster;
               score = cos(x W_z(x), m(c)): the context selects the transition (hard gate, closed form).
      gate-soft  as gate, weights softmax(-|x - c_k|^2 / T) over clusters, T the mean within-cluster squared distance."""
    tr = np.load(f"{OUT}/states-train.npz"); X = X_of(tr["Mp"], tr["Mc"]); Y = tr["Mn"]
    sets = {s: np.load(f"{OUT}/states-s{s}.npz") for s in (1, 2)}
    Xg = X[:, :-1]; mu, sd = Xg.mean(0), Xg.std(0) + 1e-9; Z = (Xg - mu) / sd
    res = {}
    for K in Ks:
        W, s2, pi = em(X, Y, K) if K > 1 else ([G5.ridge(X, Y)], None, None)
        cen, z = kmeans(Z, K) if K > 1 else (Z.mean(0)[None], np.zeros(len(Z), int))
        Wg = [G5.ridge(X[z == k], Y[z == k]) if (z == k).sum() > 50 else G5.ridge(X, Y) for k in range(K)]
        T = float(((Z - cen[z]) ** 2).sum(1).mean())
        row = {"sizes": np.bincount(z, minlength=K).tolist()}
        for s, d in sets.items():
            em_sc, g_sc, gs_sc = [], [], []
            for c, q in zip(d["ctx"], d["cand"]):
                x = X_of(c[0], c[1]); zx = (x[:-1] - mu) / sd
                em_sc.append([max(G5.cos(x @ Wk, m) for Wk in W) for m in q])
                k = int(((cen - zx) ** 2).sum(1).argmin()); g_sc.append([G5.cos(x @ Wg[k], m) for m in q])
                a = -((cen - zx) ** 2).sum(1) / T; a = np.exp(a - a.max()); a /= a.sum()
                ph = sum(a[j] * (x @ Wg[j]) for j in range(K)); gs_sc.append([G5.cos(ph, m) for m in q])
            for name, v in (("em-max", em_sc), ("gate", g_sc), ("gate-soft", gs_sc)):
                row[f"{name} set{s}"] = rates(v)
        res[K] = row
        for name in ("em-max", "gate", "gate-soft"):
            print(f"K={K:2d} {name:9s} | " + " | ".join(f"set {s}: " + " ".join(f"{a} {b:.3f}" for a, b in row[f'{name} set{s}'].items()) for s in (1, 2)), flush=True)
    json.dump(res, open(f"{OUT}/pre05g-mixcos.json", "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cache":
        cache(int(sys.argv[2]), [int(s) for s in sys.argv[3:]])
    elif cmd == "mix":
        mix([int(k) for k in sys.argv[2:]])
    elif cmd == "mixcos":
        mixcos([int(k) for k in sys.argv[2:]])
    elif cmd == "recur":
        recur(int(sys.argv[2]))
