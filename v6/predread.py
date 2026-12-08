"""PRED-READ / PRED-RES / PRED-END (2026-12-08, exploratory; labelled research spike): can a LEARNED readout turn a
predicted sentence state into token probabilities, END included, instead of hand-weighted cosine steering?

Per frame row (row t of a sentence predicts token t, END included), the features are
  target  g      a sentence-level state for the sentence being produced:
                   pred  m_hat = GRAPH-PRE-05's STATE operator applied to the previous two sentences (closed form)
                   cur   m(i-1), the last completed sentence's state           (control C: current state, no prediction)
                   doc   the mean state of the story's earlier sentences      (control D: document state)
  partial p      the mean state of the sentence's words expressed so far (0 before the first word)
  scalars        |g - p| (what remains), cos(g, p), k = words expressed so far; and an indicator that g exists
  arms "pred", "cur", "doc" use [g, p, scalars]; "partial" uses [p, k] only (no sentence-level target at all);
  "docpred" uses both the document and the predicted target (the prediction's increment over the document state).
g and p enter through the top-16 principal directions of the state (so each arm has 35 features, 19 for "partial");
the residual g - p is a linear combination of them, and its NORM (a nonlinear summary) is an explicit scalar.
Fit: new readout rows Wz with the base readout W fixed as an offset (logits += z Wz), penalised mean NLL, L-BFGS with
the native gradient; a convex fit of one component (allowed: no credit through another component). Training rows:
sentences 150000-169999 (the GRAPH-PRE-05 operator's own fitting slice); early stopping on dev 0-999; held-out sel.
Reported: dev / sel bits and their change, and the change on END rows alone (does it learn completion?).
    python3 v6/predread.py ARM ... [--minutes N] [--lam L]   -> runs/graphpre/predread-ARM.{json,npz}"""
import argparse, json, os, sys, time
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("arms", nargs="+")
ap.add_argument("--minutes", type=float, default=15.0); ap.add_argument("--lam", type=float, default=1e-2)
ap.add_argument("--k", type=int, default=16)
A = ap.parse_args()
_argv = sys.argv; sys.argv = ["archd"]
import graphpre05 as G5  # noqa: E402  (imports archd, gen003: changes directory to the repository root)
sys.argv = _argv
AD, G3, core = G5.AD, G5.G3, G5.core
qlm = AD.qlm
OUT = os.environ.get("GP_OUT", "runs/graphpre")


def train_lists(a_, b_):
    END = len(core.vocab); lines = open("data/ts/train.txt").read().split("\n")[a_:b_]
    sids = [int(x) for x in open("data/ts/train.txt.story")][a_:b_]; tr, sid = [], []
    for l, s_ in zip(lines, sids):
        ws = l.split()
        if ws and all(w in core.wid for w in ws):
            tr.append([core.wid[w] for w in ws] + [END]); sid.append(s_)
    return tr, sid


def frames():
    class _A:
        slice, base = "150000:170000", G5.BASE
    AD.A = _A
    st1 = AD.load_base(G5.BASE); win = int(st1["win"]); _, _, norm2, _, _ = AD.load(G5.STATE)
    tr, sid = train_lists(150000, 170000)
    ftr = AD.Frame(G3.frame(G3.pairs_safe(tr), tr, G3.pF), tr, sid, st1, win, norm2=norm2)
    out = {"train": (ftr, tr, sid)}
    for split in ("fit", "sel"):
        seqs = G3.SRC[split]
        sids = [int(x) for x in open("data/ts/dev.txt.story")]
        sids = sids[:len(seqs)] if split == "fit" else sids[1000:1000 + len(seqs)]
        out[split] = (AD.dev_frame(st1, win, norm2, False, split), seqs, sids)
    return st1, out


def raw_features(fr, seqs, sid, W):
    """Per row: g for each target kind, p, k. Sentence states are means of S1 over the sentence's word rows."""
    lens = [len(s) for s in seqs]; off = np.r_[0, np.cumsum(lens)]; S = fr.S1; n = len(S)
    assert off[-1] == n, (off[-1], n)
    m = np.stack([S[off[i] + 1:off[i + 1]].mean(0) if lens[i] > 1 else np.zeros(S.shape[1]) for i in range(len(seqs))])
    G = {k: np.zeros((n, S.shape[1])) for k in ("pred", "cur", "doc")}; has = {k: np.zeros(n) for k in G}
    P = np.zeros((n, S.shape[1])); K = np.zeros(n); start = 0
    for i in range(len(seqs)):
        a, b = off[i], off[i + 1]
        if i == 0 or sid[i] != sid[i - 1]:
            start = i
        cs = np.cumsum(S[a + 1:b], 0)  # rows a+1..b-1: words 0..len-2 as current words
        for r in range(b - a):
            if r:
                P[a + r] = cs[r - 1] / r
            K[a + r] = r
        if i - start >= 1:
            G["cur"][a:b] = m[i - 1]; has["cur"][a:b] = 1
            G["doc"][a:b] = m[start:i].mean(0); has["doc"][a:b] = 1
        if i - start >= 2:
            G["pred"][a:b] = G5.feats(m[i - 2], m[i - 1]) @ W; has["pred"][a:b] = 1
    return G, has, P, K


class Feat:
    def __init__(self, arm, Dk):
        self.arm, self.Dk = arm, Dk

    def raw(self, R):
        G, has, P, K = R
        Pp = P @ self.Dk
        if self.arm == "partial":
            return np.column_stack([Pp, K])
        if self.arm in ("docpred", "doccur"):  # two targets: the prediction's (or, as the capacity control, the
            parts = []                         # current state's) increment beyond the document state
            for t in ("doc", self.arm[3:]):
                g, h = G[t], has[t]
                parts += [g @ self.Dk, np.linalg.norm(g - P, axis=1) * h,
                          (g * P).sum(1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(P, axis=1) + 1e-9) * h, h]
            return np.column_stack(parts + [Pp, K])
        g = G[self.arm]; h = has[self.arm]; gp = g @ self.Dk
        res = np.linalg.norm(g - P, axis=1) * h
        c = (g * P).sum(1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(P, axis=1) + 1e-9) * h
        return np.column_stack([gp, Pp, res, c, K, h])

    def fit_stats(self, R):
        Z = self.raw(R); self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9; return self

    def __call__(self, R):
        return np.ascontiguousarray((self.raw(R) - self.mu) / self.sd)


def nll_rows(fr, Z, Wb, Wz, rows=None):
    X = np.ascontiguousarray(np.hstack([fr.X2, Z])); Wa = np.ascontiguousarray(np.vstack([Wb[:-1], Wz, Wb[-1:]]))
    y = fr.y
    if rows is not None:
        X, y = np.ascontiguousarray(X[rows]), y[rows]
    return float(qlm.linear_nll(X, y, Wa)) / np.log(2)


def run(arm, data, R, Dk, Wb):
    t0 = time.time(); deadline = t0 + 60 * A.minutes
    (ftr, _, _), (fdv, _, _), (fsl, _, _) = data["train"], data["fit"], data["sel"]
    f = Feat(arm, Dk).fit_stats(R["train"]); Ztr, Zdv, Zsl = f(R["train"]), f(R["fit"]), f(R["sel"])
    m, V = Ztr.shape[1], Wb.shape[1]; D0 = ftr.X2.shape[1]
    Xa = np.ascontiguousarray(np.hstack([ftr.X2, Ztr]))

    def fg(x):
        Wa = np.ascontiguousarray(np.vstack([Wb[:-1], x.reshape(m, V), Wb[-1:]]))
        fv, g = qlm.linear_nll_grad(Xa, ftr.y, Wa)
        return fv + 0.5 * A.lam * float(x @ x), np.asarray(g)[D0:D0 + m].ravel() + A.lam * x
    x0 = np.zeros(m * V); best, it, traj = [nll_rows(fdv, Zdv, Wb, x0.reshape(m, V)), x0.copy(), 0], [0], []

    class Stop(Exception):
        pass

    def cb(x):
        it[0] += 1
        if time.time() > deadline:
            raise Stop("deadline")
        if it[0] % 5 == 0:
            b = nll_rows(fdv, Zdv, Wb, x.reshape(m, V)); traj.append((it[0], b))
            if b < best[0] - 1e-5:
                best[:] = [b, x.copy(), it[0]]
            elif it[0] - best[2] >= 20:
                raise Stop("early stopping")
    stop = "cap"
    try:
        r = minimize(fg, x0, jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 300, "maxcor": 20})
        stop = str(r.message)
        b = nll_rows(fdv, Zdv, Wb, r.x.reshape(m, V))
        if b < best[0] - 1e-5:
            best[:] = [b, r.x.copy(), it[0]]
    except Stop as s_:
        stop = str(s_)
    Wz = best[1].reshape(m, V); Z0 = np.zeros_like(Wz)
    END = G3.V; rec = {"arm": arm, "features": m, "lam": A.lam, "stop": stop, "best_iter": best[2], "trajectory": traj,
                       "seconds": time.time() - t0, "base": G5.BASE}
    for name, fr, Z in (("dev", fdv, Zdv), ("sel", fsl, Zsl)):
        e = np.flatnonzero(fr.y == END); ne = np.flatnonzero(fr.y != END)
        for part, rows in (("all", None), ("END", e), ("word", ne)):
            b0, b1 = nll_rows(fr, Z, Wb, Z0, rows), nll_rows(fr, Z, Wb, Wz, rows)
            rec[f"{name}_{part}"] = [b0, b1, b1 - b0]
    json.dump(rec, open(f"{OUT}/predread-{arm}.json", "w"), indent=1)
    np.savez(f"{OUT}/predread-{arm}.npz", Wz=Wz, Dk=Dk, mu=f.mu, sd=f.sd)
    print(f"{arm:8s} " + " | ".join(f"{k} {rec[k][2]:+.4f}" for k in ("dev_all", "dev_END", "dev_word", "sel_all", "sel_END", "sel_word")) +
          f" | {stop} @{best[2]} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tr = np.load(f"{OUT}/states-train.npz")
    W = G5.ridge(np.stack([G5.feats(a, b) for a, b in zip(tr["Mp"], tr["Mc"])]), tr["Mn"])
    st1, data = frames(); Wb = np.ascontiguousarray(st1["W"])
    S = data["train"][0].S1; C = np.cov(S, rowvar=False); _, U = np.linalg.eigh(C); Dk = U[:, ::-1][:, :A.k]
    R = {k: raw_features(*v, W) for k, v in data.items()}
    print(f"frames: train {data['train'][0].n}, dev {data['fit'][0].n}, sel {data['sel'][0].n}; "
          f"rows with a prediction: train {R['train'][1]['pred'].mean():.2f}", flush=True)
    for arm in A.arms:
        run(arm, data, R, Dk, Wb)
