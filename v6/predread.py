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
  "shuf"     the predicted target of a random sentence of ANOTHER story (same distribution, wrong context): the control
             for "any extra state-shaped input"
  "-x" suffix (pred-x, cur-x, doc-x, shuf-x): adds explicit conjunctions of the CURRENT TOKEN STATE x_t (the frozen first
             block's standardised output at the row) with the target: (x_t D) * (g D) and (x_t D) * ((g - p) D), 32
             element-wise products of named quantities (permitted). Without them the target can only shift logits
             additively, the same for every current word; with them its effect can depend on where the sentence is.
             cur-x / doc-x / shuf-x are the capacity-matched controls (same feature count).
2026-12-08 evening: the first fits stopped at L-BFGS's default projected-gradient tolerance after 5-10 iterations
(probably underfitted); fits now use pgtol 1e-10 and ftol 1e-12, with the same early stopping on dev.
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
ap.add_argument("--iters", type=int, default=0, help="fixed L-BFGS iteration count for every arm (no deadline, no early stopping)")
ap.add_argument("--train", default="150000:170000", help="training sentence slice")
ap.add_argument("--heldout", default="sel", help="sel (dev 1000+) or fresh:A:B (dev lines A..B-1, unused before)")
A = ap.parse_args()
_argv = sys.argv; sys.argv = ["archd"]
import graphpre05 as G5  # noqa: E402  (imports archd, gen003: changes directory to the repository root)
sys.argv = _argv
AD, G3, core = G5.AD, G5.G3, G5.core
qlm = AD.qlm
OUT = os.environ.get("GP_OUT", "runs/graphpre")


def train_lists(a_, b_, src="data/ts/train.txt"):
    END = len(core.vocab); lines = open(src).read().split("\n")[a_:b_]
    sids = [int(x) for x in open(src + ".story")][a_:b_]; tr, sid = [], []
    for l, s_ in zip(lines, sids):
        ws = l.split()
        if ws and all(w in core.wid for w in ws):
            tr.append([core.wid[w] for w in ws] + [END]); sid.append(s_)
    return tr, sid


def frames():
    class _A:
        slice, base = A.train, G5.BASE
    AD.A = _A
    st1 = AD.load_base(G5.BASE); win = int(st1["win"]); _, _, norm2, _, _ = AD.load(G5.STATE)
    tr, sid = train_lists(*[int(v) for v in A.train.split(":")])
    ftr = AD.Frame(G3.frame(G3.pairs_safe(tr), tr, G3.pF), tr, sid, st1, win, norm2=norm2)
    out = {"train": (ftr, tr, sid)}
    for split in ("fit", "sel"):
        seqs = G3.SRC[split]
        sids = [int(x) for x in open("data/ts/dev.txt.story")]
        sids = sids[:len(seqs)] if split == "fit" else sids[1000:1000 + len(seqs)]
        out[split] = (AD.dev_frame(st1, win, norm2, False, split), seqs, sids)
    if A.heldout.startswith("fresh:"):  # fresh dev sentences, framed as the training slice is (same causal frame)
        a_, b_ = (int(v) for v in A.heldout.split(":")[1:])
        fs, fsid = train_lists(a_, b_, "data/ts/dev.txt")
        out["sel"] = (AD.Frame(G3.frame(G3.pairs_safe(fs), fs, G3.pF), fs, fsid, st1, win, norm2=norm2), fs, fsid)
    return st1, out


def raw_features(fr, seqs, sid, W):
    """Per row: g for each target kind, p, k. Sentence states are means of S1 over the sentence's word rows."""
    lens = [len(s) for s in seqs]; off = np.r_[0, np.cumsum(lens)]; S = fr.S1; n = len(S)
    assert off[-1] == n, (off[-1], n)
    m = np.stack([S[off[i] + 1:off[i + 1]].mean(0) if lens[i] > 1 else np.zeros(S.shape[1]) for i in range(len(seqs))])
    G = {k: np.zeros((n, S.shape[1])) for k in ("pred", "cur", "doc", "shuf", "docr", "docaddr", "docmax")}; has = {k: np.zeros(n) for k in G}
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
        if i - start >= 1:  # EXP-CONTEXT: fixed (unfitted) readings of the earlier sentences
            E = m[start:i]; dist = np.arange(len(E))[::-1]  # 0 = the last sentence
            w = 0.5 ** dist; G["docr"][a:b] = (w[:, None] * E).sum(0) / w.sum(); has["docr"][a:b] = 1
            q = m[i - 1]; cs = E @ q / (np.linalg.norm(E, axis=1) * np.linalg.norm(q) + 1e-9)
            w = np.exp(5 * (cs - cs.max())); G["docaddr"][a:b] = (w[:, None] * E).sum(0) / w.sum(); has["docaddr"][a:b] = 1
            j = int(np.argmax(cs[:-1])) if len(E) > 1 else 0  # the most relevant EARLIER sentence (not the last itself)
            G["docmax"][a:b] = E[j]; has["docmax"][a:b] = 1
    # shuf: each predicted sentence gets the prediction of a random sentence of another story
    rows = [(off[i], off[i + 1], sid[i]) for i in range(len(seqs)) if has["pred"][off[i]]]
    rng = np.random.default_rng(11)
    for a, b, s_ in rows:
        for _ in range(20):
            a2, _, s2 = rows[int(rng.integers(len(rows)))]
            if s2 != s_:
                break
        G["shuf"][a:b] = G["pred"][a2]; has["shuf"][a:b] = 1
    return G, has, P, K, S


class Feat:
    def __init__(self, arm, Dk):
        self.arm, self.Dk = arm, Dk

    def raw(self, R):
        G, has, P, K, S = R
        if self.arm.endswith("-x"):
            base = Feat(self.arm[:-2], self.Dk).raw(R); g = G[self.arm[:-2]]; xp = S @ self.Dk
            return np.column_stack([base, xp * (g @ self.Dk), xp * ((g - P) @ self.Dk)])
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
    return float(qlm.learn.linear_nll(X, y, Wa)) / np.log(2)


def row_bits(fr, Z, Wb, Wz, chunk=2000):
    """Per-row bits (for story-paired statistics), computed in chunks."""
    Wa = np.vstack([Wb[:-1], Wz, Wb[-1:]]); out = np.empty(len(fr.y))
    for a in range(0, len(fr.y), chunk):
        X = np.hstack([fr.X2[a:a + chunk], Z[a:a + chunk], np.ones((len(fr.y[a:a + chunk]), 1))]); L = X @ Wa
        mx = L.max(1, keepdims=True); lse = mx[:, 0] + np.log(np.exp(L - mx).sum(1))
        out[a:a + chunk] = (lse - L[np.arange(len(L)), fr.y[a:a + chunk]]) / np.log(2)
    return out


def run(arm, data, R, Dk, Wb):
    t0 = time.time(); deadline = t0 + 60 * A.minutes if not A.iters else float("inf")
    (ftr, _, _), (fdv, _, _), (fsl, _, _) = data["train"], data["fit"], data["sel"]
    f = Feat(arm, Dk).fit_stats(R["train"]); Ztr, Zdv, Zsl = f(R["train"]), f(R["fit"]), f(R["sel"])
    m, V = Ztr.shape[1], Wb.shape[1]; D0 = ftr.X2.shape[1]
    Xa = np.ascontiguousarray(np.hstack([ftr.X2, Ztr]))

    last = {}

    def fg(x):
        Wa = np.ascontiguousarray(np.vstack([Wb[:-1], x.reshape(m, V), Wb[-1:]]))
        fv, g = qlm.learn.linear_nll_grad(Xa, ftr.y, Wa)
        out = (fv + 0.5 * A.lam * float(x @ x), np.asarray(g)[D0:D0 + m].ravel() + A.lam * x)
        last.update(f=out[0], gmax=float(np.abs(out[1]).max()))
        return out
    objs = []
    x0 = np.zeros(m * V); best, it, traj = [nll_rows(fdv, Zdv, Wb, x0.reshape(m, V)), x0.copy(), 0], [0], []

    class Stop(Exception):
        pass

    def cb(x):
        it[0] += 1; objs.append((it[0], last.get("f"), last.get("gmax")))
        if time.time() > deadline:
            raise Stop("deadline")
        if it[0] % 5 == 0:
            b = nll_rows(fdv, Zdv, Wb, x.reshape(m, V)); traj.append((it[0], b))
            if b < best[0] - 1e-5:
                best[:] = [b, x.copy(), it[0]]
            elif it[0] - best[2] >= 20 and not A.iters:
                raise Stop("early stopping")
    stop = "cap"
    try:
        r = minimize(fg, x0, jac=True, method="L-BFGS-B", callback=cb,
                     options={"maxiter": A.iters or 300, "maxcor": 20, "gtol": 1e-10, "ftol": 1e-12})
        stop = str(r.message)
        b = nll_rows(fdv, Zdv, Wb, r.x.reshape(m, V))
        if A.iters:  # fixed budget: report the final iterate, not a dev-selected one
            best[:] = [b, r.x.copy(), it[0]]
        elif b < best[0] - 1e-5:
            best[:] = [b, r.x.copy(), it[0]]
    except Stop as s_:
        stop = str(s_)
    Wz = best[1].reshape(m, V); Z0 = np.zeros_like(Wz)
    fs = [o[1] for o in objs]
    conv = {"iterations": it[0], "final_objective": fs[-1] if fs else None, "final_grad_max": objs[-1][2] if objs else None,
            "rel_decrease_last5": (fs[-6] - fs[-1]) / abs(fs[-1]) if len(fs) > 5 else None,
            "rel_decrease_total": (fs[0] - fs[-1]) / abs(fs[-1]) if len(fs) > 1 else None, "objective_by_iter": objs}
    END = G3.V; rec = {"arm": arm, "features": m, "parameters": m * V, "lam": A.lam, "stop": stop, "best_iter": best[2],
                       "trajectory": traj, "convergence": conv, "train": A.train, "fixed_iters": A.iters,
                       "seconds": time.time() - t0, "base": G5.BASE, "state": G5.STATE, "heldout": A.heldout}
    for name, fr, Z in (("dev", fdv, Zdv), ("sel", fsl, Zsl)):
        e = np.flatnonzero(fr.y == END); ne = np.flatnonzero(fr.y != END)
        for part, rows in (("all", None), ("END", e), ("word", ne)):
            b0, b1 = nll_rows(fr, Z, Wb, Z0, rows), nll_rows(fr, Z, Wb, Wz, rows)
            rec[f"{name}_{part}"] = [b0, b1, b1 - b0]
    json.dump(rec, open(f"{OUT}/predread-{arm}.json", "w"), indent=1)
    np.savez(f"{OUT}/predread-{arm}.npz", Wz=Wz, Dk=Dk, mu=f.mu, sd=f.sd,
             sel_bits0=(rb0 := row_bits(fsl, Zsl, Wb, Z0)), sel_bits1=(rb1 := row_bits(fsl, Zsl, Wb, Wz)),
             sel_y=fsl.y, sel_story=np.repeat(np.asarray(data["sel"][2]), [len(s) for s in data["sel"][1]]))
    assert abs(rb0.mean() - rec["sel_all"][0]) < 1e-9 and abs(rb1.mean() - rec["sel_all"][1]) < 1e-9, "row bits = engine nll"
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
