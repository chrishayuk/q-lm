"""EXPLORATORY (2026-12-05, QLM-GEN-004 step 1): contextual addressing. Does a head whose query and key are
CONTEXTUAL (first-pass states: what a position itself read, its occurrence posterior and attended role) learn something
a lexical head cannot, and does it bind (minimal pairs)?

Base: GEN-003's H2x (frozen: FR attention and readout, learned dV, V2, Ux; 30k training sentences). A third head adds
    r3_t = sum_j alpha_tj V3[k_j],   alpha_t = softmax_j( s_FR(t, j) + (q_t Q) . (k_j K) )
learned by local credit through the frozen readout (the chain rule across one frozen stage; no neural layer):
  CQK  q_t = s1(t), k_j = s1(node j)           (first-pass states, 128 = [r1 | H1 | K4]); Q, K 128 x 8
  LQK  q_t = e(cur_t), k_j = e(tok_j)          (embeddings, 64: LEXICAL control);         Q, K 64 x 16  (same 2,048)
  V3   no query-key term (FR's lexical addressing), V3 only (value-capacity control)
Every arm learns V3 (8528 x 64) too. [Result: the value table dominates and overfits; the three arms are
indistinguishable. Hence the addressing-only arms:]
  CQK1 / LQK1  head 1's OWN addressing gains the contextual / lexical query-key term; every value table, the context
               map and head 2 stay H2x's (frozen); ONLY Q, K are learned (2,048 parameters each). Any gain is addressing. Same data (training sentences 0-29,999), optimiser, penalty and early stopping
(dev 0-999). Select and confirm5 are not read here.

Diagnostics: dev bits; the GEN-002 binding minimal pairs ("n1 had a a1 o and n2 had a a2 o , and q played with the"):
signed sensitivity (dd[n1] - dd[n2] > 0 means asking about n1 favours a1), attribute decision accuracy; head-3 attention
mass on the queried name's attribute vs the other's.
Usage: QLM_REPR=<engine> python3 v6/gen004.py fit ARM [ARM ...] | probe ARM [ARM ...]"""
import json, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
STAGE, ARGS = sys.argv[1], sys.argv[2:]
import gen003 as G3  # noqa: E402  (frames, H2x tables, FR readout)

qlm, np_ = G3.qlm, np
D, V = G3.D, G3.V
OUT = "docs/tables/explore/gen004.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {"note": __doc__.split("\n")[0], "arms": {}}
LAMBDA = float(os.environ.get("GEN004_LAMBDA", "1e-7"))
DEADLINE = float(os.environ.get("GEN004_DEADLINE", "4102444800"))
RANK = {"CQK": 8, "LQK": 16, "V3": 0}  # CQK1 / LQK1 use CQK's / LQK's rank and features
# GEN004_BASE (default H2x): the frozen base the addressing arms are fitted on; H2xL / H2xL+R repeat the
# addressing-only arms (CQK1, LQK1) on GEN-003's stronger bases (their tables and, for +R, readout). Results and saved
# parameters of a non-default base carry the suffix "@<base>".
BASE = os.environ.get("GEN004_BASE", "H2x")
SUF = "" if BASE == "H2x" else "@" + BASE.replace("+", "")
WF = G3.readout(BASE)
TH = G3.theta(BASE)


def save():
    cur = json.load(open(OUT)) if os.path.exists(OUT) else {"note": res["note"], "arms": {}}
    cur["arms"].update(res["arms"])
    for k, v in res.items():
        if k != "arms":
            cur[k] = v
    json.dump(cur, open(OUT, "w"), indent=1)


def fr_scores(d_):
    """FR's lexical scores per pair (lcurve.attend's formula at FR's parameters)."""
    M, bb, qb = G3.split(G3.pF)
    EQ = G3.G["EQ"]
    Q = EQ[d_["q"]]
    return ((Q @ M) * EQ[d_["k"]]).sum(1) + bb[d_["b"]] + (Q * qb[d_["b"]]).sum(1)


def feats(F, arm):
    """(query features per position, key features per pair) for the arm's query-key term."""
    X0 = F["X0"]
    if arm == "CQK":
        return X0[:, D:], X0[F["kn"], D:]
    if arm == "LQK":
        return X0[:, :D], X0[F["kn"], :D]
    return None, None


class Head3:
    """Everything fixed for one frame: base state (H2x), FR scores, features, segments."""

    def __init__(self, F, arm):
        d_ = F["d"]
        self.F, self.arm, self.d = F, arm, d_
        self.Xb = G3.X_of(F, TH)
        self.s0 = fr_scores(d_)
        self.qf, self.kf = feats(F, arm)
        self.r = RANK[arm]
        self.din = 0 if self.qf is None else self.qf.shape[1]

    def unpack(self, x):
        nv = (V + 2) * D
        V3 = x[:nv].reshape(V + 2, D)
        if not self.r:
            return V3, None, None
        n = self.din * self.r
        return V3, x[nv:nv + n].reshape(self.din, self.r), x[nv + n:nv + 2 * n].reshape(self.din, self.r)

    def alpha(self, Q, K):
        d_ = self.d
        s = self.s0.copy()
        if Q is not None:
            qq, kk = self.qf @ Q, self.kf @ K
            s += (qq[d_["pos"]] * kk).sum(1)
        mx = np.zeros(d_["n"])
        mx[d_["segpos"]] = np.maximum.reduceat(s, d_["starts"])
        ex = np.exp(s - mx[d_["pos"]])
        z = np.bincount(d_["pos"], ex, minlength=d_["n"])
        return ex / z[d_["pos"]]

    def X(self, x):
        V3, Q, K = self.unpack(x)
        al = self.alpha(Q, K)
        d_ = self.d
        X = self.Xb.copy()
        vk = V3[d_["k"]] * al[:, None]
        for c in range(D):
            X[:, D + c] += np.bincount(d_["pos"], vk[:, c], minlength=d_["n"])
        return X, al

    def fg(self, x, lam):
        V3, Q, K = self.unpack(x)
        X, al = self.X(x)
        d_ = self.d
        f, g = qlm.linear_nll_grad_input(np.ascontiguousarray(X), self.F["y"], np.ascontiguousarray(WF), 0, 2 * D)
        g = np.asarray(g)[:, D:]  # dL/dr (n x D)
        gp = g[d_["pos"]]
        dV3 = np.zeros((V + 2, D))
        np.add.at(dV3, d_["k"], al[:, None] * gp)
        parts = [dV3.ravel()]
        if Q is not None:
            a = (gp * V3[d_["k"]]).sum(1)
            abar = np.bincount(d_["pos"], al * a, minlength=d_["n"])
            ds = al * (a - abar[d_["pos"]])
            qq, kk = self.qf @ Q, self.kf @ K
            dQ = self.qf.T @ _seg_sum(d_, ds[:, None] * kk)
            dK = self.kf.T @ (ds[:, None] * qq[d_["pos"]])
            parts += [dQ.ravel(), dK.ravel()]
        grad = np.concatenate(parts)
        return f + 0.5 * lam * float(x @ x), grad + lam * x

    def bits(self, x):
        X, _ = self.X(x)
        return float(qlm.linear_nll_grad_input(np.ascontiguousarray(X), self.F["y"], np.ascontiguousarray(WF), 0, 0)[0] / np.log(2))


CH = 250000  # pair chunk


class Head1Re:
    """H2x with head 1's addressing re-scored: s_FR + (q Q).(k K); values (ein + dV), context (Ux) and head 2 fixed."""

    def __init__(self, F, arm):
        d_ = F["d"]
        self.F, self.arm, self.d = F, arm, d_
        self.V1 = G3.EMB + TH["dV"]
        self.P = F["X0"][:, D:] @ TH["Ux"]
        X = G3.X_of(F, TH)
        X[:, D:2 * D] -= F["A"] @ self.V1 + F["HCX"] @ TH["Ux"]  # remove head 1's read: everything else fixed
        self.Xrest = X
        self.s0 = fr_scores(d_)
        self.qf, self.kf = feats(F, arm[:3])
        self.r = RANK[arm[:3]]
        self.din = self.qf.shape[1]
        assert np.abs(self.read(F["al"]) + self.Xrest[:, D:2 * D] - G3.X_of(F, TH)[:, D:2 * D]).max() < 1e-9, "head 1's read rebuilt"

    def unpack(self, x):
        n = self.din * self.r
        return x[:n].reshape(self.din, self.r), x[n:2 * n].reshape(self.din, self.r)

    def alpha(self, Q, K):
        d_ = self.d
        s = self.s0 + (( self.qf @ Q)[d_["pos"]] * (self.kf @ K)).sum(1)
        mx = np.zeros(d_["n"])
        mx[d_["segpos"]] = np.maximum.reduceat(s, d_["starts"])
        ex = np.exp(s - mx[d_["pos"]])
        z = np.bincount(d_["pos"], ex, minlength=d_["n"])
        return ex / z[d_["pos"]]

    def read(self, al):
        d_ = self.d
        n = d_["n"]
        A = G3.sp.csr_matrix((al, (d_["pos"], d_["k"])), shape=(n, V + 2))
        B = G3.sp.csr_matrix((al, (d_["pos"], self.F["kn"])), shape=(n, n))
        return A @ self.V1 + B @ self.P

    def X(self, x):
        Q, K = self.unpack(x)
        al = self.alpha(Q, K)
        X = self.Xrest.copy()
        X[:, D:2 * D] += self.read(al)
        return X, al

    def fg(self, x, lam):
        Q, K = self.unpack(x)
        X, al = self.X(x)
        d_ = self.d
        f, g = qlm.linear_nll_grad_input(np.ascontiguousarray(X), self.F["y"], np.ascontiguousarray(WF), 0, 2 * D)
        g = np.asarray(g)[:, D:]
        a = np.empty(len(al))
        for c0 in range(0, len(al), CH):
            sl = slice(c0, c0 + CH)
            p_, k_, kn_ = d_["pos"][sl], d_["k"][sl], self.F["kn"][sl]
            a[sl] = (g[p_] * (self.V1[k_] + self.P[kn_])).sum(1)
        abar = np.bincount(d_["pos"], al * a, minlength=d_["n"])
        ds = al * (a - abar[d_["pos"]])
        qq, kk = self.qf @ Q, self.kf @ K
        dQ = self.qf.T @ _seg_sum(d_, ds[:, None] * kk)
        dK = self.kf.T @ (ds[:, None] * qq[d_["pos"]])
        grad = np.concatenate([dQ.ravel(), dK.ravel()])
        return f + 0.5 * lam * float(x @ x), grad + lam * x

    def bits(self, x):
        X, _ = self.X(x)
        return float(qlm.linear_nll_grad_input(np.ascontiguousarray(X), self.F["y"], np.ascontiguousarray(WF), 0, 0)[0] / np.log(2))


def make(F, arm):
    return Head1Re(F, arm) if arm.endswith("1") else Head3(F, arm)


def _seg_sum(d_, M):
    """Sum pair rows into their positions (n x cols)."""
    out = np.zeros((d_["n"], M.shape[1]))
    for c in range(M.shape[1]):
        out[:, c] = np.bincount(d_["pos"], M[:, c], minlength=d_["n"])
    return out


def x0_of(h, seed=0):
    rng = np.random.default_rng(seed)
    parts = [] if isinstance(h, Head1Re) else [np.zeros((V + 2) * D)]
    if h.r:
        # scale: the query-key term starts with standard deviation ~0.3 over training pairs
        sq = np.sqrt(np.mean(h.qf ** 2) * h.din)
        sc = (0.3 / np.sqrt(h.r)) ** 0.5 / max(sq, 1e-9)
        parts += [sc * rng.standard_normal(h.din * h.r), sc * rng.standard_normal(h.din * h.r)]
    return np.concatenate(parts)


def gradcheck(h, x):
    """Central differences on the coordinates with the largest gradients (value rows of frequent tokens, the
    query-key entries); a random value row is usually a rare token with zero gradient, where only noise is compared."""
    f0, g = h.fg(x, LAMBDA)
    nv = 0 if isinstance(h, Head1Re) else (V + 2) * D
    pick = list(np.argsort(-np.abs(g[:nv]))[:10]) if nv else []
    if len(x) > nv:
        pick += list(nv + np.argsort(-np.abs(g[nv:]))[:10])
    worst = 0.0
    for i in pick:
        e = np.zeros_like(x)
        e[i] = 1e-5
        num = (h.fg(x + e, LAMBDA)[0] - h.fg(x - e, LAMBDA)[0]) / 2e-5
        worst = max(worst, abs(num - g[i]) / (abs(num) + abs(g[i])))
    return worst


if STAGE == "fit":
    Fr, Ff = G3.F_ro(), G3.F_fit()
    base_dev = G3.bits(Ff, TH, WF)
    if SUF:
        res.setdefault("bases", {})[BASE] = {"dev_bits": base_dev}
    else:
        res["base"] = {"arm": "H2x (GEN-003, frozen)", "dev_bits": base_dev}
    for arm in ARGS:
        t0 = time.time()
        h, hd = make(Fr, arm), make(Ff, arm)
        x0 = x0_of(h)
        assert np.abs(hd.alpha(None, None) - Ff["al"]).max() < 1e-12 if isinstance(hd, Head3) else True, "FR scores reproduce FR's attention"
        # a small gradient check on a dev-sized frame, with nonzero values so the query-key gradient is live
        xc = x0.copy()
        if isinstance(hd, Head3):
            xc[:(V + 2) * D] = 0.01 * np.random.default_rng(1).standard_normal((V + 2) * D)
        gc = gradcheck(hd, xc)
        print(f"{arm}: gradient check (relative) {gc:.1e}", flush=True)
        assert gc < 1e-4, gc
        best = [hd.bits(x0), x0.copy(), 0]
        hist, it = [f"0: {best[0]:.4f}"], [0]

        class Stop(Exception):
            pass

        def cb(x):
            it[0] += 1
            if time.time() > DEADLINE:
                raise Stop("deadline")
            if it[0] % 10 == 0:
                b_ = hd.bits(x)
                hist.append(f"{it[0]}: {b_:.4f}")
                print(f"  {arm} {hist[-1]} ({time.time() - t0:.0f}s)", flush=True)
                if b_ < best[0] - 1e-5:
                    best[:] = [b_, x.copy(), it[0]]
                elif it[0] - best[2] >= 30:
                    raise Stop("early stopping (dev 0-999)")

        stop = "iteration cap"
        try:
            r_ = minimize(lambda x: h.fg(x, LAMBDA), x0, jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 300, "maxcor": 20})
            stop = str(r_.message)
        except Stop as s_:
            stop = str(s_)
        np.save(f"runs/explore/gen004-{arm}{SUF}.npy", best[1])
        res["arms"][arm + SUF] = {"base": BASE, "dev_bits": best[0], "delta_vs_H2x": best[0] - base_dev, "rank": RANK[arm[:3]], "qk_params": 2 * h.din * h.r,
                            "value_params": 0 if isinstance(h, Head1Re) else (V + 2) * D, "best_iter": best[2], "stop": stop, "trajectory": hist, "gradcheck": gc,
                            "seconds": time.time() - t0, "complete": stop != "deadline", "lambda": LAMBDA, "train_sentences": G3.NRO}
        save()
        print(f"{arm}{SUF}: dev {best[0]:.4f} ({BASE} {base_dev:.4f}; {stop}; {time.time() - t0:.0f}s)", flush=True)

elif STAGE == "probe":
    import gen002_audit as g2a  # noqa: E402  (the GEN-002 minimal-pair vocabulary)
    idx = {w: i for i, w in enumerate(open(os.path.join(G3.FRCK, "vocab.txt")).read().splitlines())}
    for arm in ARGS:
        # ARM@0: the arm's structure at zero query-key parameters (exactly H2x), the probe's reference
        x = np.zeros(2 * 128 * 8) if arm == "CQK1@0" else np.load(f"runs/explore/gen004-{arm}{SUF}.npy")
        arm, tag = (arm[:-2], arm + SUF) if arm.endswith("@0") else (arm, arm + SUF)
        sens, corr, mass_q, mass_o, swap_shift = [], [], [], [], []
        for oi, o in enumerate(g2a.OBJS):
            for a1, a2 in g2a.ATTRS:
                for i, n1 in enumerate(g2a.NAMES):
                    n2 = g2a.NAMES[(i + 1 + oi) % len(g2a.NAMES)]
                    dd = {}
                    for q in (n1, n2):
                        toks = f"{n1} had a {a1} {o} and {n2} had a {a2} {o} , and {q} played with the".split()
                        seq = [idx[w] for w in toks] + [V]
                        F = G3.frame(G3.pairs_safe([seq]), [seq], G3.pF)
                        h = make(F, arm)
                        X, al = h.X(x)
                        t = len(toks)  # the position predicting the word after "the"
                        z = X[t] @ WF[:-1] + WF[-1]
                        dd[q] = z[idx[a1]] - z[idx[a2]]
                        corr.append((z[idx[a1]] > z[idx[a2]]) == (q == n1))
                        d_ = F["d"]
                        sel = d_["pos"] == t
                        nodes = F["kn"][sel] - 1  # node j's index in the sentence
                        w = al[sel]
                        jq = toks.index(a1) if q == n1 else toks.index(a2)
                        jo = toks.index(a2) if q == n1 else toks.index(a1)
                        mass_q.append(float(w[nodes == jq].sum()))
                        mass_o.append(float(w[nodes == jo].sum()))
                    sens.append(dd[n1] - dd[n2])
        res["arms"].setdefault(tag, {})["binding"] = {
            "pairs": len(sens), "signed_sensitivity_nats_mean": float(np.mean(sens)), "sd": float(np.std(sens)),
            "se": float(np.std(sens) / np.sqrt(len(sens))), "attribute_correct": float(np.mean(corr)),
            "head3_mass_on_queried_attribute": float(np.mean(mass_q)), "head3_mass_on_other_attribute": float(np.mean(mass_o))}
        save()
        print(tag, json.dumps(res["arms"][tag]["binding"]), flush=True)

elif STAGE == "classes":
    # Where do the dev bits move? Per position (dev 0-999), the target token's class: COPY (a content word already
    # earlier in the sentence: copying/retrieval), NEW (a content word not yet in the sentence), FUNCTION (the rest:
    # function words, punctuation, END). Bits per class for each arm and for H2x (zero query-key term).
    Ff = G3.F_fit()
    idx = open(os.path.join(G3.FRCK, "vocab.txt")).read().splitlines()
    FUNC = set("the a an and to was he she it they of in his her said is with on for that had were at you i but so be not very then one day their them we me my up all too could would did do saw went time".split())
    content = np.array([w.isalpha() and w not in FUNC for w in idx] + [False, False])
    y = np.asarray(Ff["y"])
    cls = np.empty(len(y), dtype=object)
    o = 0
    for seq in G3.SRC["fit"]:
        seen = set()
        for t, tok in enumerate(seq):
            cls[o + t] = "function" if not content[tok] else ("copy" if tok in seen else "new")
            seen.add(tok)
        o += len(seq)
    assert o == len(y)

    def pos_bits(h, x):
        X, _ = h.X(x)
        Z = X @ WF[:-1] + WF[-1]
        Z = Z - Z.max(1, keepdims=True)
        lp = Z[np.arange(len(y)), y] - np.log(np.exp(Z).sum(1))
        return -lp / np.log(2)

    out = {"share": {c: float(np.mean(cls == c)) for c in ("copy", "new", "function")}}
    for arm in ARGS:
        h = make(Ff, arm)
        b0, b1 = pos_bits(h, np.zeros_like(np.load(f"runs/explore/gen004-{arm}{SUF}.npy"))), pos_bits(h, np.load(f"runs/explore/gen004-{arm}{SUF}.npy"))
        out[arm + SUF] = {c: {"H2x": float(b0[cls == c].mean()), "arm": float(b1[cls == c].mean()), "delta": float((b1 - b0)[cls == c].mean())}
                    for c in ("copy", "new", "function")}
        out[arm + SUF]["all"] = {"H2x": float(b0.mean()), "arm": float(b1.mean()), "delta": float((b1 - b0).mean())}
        print(arm + SUF, json.dumps(out[arm + SUF]), flush=True)
    res["classes" + SUF] = out
    save()
