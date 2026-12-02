"""EXPLORATORY REPRESENTATION-LEARN-001 (1k, d = 32): what can attention gain from better representations?
One block, one channel, the same candidate set. The readout is the penalised rule (lam_w, lam_b = 1e-5, 1e-5;
sqrt(m) collapsed fit; start-independent, so refitting adds nothing and there is no refit confound). Alternating
rounds: a representation-and-attention step (L-BFGS-B to convergence, maxiter 300, readout frozen, L2
penalties), then the readout refit; 3 rounds, chosen on dev 0-999 among admissible chains. Select for reading only.

  R0   addressing = first 16 SVD dims renormalised + 1 (today): M 17 x 17, qb 4 x 17          (baseline)
  R1   addressing = all 32 dims (normalised embedding) + 1: M 33 x 33, qb 4 x 33
  R3   R0 + per-word addressing offsets (seen words x 17)
  R5   R0 + per-word INPUT offsets (seen words x 32): the current word's input vector only
  R5u  R5 with attention held uniform (not learned): representation learning without attention
  R4   R0 + per-word VALUE offsets (seen words x 32), run last (REPRESENTATION-001A: values overfit at 1k)
  R2   (a learned addressing projection) is NOT run: its score e^T P_q M P_k^T e is a bilinear form of rank <= r
       over the same input, a rank-limited reparameterisation of R1.

A linear map shared by all words would be absorbed by M or the readout, so R3-R5 learn per-word offsets.
Penalties: attention lam_a = 1e-3 (fixed); offsets lam_r in {1e-2, 1e-3, 1e-4}, chosen on dev. Gradients are
local (the readout's credit to its input, carried through the read and scores), finite-difference checked.
Measures: dev, select, seen / unseen / fixed common set, novel bigrams (select tokens whose (current word,
target) pair never occurs in training, both words seen), training NLL change against dev change, offset drift
(mean |offset| / |base| over moved rows), effective rank (exp entropy of singular values) of the refined
vectors over seen words, cost. Results: docs/tables/explore/repr-1k.json.
Prototype status: mechanism prototype; per-word addressing, input and value offsets learned by local credit with
attention -> not ported (qlm-block::fit::values is a different procedure: value tables by graph walk, routes frozen);
parity: none."""
import json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread  # noqa: E402

qlm, e, DATA, EMB0, EQ17, V, D = (G[k] for k in ("qlm", "e", "DATA", "EMB", "EQ", "V", "D"))
V1 = V + 1
LW, LB, LA = 1e-5, 1e-5, 1e-3
RES = "docs/tables/explore/repr-1k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": "EXPLORATORY", "readout_lam": [LW, LB], "lam_attention": LA}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
counts = np.bincount([w for s in e.train[:1000] for w in s], minlength=V1)
UNSEEN, COMMON = counts == 0, counts > 0
SEEN = np.flatnonzero(counts[:V] > 0)  # vocabulary words seen in training (END excluded); START has no offset
NR = EMB0.shape[0]
ROW = np.full(NR, -1)
ROW[SEEN] = np.arange(len(SEEN))
EQ33 = np.hstack([EMB0 / np.maximum(np.linalg.norm(EMB0, axis=1, keepdims=True), 1e-12), np.ones((NR, 1))])


class Arm:
    def __init__(self, name, lam_r):
        self.name, self.lam_r = name, lam_r
        self.EQb = EQ33 if name == "R1" else EQ17
        self.qa = self.EQb.shape[1]
        self.att = name != "R5u"
        self.refQ, self.refIn, self.refVal = name == "R3", name in ("R5", "R5u"), name == "R4"
        na = (self.qa * self.qa) if self.att else 0
        self.sizes = [na, 4 * self.qa if self.att else 0, len(SEEN) * self.qa if self.refQ else 0,
                      len(SEEN) * D if self.refIn else 0, len(SEEN) * D if self.refVal else 0]
        self.n = sum(self.sizes)

    def unpack(self, th):
        o = np.cumsum([0] + self.sizes)
        M = th[o[0]:o[1]].reshape(self.qa, self.qa) if self.att else np.zeros((self.qa, self.qa))
        qb = th[o[1]:o[2]].reshape(4, self.qa) if self.att else np.zeros((4, self.qa))
        EQ, EIN, EVAL = self.EQb, EMB0, EMB0
        if self.refQ:
            EQ = self.EQb.copy()
            EQ[SEEN] += th[o[2]:o[3]].reshape(len(SEEN), self.qa)
        if self.refIn:
            EIN = EMB0.copy()
            EIN[SEEN] += th[o[3]:o[4]].reshape(len(SEEN), D)
        if self.refVal:
            EVAL = EMB0.copy()
            EVAL[SEEN] += th[o[4]:o[5]].reshape(len(SEEN), D)
        return M, qb, EQ, EIN, EVAL

    def offsets(self, th):
        o = self.sizes[0] + self.sizes[1]
        return th[o:].reshape(len(SEEN), -1) if self.n > o else None

    def forward(self, th, d_):
        M, qb, EQ, EIN, EMB = self.unpack(th)
        Q, K = EQ[d_["q"]], EQ[d_["k"]]
        s = ((Q @ M) * K).sum(1) + (Q * qb[d_["b"]]).sum(1)
        mx = np.zeros(d_["n"])
        if len(s):
            mx[d_["segpos"]] = np.maximum.reduceat(s, d_["starts"])
        ex = np.exp(s - mx[d_["pos"]])
        z = np.bincount(d_["pos"], ex, minlength=d_["n"])
        al = ex / z[d_["pos"]]
        Vk = EMB[d_["k"]]
        r = np.stack([np.bincount(d_["pos"], al * Vk[:, c], minlength=d_["n"]) for c in range(D)], 1)
        X = np.ascontiguousarray(np.hstack([EIN[d_["cur"]], r]))
        return X, (M, qb, EQ, EMB, Q, K, al, Vk)

    def loss_grad(self, th, W, d_=None):
        d_ = d_ or DATA["att"]
        X, (M, qb, EQ, EMB, Q, K, al, Vk) = self.forward(th, d_)
        f, gx = qlm.linear_nll_grad_input(X, d_["y"], W, 0, 2 * D)
        gx = np.asarray(gx)  # mean-scaled credit, n x 2D
        gread = gx[:, D:]
        gpos = gread[d_["pos"]]
        a = (gpos * Vk).sum(1)
        abar = np.bincount(d_["pos"], al * a, minlength=d_["n"])
        ds = al * (a - abar[d_["pos"]])
        Qd = Q * ds[:, None]
        g = [(Qd.T @ K).ravel(), np.stack([np.bincount(d_["b"], Qd[:, c], minlength=4) for c in range(self.qa)], 1).ravel()] if self.att else []
        if self.refQ:
            gQ = np.zeros((NR, self.qa))
            cq = ds[:, None] * (K @ M.T + qb[d_["b"]])  # d s / d EQ[q]
            ck = ds[:, None] * (Q @ M)  # d s / d EQ[k]
            for c in range(self.qa):
                gQ[:, c] = np.bincount(d_["q"], cq[:, c], minlength=NR) + np.bincount(d_["k"], ck[:, c], minlength=NR)
            g.append(gQ[SEEN].ravel())
        if self.refIn:
            gE = np.zeros((NR, D))
            for c in range(D):
                gE[:, c] = np.bincount(d_["cur"], gx[:, c], minlength=NR)
            g.append(gE[SEEN].ravel())
        if self.refVal:
            gE = np.zeros((NR, D))
            for c in range(D):
                gE[:, c] = np.bincount(d_["k"], al * gpos[:, c], minlength=NR)
            g.append(gE[SEEN].ravel())
        g = np.concatenate(g)
        o = self.sizes[0] + self.sizes[1]
        pen = 0.5 * LA * float((th[:o] ** 2).sum()) + 0.5 * self.lam_r * float((th[o:] ** 2).sum())
        g[:o] += LA * th[:o]
        g[o:] += self.lam_r * th[o:]
        return f + pen, g


def readout(arm, th, Wc):
    X = arm.forward(th, DATA["ro"])[0]
    W, Wc, r = pread.fit_pre(qlm, X, yr, V1, LW, LB, center=False, scale=False, sqrtm=True, W0c=Wc)
    return W, Wc, r


def fd_check(arm, th, W):
    rng = np.random.default_rng(5)
    u = rng.standard_normal(arm.n)
    u /= np.linalg.norm(u)
    f, g = arm.loss_grad(th, W)
    h = 1e-5
    fd = (arm.loss_grad(th + h * u, W)[0] - arm.loss_grad(th - h * u, W)[0]) / (2 * h)
    return {"directional_fd": fd, "analytic": float(g @ u), "rel": abs(fd - g @ u) / max(abs(fd), 1e-12)}


TRAIN_BIGRAMS = {(s[t - 1], s[t]) for s in e.train[:1000] for t in range(1, len(s))}
SEL_CUR = np.array([(s[t - 1] if t > 0 else -1) for s in e.sel for t in range(len(s))])
NOVEL = np.array([c >= 0 and counts[c] > 0 and counts[t_] > 0 and (c, t_) not in TRAIN_BIGRAMS for c, t_ in zip(SEL_CUR, ys)])


def eff_rank(A):
    sv = np.linalg.svd(A - A.mean(0), compute_uv=False)
    p_ = sv / sv.sum()
    return float(np.exp(-(p_ * np.log(np.maximum(p_, 1e-300))).sum()))


def train_bits(arm, th, W):
    return qlm.linear_nll(arm.forward(th, DATA["ro"])[0], yr, W) / math.log(2)


def run(name, lam_r):
    key = f"{name} lam_r {lam_r:.0e}"
    if key in res:
        return res[key]
    arm = Arm(name, lam_r)
    th = np.zeros(arm.n)
    t_run = time.time()
    W, Wc, _ = readout(arm, th, None)  # U's readout in this arm's coordinates (attention uniform, no offsets)
    train0, dev0 = train_bits(arm, th, W), pread.dev_bits(qlm, arm.forward(th, DATA["fit"])[0], yf, W)
    chk = fd_check(arm, th + 0.01 * np.random.default_rng(6).standard_normal(arm.n), W)
    assert chk["rel"] < 1e-5 or abs(chk["directional_fd"] - chk["analytic"]) < 1e-9, chk  # relative, or absolute when the derivative is tiny
    rounds = []
    for rd in (1, 2, 3):
        t0 = time.time()
        r = minimize(lambda x: arm.loss_grad(x, W), th, jac=True, method="L-BFGS-B", options={"maxiter": 300, "maxcor": 20, "gtol": 1e-7})
        th = r.x
        ta = time.time() - t0
        W, Wc, rb = readout(arm, th, Wc)
        dev = pread.dev_bits(qlm, arm.forward(th, DATA["fit"])[0], yf, W)
        o = arm.sizes[0] + arm.sizes[1]
        rounds.append({"dev": dev, "train": train_bits(arm, th, W), "step_converged": "CONVERGENCE" in str(r.message), "step_iterations": int(r.nit), "step_seconds": ta,
                       "readout_complete": rb["complete"], "readout_iterations": rb["iterations"],
                       "norm_attention": float(np.linalg.norm(th[:o])), "norm_offsets": float(np.linalg.norm(th[o:]))})
        np.save(f"runs/explore/repr-{name}-{lam_r:.0e}-r{rd}-th.npy", th)
        np.save(f"runs/explore/repr-{name}-{lam_r:.0e}-r{rd}-W.npy", W)
    ok = [i for i, r_ in enumerate(rounds) if all(x["step_converged"] and x["readout_complete"] for x in rounds[:i + 1])]
    ch = 1 + min(ok, key=lambda i: rounds[i]["dev"]) if ok else None
    out = {"fd_check": chk, "rounds": rounds, "chosen_round": ch, "admissible": ch is not None}
    if ch:
        th = np.load(f"runs/explore/repr-{name}-{lam_r:.0e}-r{ch}-th.npy")
        W = np.load(f"runs/explore/repr-{name}-{lam_r:.0e}-r{ch}-W.npy")
        tok, d = pread.diagnostics(arm.forward(th, DATA["sel"])[0], ys, W, UNSEEN, COMMON)
        np.save(f"runs/explore/repr-{name}-{lam_r:.0e}.tok.npy", tok)
        tokU = np.load("runs/explore/attreg-U.tok.npy")
        off = arm.offsets(th)
        base = {"R3": arm.EQb, "R5": EMB0, "R5u": EMB0, "R4": EMB0}.get(name)
        extra = {}
        if off is not None:
            moved = np.linalg.norm(off, axis=1) > 1e-9
            extra = {"drift_mean_rel": float((np.linalg.norm(off, axis=1)[moved] / np.maximum(np.linalg.norm(base[SEEN][moved], axis=1), 1e-12)).mean()),
                     "rows_moved": int(moved.sum()), "eff_rank_base": eff_rank(base[SEEN]), "eff_rank_refined": eff_rank(base[SEEN] + off)}
        out.update(dev=rounds[ch - 1]["dev"], select=d, minus_U=e.contrast(tok, tokU),
                   novel_bigrams={"tokens": int(NOVEL.sum()), "bits": float(tok[NOVEL].mean()), "U_bits": float(tokU[NOVEL].mean())},
                   train_change=rounds[ch - 1]["train"] - train0, dev_change=rounds[ch - 1]["dev"] - dev0, seconds=time.time() - t_run, **extra)
    res[key] = out
    save()
    e.log(f"[RP] {key}: " + (f"dev {out['dev']:.4f} (round {ch}; per round {[round(r_['dev'], 4) for r_ in rounds]}); select {out['select']['bits']:.4f} "
                             f"(seen {out['select']['seen_bits']:.3f}, common {out['select']['common_set_bits']:.4f}, novel bigrams {out['novel_bigrams']['bits']:.3f} vs U {out['novel_bigrams']['U_bits']:.3f}); "
                             f"train {out['train_change']:+.3f} dev {out['dev_change']:+.3f}; drift {out.get('drift_mean_rel', 0):.2f}, eff rank {out.get('eff_rank_base', 0):.1f}->{out.get('eff_rank_refined', 0):.1f}; {out['seconds']:.0f}s; - U {out['minus_U']['diff']:+.4f} "
                             f"[{out['minus_U']['ci95'][0]:+.4f}, {out['minus_U']['ci95'][1]:+.4f}]" if ch else "NO ADMISSIBLE ROUND")
          + f"; fd rel {chk['rel']:.1e}; step conv {[r_['step_converged'] for r_ in rounds]}; |offsets| {[round(r_['norm_offsets'], 2) for r_ in rounds]}")
    return out


run("R0", 0.0)
run("R1", 0.0)
# overnight pruning (2026-12-01): weaker penalties are skipped once stronger ones already overfit; R3's weaker
# penalties did not converge (recorded); R5 gets a stronger penalty instead of 1e-4
for name, lrs in (("R3", (1e-2, 1e-3, 1e-4)), ("R5", (1e-1, 1e-2, 1e-3)), ("R5u", (1e-1, 1e-2)), ("R4", (1e-1, 1e-2))):
    for lr in lrs:
        run(name, lr)
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
e.log("[RP] done")
