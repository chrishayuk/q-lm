"""EXPLORATORY (contextual session 2026-12-01): contextual ADDRESSING at 10k, one block, one attention channel.
The BC score s(q, k) = EQ_q' M EQ_k + bb[band] + EQ_q' qb[band] gains a role-role term rho_q' B rho_k, where
rho = the causal HMM occurrence role (forward posterior after the token, data-ts/hmm-10000-50.npz) projected by ROLE-001's
P to its first 8 dims and scaled to unit mean norm: rho_q is the CURRENT word's role (prefix-dependent), rho_k the role at
the key position (its own prefix). So which earlier positions are read depends on how each occurrence was used, not only
on which word it is (contextual queries AND keys, C5).
Learning is local and alternating (no end-to-end backpropagation): with the readout W fixed at the 10k penalised BC
readout (runs/explore/t10-BC-W.npy), L-BFGS on the attention parameters (p, and B from 0) using the native credit
qlm.linear_nll_grad_input, early-stopped on dev 0-999 (lcurve.step_attention's rule: check every 10 iterations, stop
after 30 without improvement); then the penalised readout is refitted exactly (lam_w 1e-6, lam_b 1e-5), warm-started.
Arms (matched procedure):
  A0   the same attention step with B fixed at 0 (p only): the procedure control
  CA   p and B, occurrence roles
  CAs  p and B, roles permuted among occurrences of the same word (same parameters; occurrence identity destroyed)
Usage: python3 v6/ctx_addr10k.py [arms]. Results: docs/tables/explore/ctx-addr10k.json.
Prototype status: mechanism prototype; contextual addressing: role-role term rho_q B rho_k in the attention score ->
not ported; parity: none."""
import json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ONLY = sys.argv[1:]
sys.argv = ["lcurve.py", "--tag", "ctx-addr10k", "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v5"))
import hmm as hmmmod  # noqa: E402
import native, pread, xdiag  # noqa: E402

MAN = native.install(G)
qlm, e, DATA, V, D, EMB, EQ, split = (G[k] for k in ("qlm", "e", "DATA", "V", "D", "EMB", "EQ", "split"))
V1 = V + 1
import qexp  # noqa: E402

H = hmmmod.HMM.load("data-ts/hmm-10000-50.npz", qexp.core.wid)
L = np.log(np.maximum(H.A @ H.E, 1e-300))
L -= L.mean(0, keepdims=True)
U_, S_, _ = np.linalg.svd(L, full_matrices=False)
P8 = U_[:, :8] * S_[:8]
p0 = np.load("runs/explore/t10-BC-p.npy")
W = np.load("runs/explore/t10-BC-W.npy")
SRC = {"att": e.train[:10000], "fit": e.fit, "sel": e.sel}
DATA["att"] = DATA["ro"]
RES = os.environ.get("CTXRES", "docs/tables/explore/ctx-addr10k.json")
res = json.load(open(RES)) if os.path.exists(RES) else {"note": __doc__.split("\n")[0], "manifest": MAN, "arms": {}}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
DEADLINE = float(open("runs/explore/ctx-deadline.txt").read())
NP = len(p0)


def role_pairs(k, shuffle):
    """rho for each pair's query (current word's posterior) and key (the key position's posterior), lcurve pair order."""
    seqs = SRC[k]
    post = [np.asarray(H.forward(s)[0]) @ P8 for s in seqs]
    flat, toks = np.vstack(post), np.concatenate([np.asarray(s) for s in seqs])
    if shuffle:
        rs = np.random.default_rng(0)
        sh = flat.copy()
        order = np.argsort(toks, kind="stable")
        b = np.flatnonzero(np.r_[True, toks[order][1:] != toks[order][:-1], True])
        for a_, c_ in zip(b[:-1], b[1:]):
            idx = order[a_:c_]
            if len(idx) > 1:
                sh[idx] = flat[rs.permutation(idx)]
        flat = sh
    qi, ki, off = [], [], 0
    for s in seqs:
        for t in range(len(s)):
            for j in range(t - 1):
                qi.append(off + t - 1)
                ki.append(off + j)
        off += len(s)
    return flat[np.asarray(qi, dtype=np.int64)], flat[np.asarray(ki, dtype=np.int64)]


def attend(d_, p, B, rq, rk):
    M, bb, qb = split(p)
    Q = EQ[d_["q"]]
    s = ((Q @ M) * EQ[d_["k"]]).sum(1) + bb[d_["b"]] + (Q * qb[d_["b"]]).sum(1) + ((rq @ B) * rk).sum(1)
    mx = np.zeros(d_["n"])
    mx[d_["segpos"]] = np.maximum.reduceat(s, d_["starts"])
    ex = np.exp(s - mx[d_["pos"]])
    al = ex / np.bincount(d_["pos"], ex, minlength=d_["n"])[d_["pos"]]
    Vk = EMB[d_["k"]]
    r = np.stack([np.bincount(d_["pos"], al * Vk[:, c], minlength=d_["n"]) for c in range(D)], 1)
    return al, r


def X_of(d_, p, B, rq, rk):
    return np.ascontiguousarray(np.hstack([EMB[d_["cur"]], attend(d_, p, B, rq, rk)[1]]))


def lossgrad(x, d_, rq, rk, learnB):
    p, B = x[:NP], (x[NP:].reshape(8, 8) if learnB else np.zeros((8, 8)))
    al, r = attend(d_, p, B, rq, rk)
    X = np.ascontiguousarray(np.hstack([EMB[d_["cur"]], r]))
    f, g = qlm.linear_nll_grad_input(X, d_["y"], W, D, 2 * D)
    g = np.asarray(g) * d_["n"]
    a = np.einsum("pd,pd->p", g[d_["pos"]], EMB[d_["k"]])
    abar = np.bincount(d_["pos"], al * a, minlength=d_["n"])
    ds = al * (a - abar[d_["pos"]])
    gp = G["attn_grad"](d_, al, g)
    out = [gp]
    if learnB:
        out.append(((rq * ds[:, None]).T @ rk).ravel())
    return f, np.concatenate(out) / d_["n"]


def dev_nll(x, R, learnB):
    p, B = x[:NP], (x[NP:].reshape(8, 8) if learnB else np.zeros((8, 8)))
    return qlm.linear_nll(X_of(DATA["fit"], p, B, *R["fit"]), DATA["fit"]["y"], W) / math.log(2)


POPS = xdiag.populations(e, 10000, DATA["sel"]["y"])
toks = {"K0": np.load("runs/explore/role10k-K0.tok.npy")}
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
for arm in ONLY or ["CA", "A0", "CAs"]:
    if arm in res["arms"] and res["arms"][arm].get("complete"):
        toks[arm] = np.load(f"runs/explore/ctx-addr10k-{arm}.tok.npy")
        continue
    if time.time() > DEADLINE - 1500:
        e.log(f"[CTXADDR] {arm}: not started (under 25 min left)")
        break
    t0 = time.time()
    shuffle, learnB = arm == "CAs", arm != "A0"
    R = {k: role_pairs(k, shuffle) for k in ("att", "fit", "sel")}
    scl = float(np.linalg.norm(R["att"][0], axis=1).mean())
    R = {k: (v[0] / scl, v[1] / scl) for k, v in R.items()}
    x0 = np.r_[p0, np.zeros(64)] if learnB else p0.copy()
    best = [dev_nll(x0, R, learnB), x0.copy(), 0]
    hist, it = [f"0: {best[0]:.4f}"], [0]

    class Stop(Exception):
        pass

    def cb(x):
        it[0] += 1
        if time.time() > DEADLINE - 1500:
            raise Stop
        if it[0] % 10 == 0:
            b_ = dev_nll(x, R, learnB)
            hist.append(f"{it[0]}: {b_:.4f}")
            if b_ < best[0] - 1e-5:
                best[:] = [b_, x.copy(), it[0]]
            elif it[0] - best[2] >= 30:
                raise Stop

    stop = "converged"
    try:
        r_ = minimize(lambda x: lossgrad(x, DATA["att"], *R["att"], learnB), x0, jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 200, "maxcor": 20})
        stop = str(r_.message)
        b_ = dev_nll(r_.x, R, learnB)
        if b_ < best[0]:
            best[:] = [b_, r_.x.copy(), it[0]]
    except Stop:
        stop = "early stopping (dev 0-999) or session budget"
    x = best[1]
    p, B = x[:NP], (x[NP:].reshape(8, 8) if learnB else np.zeros((8, 8)))
    att_s = time.time() - t0
    e.log(f"[CTXADDR] {arm} attention step: dev (fixed W) {hist[0].split()[-1]} -> {best[0]:.4f} at {best[2]}; {stop}; {'; '.join(hist)}; |B| {np.abs(B).max():.3f}; {att_s:.0f}s")
    Xs = {k: X_of(DATA[k], p, B, *R[k if k != "ro" else "att"]) for k in ("ro", "fit", "sel")}
    Wn, _, _, rec = pread.fit_grouped_native(qlm, Xs["ro"], yr, V1, 1e-6, 1e-5, W0c=pread.to_collapsed(W, yr, V1), deadline=DEADLINE - 600, partial=True)
    tok = pread.diagnostics(Xs["sel"], ys, Wn, POPS["unseen"], POPS["common"])[0]
    np.save(f"runs/explore/ctx-addr10k-{arm}.tok.npy", tok)
    np.save(f"runs/explore/ctx-addr10k-{arm}-x.npy", x)
    np.save(f"runs/explore/ctx-addr10k-{arm}-W.npy", Wn)
    toks[arm] = tok
    rep = xdiag.report(e, tok, toks["K0"], POPS, ys)
    res["arms"][arm] = {"attention_dev_fixedW": best[0], "attention_trajectory": hist, "attention_stop": stop, "attention_seconds": att_s, "B_maxabs": float(np.abs(B).max()),
                        "dev": pread.dev_bits(qlm, Xs["fit"], yf, Wn), "train": pread.dev_bits(qlm, Xs["ro"], yr, Wn), "select": float(tok.mean()),
                        "complete": rec["complete"], "iterations": rec["iterations"], "readout_seconds": rec["seconds"], "vs_K0": rep}
    save()
    e.log(f"[CTXADDR] {arm}: dev {res['arms'][arm]['dev']:.4f}; select {tok.mean():.4f}; readout {rec['iterations']} it, complete {rec['complete']}; vs K0: {xdiag.line(rep)}")
for a, b in (("CA", "A0"), ("CA", "CAs"), ("CAs", "A0")):
    if a in toks and b in toks:
        res[f"{a} - {b}"] = xdiag.report(e, toks[a], toks[b], POPS, ys)
        e.log(f"[CTXADDR] {a} - {b}: {xdiag.line(res[f'{a} - {b}'])}")
save()
