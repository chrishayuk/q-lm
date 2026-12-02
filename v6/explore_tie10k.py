"""EXPLORATORY overnight (10k, d = 32): does soft read-channel tying survive at 10k?
1. Readout penalties at 10k: a small coordinate search on U's states (exact sqrt(m) collapsed fits):
   lam_w over {1e-5, 3e-6, 1e-6} at lam_b 1e-5, then lam_b over {1e-5, 1e-6} at the chosen lam_w (dev 0-999).
2. U: the penalised readout at that pair. BC: one alternating round from uniform (attention step with the
   readout frozen: L2 lam_M 1e-2, lam_q 1e-3 as at 1k, L-BFGS-B to convergence, native vocabulary path; then the
   exact readout refit). One round only (at 1k round 1 was always chosen).
3. Tying on BC (and U if time): the full-vocabulary objective with lam_t/2 |W_R - beta E^T|^2 replacing
   lam_w/2 |W_R|^2, lam_t in {lam_w, 3 lam_w}, warm-started from the untied solution; chosen on dev.
Reports select, retrieval-eligible, novel bigrams, common set with story-bootstrap intervals.
Results: docs/tables/explore/tie-10k.json (written after every step).
Prototype status: experiment harness; soft read-channel tying at 10k; uses qlm-block::readout::linear."""
import json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
DEADLINE = float(open("runs/explore/overnight-deadline.txt").read()) if os.path.exists("runs/explore/overnight-deadline.txt") else None
sys.argv = ["lcurve.py", "--tag", "explore-pen-10k", "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread, xdiag  # noqa: E402

qlm, e, DATA, states, NP, V, D, EMB0, Q1, loss_grad = (G[k] for k in ("qlm", "e", "DATA", "states", "NP", "V", "D", "EMB", "Q1", "loss_grad"))
V1 = V + 1
ET = np.ascontiguousarray(EMB0[:V1].T)
RES = "docs/tables/explore/tie-10k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": "EXPLORATORY overnight 2026-12-01"}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, 10000, ys)
IM = np.r_[np.ones(Q1 * Q1), np.zeros(4 + 4 * Q1)].astype(bool)
IQ = np.r_[np.zeros(Q1 * Q1 + 4), np.ones(4 * Q1)].astype(bool)
log = e.log


def left():
    return (DEADLINE - time.time()) if DEADLINE else 1e9


def tok_of(X, W):
    return pread.diagnostics(X, ys, W, POPS["unseen"], POPS["common"])[0]


p0 = np.zeros(NP)
XU = {k: states(DATA[k], p0) for k in ("ro", "fit", "sel")}

# 1. readout penalties
if "lam" not in res:
    fits = {}
    for lw in (1e-5, 3e-6, 1e-6):
        W, _, r = pread.fit_pre(qlm, XU["ro"], yr, V1, lw, 1e-5, center=False, scale=False, sqrtm=True)
        fits[(lw, 1e-5)] = (pread.dev_bits(qlm, XU["fit"], yf, W), r["complete"], r["seconds"])
        log(f"[T10] lam_w {lw:.0e} lam_b 1e-05: dev {fits[(lw, 1e-5)][0]:.4f}; complete {r['complete']}; {r['iterations']} it; {r['seconds']:.0f}s")
    lw = min((k for k in fits if fits[k][1]), key=lambda k: fits[k][0])[0]
    for lb in (1e-6,):
        W, _, r = pread.fit_pre(qlm, XU["ro"], yr, V1, lw, lb, center=False, scale=False, sqrtm=True)
        fits[(lw, lb)] = (pread.dev_bits(qlm, XU["fit"], yf, W), r["complete"], r["seconds"])
        log(f"[T10] lam_w {lw:.0e} lam_b {lb:.0e}: dev {fits[(lw, lb)][0]:.4f}; complete {r['complete']}; {r['iterations']} it; {r['seconds']:.0f}s")
    best = min((k for k in fits if fits[k][1] and k[0] == lw), key=lambda k: fits[k][0])
    res["lam"] = list(best)
    res["lam_search"] = {f"{k[0]:.0e},{k[1]:.0e}": v for k, v in fits.items()}
    save()
LW, LB = res["lam"]
log(f"[T10] readout penalties lam_w {LW:.0e}, lam_b {LB:.0e}")

# 2. U and BC
if "U" not in res:
    W, Wc, r = pread.fit_pre(qlm, XU["ro"], yr, V1, LW, LB, center=False, scale=False, sqrtm=True)
    np.save("runs/explore/t10-U-W.npy", W)
    np.save("runs/explore/t10-U-Wc.npy", Wc)
    t = tok_of(XU["sel"], W)
    np.save("runs/explore/t10-U.tok.npy", t)
    res["U"] = {"dev": pread.dev_bits(qlm, XU["fit"], yf, W), "select": float(t.mean())}
    save()
    log(f"[T10] U: {res['U']}")
WU = np.load("runs/explore/t10-U-W.npy")
tokU = np.load("runs/explore/t10-U.tok.npy")
if "BC" not in res:
    free = np.flatnonzero(IM | IQ)
    lam = np.where(IM, 1e-2, 1e-3)[free]

    def fg(x):
        q = p0.copy()
        q[free] = x
        f, g = loss_grad(q, DATA["att"], WU)
        return f + 0.5 * float((lam * x * x).sum()), g[free] + lam * x
    t0 = time.time()
    o = minimize(fg, p0[free], jac=True, method="L-BFGS-B", options={"maxiter": 300, "gtol": 1e-7})
    p = p0.copy()
    p[free] = o.x
    np.save("runs/explore/t10-BC-p.npy", p)
    XB = {k: states(DATA[k], p) for k in ("ro", "fit", "sel")}
    W, _, r = pread.fit_pre(qlm, XB["ro"], yr, V1, LW, LB, center=False, scale=False, sqrtm=True, W0c=np.load("runs/explore/t10-U-Wc.npy"))
    np.save("runs/explore/t10-BC-W.npy", W)
    t = tok_of(XB["sel"], W)
    np.save("runs/explore/t10-BC.tok.npy", t)
    res["BC"] = {"dev": pread.dev_bits(qlm, XB["fit"], yf, W), "select": float(t.mean()), "attention_converged": "CONVERGENCE" in str(o.message),
                 "attention_iterations": int(o.nit), "readout_complete": r["complete"], "seconds": time.time() - t0, "vs_U": xdiag.report(e, t, tokU, POPS, ys)}
    save()
    log(f"[T10] BC: dev {res['BC']['dev']:.4f}; select {res['BC']['select']:.4f}; vs U: {xdiag.line(res['BC']['vs_U'])}; {res['BC']['seconds']:.0f}s")


# 3. tying
def fit_tied(X, W0, lt, prior=ET, beta_free=True):
    shape, nW = W0.shape, W0.size

    def fg(th):
        W = th[:nW].reshape(shape)
        beta = th[nW] if beta_free else 0.0
        f, g = qlm.linear_nll_grad(X, yr, np.ascontiguousarray(W))
        g = np.array(g)
        WC, R, b = W[:D], W[D:2 * D] - beta * prior, W[-1]
        f += 0.5 * LW * float((WC ** 2).sum()) + 0.5 * lt * float((R ** 2).sum()) + 0.5 * LB * float((b ** 2).sum())
        g[:D] += LW * WC
        g[D:2 * D] += lt * R
        g[-1] += LB * b
        return f, np.concatenate([g.ravel(), [-lt * float((R * prior).sum()) if beta_free else 0.0]])

    t0 = time.time()
    r = minimize(fg, np.concatenate([W0.ravel(), [0.0]]), jac=True, method="L-BFGS-B",
                 options={"maxiter": 2000, "maxcor": 20, "gtol": 1e-7, "ftol": 1e-14, "maxfun": 4000})
    f, g = fg(r.x)
    gmax = float(np.abs(g).max())
    return np.ascontiguousarray(r.x[:nW].reshape(shape)), float(r.x[nW]), {"iterations": int(r.nit), "complete": "CONVERGENCE" in str(r.message) and gmax <= 1e-5,
                                                                        "grad_max": gmax, "seconds": time.time() - t0}


pB = np.load("runs/explore/t10-BC-p.npy")
XB = {k: states(DATA[k], pB) for k in ("ro", "fit", "sel")}
WB = np.load("runs/explore/t10-BC-W.npy")
tokB = np.load("runs/explore/t10-BC.tok.npy")
for lt_mult in (1.0, 3.0):
    key = f"BC tied lam_t {lt_mult:g} x lam_w"
    if key in res:
        continue
    if left() < 1500:
        log(f"[T10] {key}: skipped, {left() / 60:.0f} min to the deadline")
        break
    W, beta, r = fit_tied(XB["ro"], WB, lt_mult * LW)
    t = tok_of(XB["sel"], W)
    r.update(beta=beta, dev=pread.dev_bits(qlm, XB["fit"], yf, W), select=float(t.mean()), vs_untied=xdiag.report(e, t, tokB, POPS, ys))
    np.save(f"runs/explore/t10-BC-tied-{lt_mult:g}.tok.npy", t)
    res[key] = r
    save()
    log(f"[T10] {key}: beta {beta:.3f}; dev {r['dev']:.4f} (untied {res['BC']['dev']:.4f}); select {r['select']:.4f}; vs untied BC: {xdiag.line(r['vs_untied'])}; "
        f"{r['iterations']} it; complete {r['complete']}; {r['seconds']:.0f}s")
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
log("[T10] done")
