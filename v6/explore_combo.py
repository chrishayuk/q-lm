"""EXPLORATORY overnight (1k): combine the two mechanisms that survived their controls. Attention: the cooperative
BC (learned against the block-penalised readout, lam_R 3e-5, round 1). Readout: the same block penalty (lam_C 1e-5,
lam_R 3e-5, lam_b 1e-5), untied vs soft-tied (W_R penalised towards beta E^T instead of 0; beta learned; full
vocabulary). Reports tied - untied (the tie's effect at matched penalty) and tied - U. docs/tables/explore/combo-1k.json.
Prototype status: experiment harness; cooperative attention with the block-penalised, soft-tied readout; uses
qlm-block::readout::linear."""
import json, os, sys
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread, xdiag  # noqa: E402
qlm, e, DATA, states, V, D, EMB0 = (G[k] for k in ("qlm", "e", "DATA", "states", "V", "D", "EMB"))
V1 = V + 1
ET = np.ascontiguousarray(EMB0[:V1].T)
LC, LR, LB = 1e-5, 3e-5, 1e-5
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, 1000, ys)
p = np.load("runs/explore/coop-3e-05-r1-p.npy")
X = {k: states(DATA[k], p) for k in ("ro", "fit", "sel")}
W0 = np.load("runs/explore/coop-3e-05-r1-W.npy")
tok0 = np.load("runs/explore/coop-3e-05.tok.npy")
tokU = np.load("runs/explore/attreg-U.tok.npy")
shape, nW = W0.shape, W0.size


def fg(th):
    W = th[:nW].reshape(shape)
    beta = th[nW]
    f, g = qlm.linear_nll_grad(X["ro"], yr, np.ascontiguousarray(W))
    g = np.array(g)
    WC, R, b = W[:D], W[D:2 * D] - beta * ET, W[-1]
    f += 0.5 * LC * float((WC ** 2).sum()) + 0.5 * LR * float((R ** 2).sum()) + 0.5 * LB * float((b ** 2).sum())
    g[:D] += LC * WC
    g[D:2 * D] += LR * R
    g[-1] += LB * b
    return f, np.concatenate([g.ravel(), [-LR * float((R * ET).sum())]])


r = minimize(fg, np.concatenate([W0.ravel(), [0.0]]), jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxcor": 20, "gtol": 1e-7, "ftol": 1e-14, "maxfun": 6000})
f, g = fg(r.x)
W = np.ascontiguousarray(r.x[:nW].reshape(shape))
tok = pread.diagnostics(X["sel"], ys, W, POPS["unseen"], POPS["common"])[0]
np.save("runs/explore/combo-tied.tok.npy", tok)
np.save("runs/explore/combo-tied-W.npy", W)
out = {"beta": float(r.x[nW]), "complete": "CONVERGENCE" in str(r.message) and float(np.abs(g).max()) <= 1e-5, "iterations": int(r.nit),
       "dev": pread.dev_bits(qlm, X["fit"], yf, W), "dev_untied": pread.dev_bits(qlm, X["fit"], yf, W0), "select": float(tok.mean()), "select_untied": float(tok0.mean()),
       "tied_minus_untied": xdiag.report(e, tok, tok0, POPS, ys), "tied_minus_U": xdiag.report(e, tok, tokU, POPS, ys)}
json.dump(out, open("docs/tables/explore/combo-1k.json", "w"), indent=1)
e.log(f"[COMBO] beta {out['beta']:.3f}; complete {out['complete']}; dev {out['dev']:.4f} (untied {out['dev_untied']:.4f}); select {out['select']:.4f} (untied {out['select_untied']:.4f}); "
      f"tied - untied: {xdiag.line(out['tied_minus_untied'])}; tied - U: {xdiag.line(out['tied_minus_U'])}")
