"""EXPLORATORY overnight (10k): distance-only B under the penalised rule, matched to explore_tie10k.py's BC (same
readout penalties, one round from uniform, qb only, L2 1e-3, exact readout refit). docs/tables/explore/b-10k.json.
Prototype status: experiment harness; distance-only attention under the penalised rule; uses qlm-block::readout::linear."""
import json, os, sys, time
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-10k", "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread, xdiag  # noqa: E402
qlm, e, DATA, states, NP, V, Q1, loss_grad = (G[k] for k in ("qlm", "e", "DATA", "states", "NP", "V", "Q1", "loss_grad"))
V1 = V + 1
T = json.load(open("docs/tables/explore/tie-10k.json"))
LW, LB = T["lam"]
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, 10000, ys)
WU = np.load("runs/explore/t10-U-W.npy")
free = np.flatnonzero(np.r_[np.zeros(Q1 * Q1 + 4), np.ones(4 * Q1)])
p0 = np.zeros(NP)


def fg(x):
    q = p0.copy()
    q[free] = x
    f, g = loss_grad(q, DATA["att"], WU)
    return f + 0.5e-3 * float(x @ x), g[free] + 1e-3 * x


t0 = time.time()
o = minimize(fg, p0[free], jac=True, method="L-BFGS-B", options={"maxiter": 300, "gtol": 1e-7})
p = p0.copy()
p[free] = o.x
X = {k: states(DATA[k], p) for k in ("ro", "fit", "sel")}
W, _, r = pread.fit_pre(qlm, X["ro"], yr, V1, LW, LB, center=False, scale=False, sqrtm=True, W0c=np.load("runs/explore/t10-U-Wc.npy"))
tok = pread.diagnostics(X["sel"], ys, W, POPS["unseen"], POPS["common"])[0]
np.save("runs/explore/t10-B.tok.npy", tok)
np.save("runs/explore/t10-B-p.npy", p)
out = {"dev": pread.dev_bits(qlm, X["fit"], yf, W), "select": float(tok.mean()), "attention_converged": "CONVERGENCE" in str(o.message), "readout_complete": r["complete"],
       "seconds": time.time() - t0, "vs_U": xdiag.report(e, tok, np.load("runs/explore/t10-U.tok.npy"), POPS, ys),
       "BC_minus_B": xdiag.report(e, np.load("runs/explore/t10-BC.tok.npy"), tok, POPS, ys)}
json.dump(out, open("docs/tables/explore/b-10k.json", "w"), indent=1)
e.log(f"[B10] B: dev {out['dev']:.4f}; select {out['select']:.4f}; vs U: {xdiag.line(out['vs_U'])}; BC - B: {xdiag.line(out['BC_minus_B'])}; "
      f"att conv {out['attention_converged']}; readout complete {out['readout_complete']}; {out['seconds']:.0f}s")
