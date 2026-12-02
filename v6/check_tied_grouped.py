"""CHECK (2026-12-01): the exact grouped tied readout (pread.fit_tied_grouped) against the overnight full-
vocabulary tied fits at 1k (docs/tables/explore/tie-ctrl-1k.json): objective, beta, dev, and the FULL
ungrouped gradient at the expanded solution (by convexity, a full gradient <= 1e-5 means it is the optimum).
Also a toy with distinct non-zero unseen priors (no merging possible) against a direct full fit.
Results: docs/tables/explore/tied-grouped-check.json.
Prototype status: experiment harness; check: exact grouped tied readout against full-vocabulary tied fits; uses
qlm-block::readout::linear."""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread  # noqa: E402

qlm, e, DATA, states, NP, V, D, EMB0 = (G[k] for k in ("qlm", "e", "DATA", "states", "NP", "V", "D", "EMB"))
V1 = V + 1
ET = np.ascontiguousarray(EMB0[:V1].T)
yr, yf = DATA["ro"]["y"], DATA["fit"]["y"]
counts = np.bincount([w for s in e.train[:1000] for w in s], minlength=V1)
seen = np.flatnonzero(counts[:V] > 0)
PS = ET.copy()
PS[:, seen] = ET[:, np.random.default_rng(4).permutation(seen)]
REF = json.load(open("docs/tables/explore/tie-ctrl-1k.json"))
zero = np.linalg.norm(ET, axis=0) < 1e-12
uns = np.bincount(yr, minlength=V1) == 0
out = {"note": "CHECK: exact grouped tied readout vs overnight full-vocabulary fits (1k)",
       "zero_prior_columns": int(zero.sum()), "unseen_in_readout": int(uns.sum()), "unseen_with_nonzero_prior": int((uns & ~zero).sum())}
print(out)
ARMS = {"U": np.zeros(NP), "BC": np.load("runs/explore/attreg-BC-1e-02-1e-03-r1-p.npy")}
cases = [("U", "tied", ET, True), ("U", "untied_same_penalty", ET, False), ("U", "shuffled_prior", PS, True), ("BC", "tied", ET, True)]
for arm, kind, prior, bf in cases:
    X = states(DATA["ro"], ARMS[arm])
    lt = REF[arm]["chosen_lam_t"]
    W, beta, _, rec = pread.fit_tied_grouped(qlm, X, yr, V1, prior, 1e-5, lt, 1e-5, beta_free=bf)
    ref = REF[arm][kind]
    rec["dev"] = pread.dev_bits(qlm, states(DATA["fit"], ARMS[arm]), yf, W)
    rec["ref"] = {k: ref[k] for k in ("objective", "beta", "dev", "seconds")}
    rec["objective_minus_ref"] = rec["objective"] - ref["objective"]
    out[f"{arm} {kind}"] = rec
    print(f"{arm} {kind} lam_t {lt:.0e}: objective {rec['objective']:.12f} (ref {ref['objective']:.12f}, diff {rec['objective_minus_ref']:+.2e}); "
          f"beta {beta:.5f} (ref {ref['beta']:.5f}); dev {rec['dev']:.6f} (ref {ref['dev']:.6f}); full grad {rec['grad_max']:.1e}; "
          f"classes {rec['grouped_classes']} ({rec['unseen_groups']} unseen groups); {rec['iterations']} it, {rec['seconds']:.0f}s (ref {ref['seconds']:.0f}s); complete {rec['complete']}")

# toy: distinct non-zero priors on unseen classes, so no merging; plus two classes sharing a prior
rng = np.random.default_rng(0)
n, d, v = 400, 4, 30
Xt = rng.standard_normal((n, 2 * d))
yt = rng.integers(0, 20, n)  # classes 20-29 unseen
Pt = rng.standard_normal((d, v))
Pt[:, 25] = Pt[:, 26] = Pt[:, 27]  # three unseen classes share a prior
Pt[:, 28] = Pt[:, 29] = 0.0
Wg, bg, _, rg = pread.fit_tied_grouped(qlm, Xt, yt, v, Pt, 1e-2, 3e-2, 1e-2)
# direct full fit: same function with sqrtm off and every class forced separate is not available, so fit the full objective directly
from scipy.optimize import minimize  # noqa: E402


def full(th):
    W = th[:-1].reshape(2 * d + 1, v)
    beta = th[-1]
    f, g = qlm.linear_nll_grad(Xt, yt, np.ascontiguousarray(W))
    g = np.array(g)
    R = W[d:2 * d] - beta * Pt
    f += 0.5 * 1e-2 * (W[:d] ** 2).sum() + 0.5 * 3e-2 * (R ** 2).sum() + 0.5 * 1e-2 * (W[-1] ** 2).sum()
    g[:d] += 1e-2 * W[:d]
    g[d:2 * d] += 3e-2 * R
    g[-1] += 1e-2 * W[-1]
    return f, np.concatenate([g.ravel(), [-3e-2 * (R * Pt).sum()]])


o = minimize(full, np.zeros((2 * d + 1) * v + 1), jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-10, "ftol": 1e-15})
out["toy"] = {"grouped_classes": rg["grouped_classes"], "unseen_groups": rg["unseen_groups"], "objective_grouped": rg["objective"], "objective_full": float(o.fun),
              "max_abs_W_diff": float(np.abs(Wg - o.x[:-1].reshape(2 * d + 1, v)).max()), "beta_diff": abs(bg - float(o.x[-1])), "grad_max": rg["grad_max"]}
print("toy:", out["toy"])
json.dump(out, open("docs/tables/explore/tied-grouped-check.json", "w"), indent=1)
