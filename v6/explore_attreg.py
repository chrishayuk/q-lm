"""EXPLORATORY: regularised attention at 1k, d = 32, with the penalised readout (lam_w, lam_b = 1e-5, 1e-5, the
1k grid's dev-best; sqrt(m) collapsed fit). Attention steps minimise the training NLL + lam_M/2 |M|^2 +
lam_q/2 |qb|^2 (shrinkage towards uniform, p = 0), fitted to convergence (L-BFGS-B, maxiter 300, no dev early
stopping); 3 alternating rounds, the round chosen on dev 0-999.
  B:  qb learned (68), lam_q in {1e-2, 1e-3, 1e-4, 1e-5}
  BC: M + qb learned (357), lam_M in {1e-2, 1e-3, 1e-4, 1e-5} at B's dev-chosen lam_q
Reference: U (one penalised readout fit; refits change nothing under this rule). Select reported for reading
only. Results: docs/tables/explore/attreg-1k.json (written after every configuration).
Prototype status: experiment harness; regularised attention steps (L2 on M, qb) with the penalised readout; uses
qlm-block::readout::linear."""
import json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread  # noqa: E402

qlm, e, DATA, states, NP, V, Q1, loss_grad = (G[k] for k in ("qlm", "e", "DATA", "states", "NP", "V", "Q1", "loss_grad"))
V1 = V + 1
LW, LB = 1e-5, 1e-5
RES = "docs/tables/explore/attreg-1k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": "EXPLORATORY", "readout_lam": [LW, LB]}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
counts = np.bincount([w for s in e.train[:1000] for w in s], minlength=V1)
UNSEEN, COMMON = counts == 0, counts > 0
IM = np.r_[np.ones(Q1 * Q1), np.zeros(4 + 4 * Q1)].astype(bool)  # M entries
IQ = np.r_[np.zeros(Q1 * Q1 + 4), np.ones(4 * Q1)].astype(bool)  # qb entries
MASKS = {"B": IQ, "BC": IM | IQ}


def readout(p, Wc):
    W, Wc, r = pread.fit_pre(qlm, states(DATA["ro"], p), yr, V1, LW, LB, center=False, scale=False, sqrtm=True, W0c=Wc)
    return W, Wc, r


def att_step(p, W, mask, lam_M, lam_q):
    free = np.flatnonzero(mask)
    lam = np.where(IM, lam_M, lam_q)[free]

    def fg(x):
        q = p.copy()
        q[free] = x
        f, g = loss_grad(q, DATA["att"], W)
        return f + 0.5 * float((lam * x * x).sum()), g[free] + lam * x

    t0 = time.time()
    r = minimize(fg, p[free], jac=True, method="L-BFGS-B", options={"maxiter": 300, "maxcor": 20, "gtol": 1e-7})
    q = p.copy()
    q[free] = r.x
    return q, {"stop": str(r.message), "iterations": int(r.nit), "converged": "CONVERGENCE" in str(r.message), "seconds": time.time() - t0}


def tok(p, W):
    return pread.diagnostics(states(DATA["sel"], p), ys, W, UNSEEN, COMMON)


if "U" not in res:
    WU, WcU, rU = readout(np.zeros(NP), None)
    np.save("runs/explore/attreg-U-W.npy", WU)
    np.save("runs/explore/attreg-U-Wc.npy", WcU)
    tU, dU = tok(np.zeros(NP), WU)
    np.save("runs/explore/attreg-U.tok.npy", tU)
    res["U"] = {"dev": pread.dev_bits(qlm, states(DATA["fit"], np.zeros(NP)), yf, WU), "select": dU, "readout": rU}
    save()
WU, WcU = np.load("runs/explore/attreg-U-W.npy"), np.load("runs/explore/attreg-U-Wc.npy")
tokU = np.load("runs/explore/attreg-U.tok.npy")
e.log(f"[AR] U: dev {res['U']['dev']:.4f}; select {res['U']['select']['bits']:.4f}")


def run(arm, lam_M, lam_q):
    key = f"{arm} lam_M {lam_M:.0e} lam_q {lam_q:.0e}"
    if key in res:
        return res[key]
    p, W, Wc, rounds = np.zeros(NP), WU, WcU, []
    for rd in (1, 2, 3):
        p_new, ra = att_step(p, W, MASKS[arm], lam_M, lam_q)
        W_new, Wc, rb = readout(p_new, Wc)
        p, W = p_new, W_new
        dev = pread.dev_bits(qlm, states(DATA["fit"], p), yf, W)
        rounds.append({"dev": dev, "attention": ra, "readout_iterations": rb["iterations"], "readout_complete": rb["complete"],
                       "norm_M": float(np.linalg.norm(p[IM])), "norm_qb": float(np.linalg.norm(p[IQ]))})
        np.save(f"runs/explore/attreg-{arm}-{lam_M:.0e}-{lam_q:.0e}-r{rd}-p.npy", p)
        np.save(f"runs/explore/attreg-{arm}-{lam_M:.0e}-{lam_q:.0e}-r{rd}-W.npy", W)
    ch = 1 + int(np.argmin([r_["dev"] for r_ in rounds]))
    p = np.load(f"runs/explore/attreg-{arm}-{lam_M:.0e}-{lam_q:.0e}-r{ch}-p.npy")
    W = np.load(f"runs/explore/attreg-{arm}-{lam_M:.0e}-{lam_q:.0e}-r{ch}-W.npy")
    t, d = tok(p, W)
    out = {"rounds": rounds, "chosen_round": ch, "dev": rounds[ch - 1]["dev"], "select": d, "minus_U": e.contrast(t, tokU)}
    res[key] = out
    save()
    e.log(f"[AR] {key}: dev {out['dev']:.4f} (round {ch}; per round {[round(r_['dev'], 4) for r_ in rounds]}); select {d['bits']:.4f}; "
          f"- U {out['minus_U']['diff']:+.4f} [{out['minus_U']['ci95'][0]:+.4f}, {out['minus_U']['ci95'][1]:+.4f}]; "
          f"|M| {rounds[ch - 1]['norm_M']:.2f} |qb| {rounds[ch - 1]['norm_qb']:.2f}; att conv {[r_['attention']['converged'] for r_ in rounds]}")
    return out


GRID = [1e-2, 1e-3, 1e-4, 1e-5]
for lq in GRID:
    run("B", 0.0, lq)
bq = min(GRID, key=lambda l_: res[f"B lam_M {0.0:.0e} lam_q {l_:.0e}"]["dev"])
res["B_choice"] = bq
save()
for lm in GRID:
    run("BC", lm, bq)
bm = min(GRID, key=lambda l_: res[f"BC lam_M {l_:.0e} lam_q {bq:.0e}"]["dev"])
res["BC_choice"] = [bm, bq]
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
e.log(f"[AR] chosen: B lam_q {bq:.0e}; BC lam_M {bm:.0e}")
