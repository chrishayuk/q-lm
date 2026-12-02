"""(explore_coop.py, overnight: the same alternation, but every readout step uses the BLOCK penalty
lam_C = 1e-5, lam_R in {3e-5, 1e-4}: does attention learn differently against a readout that regularises the
read block more strongly (cooperative learning)? BC with lam_M 1e-2, lam_q 1e-3; round chosen on dev, including
round 0. Results: docs/tables/explore/coop-1k.json.)
EXPLORATORY: regularised attention at 1k, d = 32, with the penalised readout (lam_w, lam_b = 1e-5, 1e-5, the
1k grid's dev-best; sqrt(m) collapsed fit). Attention steps minimise the training NLL + lam_M/2 |M|^2 +
lam_q/2 |qb|^2 (shrinkage towards uniform, p = 0), fitted to convergence (L-BFGS-B, maxiter 300, no dev early
stopping); 3 alternating rounds, the round chosen on dev 0-999.
  B:  qb learned (68), lam_q in {1e-2, 1e-3, 1e-4, 1e-5}
  BC: M + qb learned (357), lam_M in {1e-2, 1e-3, 1e-4, 1e-5} at B's dev-chosen lam_q
Reference: U (one penalised readout fit; refits change nothing under this rule). Select reported for reading
only. Results: docs/tables/explore/attreg-1k.json (written after every configuration).
Prototype status: experiment harness; cooperative attention learning against a block-penalised readout (rerun); uses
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
RES = "docs/tables/explore/coop-B-1k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": "EXPLORATORY", "readout_lam": [LW, LB]}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
counts = np.bincount([w for s in e.train[:1000] for w in s], minlength=V1)
UNSEEN, COMMON = counts == 0, counts > 0
IM = np.r_[np.ones(Q1 * Q1), np.zeros(4 + 4 * Q1)].astype(bool)  # M entries
IQ = np.r_[np.zeros(Q1 * Q1 + 4), np.ones(4 * Q1)].astype(bool)  # qb entries
MASKS = {"B": IQ, "BC": IM | IQ}


LR = [1e-5]


def readout(p, Wc):
    lw = np.r_[np.full(32, LW), np.full(32, LR[0])]
    W, Wc, r = pread.fit_pre(qlm, states(DATA["ro"], p), yr, V1, lw, LB, center=False, scale=False, sqrtm=True, W0c=Wc)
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


tokU = np.load("runs/explore/attreg-U.tok.npy")
WU0 = np.load("runs/explore/attreg-U-W.npy")


def run(lr, arm="BC"):
    key = f"{arm} lam_R {lr:.0e}"
    if key in res:
        return
    LR[0] = lr
    p0_ = np.zeros(NP)
    W, Wc, _ = readout(p0_, None)
    dev0 = pread.dev_bits(qlm, states(DATA["fit"], p0_), yf, W)
    p, rounds = p0_.copy(), []
    for rd in (1, 2, 3):
        p_new, ra = att_step(p, W, MASKS[arm], 1e-2, 1e-3)
        W_new, Wc, rb = readout(p_new, Wc)
        p, W = p_new, W_new
        dev = pread.dev_bits(qlm, states(DATA["fit"], p), yf, W)
        rounds.append({"dev": dev, "attention": ra, "readout_complete": rb["complete"], "norm_M": float(np.linalg.norm(p[IM])), "norm_qb": float(np.linalg.norm(p[IQ]))})
        np.save(f"runs/explore/coop-{arm}-{lr:.0e}-r{rd}-p.npy", p)
        np.save(f"runs/explore/coop-{arm}-{lr:.0e}-r{rd}-W.npy", W)
    ok = [i for i in range(3) if all(x["attention"]["converged"] and x["readout_complete"] for x in rounds[:i + 1])]
    best = min(ok, key=lambda i: rounds[i]["dev"]) if ok else None
    if best is None or dev0 <= rounds[best]["dev"]:
        res[key] = {"chosen_round": 0, "dev_round0": dev0, "rounds": rounds}
        save()
        e.log(f"[COOP] {key}: round 0 chosen (dev {dev0:.4f}); per round {[round(x['dev'], 4) for x in rounds]}")
        return
    p = np.load(f"runs/explore/coop-{arm}-{lr:.0e}-r{best + 1}-p.npy")
    W = np.load(f"runs/explore/coop-{arm}-{lr:.0e}-r{best + 1}-W.npy")
    t = tok(p, W)[0]
    np.save(f"runs/explore/coop-{arm}-{lr:.0e}.tok.npy", t)
    import xdiag
    POPS = xdiag.populations(e, 1000, ys)
    out = {"chosen_round": best + 1, "dev": rounds[best]["dev"], "select": float(t.mean()), "rounds": rounds,
           "vs_U": xdiag.report(e, t, tokU, POPS, ys),
           "vs_fixed_attention_blockpen": xdiag.report(e, t, np.load(f"runs/explore/bp-BC-1e-05-{lr:.0e}.tok.npy"), POPS, ys)}
    res[key] = out
    save()
    e.log(f"[COOP] {key}: dev {out['dev']:.4f} (round {best + 1}; per round {[round(x['dev'], 4) for x in rounds]}); select {out['select']:.4f}; "
          f"vs U: {xdiag.line(out['vs_U'])}; vs fixed-attention block penalty: {xdiag.line(out['vs_fixed_attention_blockpen'])}")


for lr in (3e-5,):
    run(lr, "B")
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
