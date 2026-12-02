"""EXPLORATORY (1k, d = 32): soft input/output coupling of the read channel ("weight tying", softly).
NAME-RECALL-002 found identity is lost between the read and the readout (A3b - A3a = +4.26 bits): reading word N
does not raise N's logit, because the readout's read block W_R[:, N] is not aligned with e_N. Here the readout
objective penalises W_R towards beta E^T instead of towards 0:

    f(W, beta) = mean NLL + lam_w/2 |W_C|^2 + lam_t/2 |W_R - beta E^T|^2 + lam_b/2 |b|^2

(E = the value embeddings, END = 0; beta a learned scalar; jointly convex in (W, beta)). At beta = 0 and
lam_t = lam_w this is the registered penalised rule (lam_w = lam_b = 1e-5). With tying, reading e_N adds
beta |e_N|^2 to N's logit: a direct identity path. Unseen classes are no longer interchangeable (their prior
columns differ), so fits use the full 8,526-class objective, warm-started from the untied solution.
Attention is held fixed: U (uniform) and BC (the 1k regularised diagnostic's BC, lam_M 1e-2, lam_q 1e-3, round 1).
lam_t in {1e-5, 1e-4, 1e-3, 1e-2}, chosen on dev 0-999 per attention arm. Select for reading only, with the
retrieval-eligible group (targets already in the sentence), where an identity path should matter.
Results: docs/tables/explore/tie-1k.json.

CONTROLS (explore_tie_ctrl.py): at each arm's dev-chosen lam_t, (a) UNTIED: beta held at 0 with the same
read-channel penalty lam_t on W_R (separates tying from changing the penalty); (b) SHUFFLED: the prior E^T with
its columns permuted among seen words (seed 4), beta free (does the matching identity matter?). Retrieval-
eligible subgroup differences get a story-bootstrap interval. Results: docs/tables/explore/tie-ctrl-1k.json.
Prototype status: experiment harness; soft-tying controls; uses qlm-block::readout::linear."""
import json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread  # noqa: E402

qlm, e, DATA, states, NP, V, D, EMB0 = (G[k] for k in ("qlm", "e", "DATA", "states", "NP", "V", "D", "EMB"))
V1 = V + 1
LW, LB = 1e-5, 1e-5
ET = np.ascontiguousarray(EMB0[:V1].T)  # D x V1: column c is e_c (END zero)
RES = "docs/tables/explore/tie-ctrl-1k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": "EXPLORATORY"}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
counts = np.bincount([w for s in e.train[:1000] for w in s], minlength=V1)
UNSEEN, COMMON = counts == 0, counts > 0


def fit_tied(X, W0, lt, prior=None, beta_free=True):
    P = ET if prior is None else prior
    shape = W0.shape
    nW = W0.size

    def fg(th):
        W = th[:nW].reshape(shape)
        beta = th[nW] if beta_free else 0.0
        f, g = qlm.linear_nll_grad(X, yr, np.ascontiguousarray(W))
        g = np.array(g)
        WC, R, b = W[:D], W[D:2 * D] - beta * P, W[-1]
        f += 0.5 * LW * float((WC ** 2).sum()) + 0.5 * lt * float((R ** 2).sum()) + 0.5 * LB * float((b ** 2).sum())
        g[:D] += LW * WC
        g[D:2 * D] += lt * R
        g[-1] += LB * b
        gb = -lt * float((R * P).sum()) if beta_free else 0.0
        return f, np.concatenate([g.ravel(), [gb]])

    t0 = time.time()
    r = minimize(fg, np.concatenate([W0.ravel(), [0.0]]), jac=True, method="L-BFGS-B",
                 options={"maxiter": 3000, "maxcor": 20, "gtol": 1e-7, "ftol": 1e-14, "maxfun": 6000})
    f, g = fg(r.x)
    gmax = float(np.abs(g).max())
    return np.ascontiguousarray(r.x[:nW].reshape(shape)), float(r.x[nW]), {
        "objective": float(f), "grad_max": gmax, "iterations": int(r.nit), "stop": str(r.message),
        "complete": "CONVERGENCE" in str(r.message) and gmax <= 1e-5, "seconds": time.time() - t0}




def sub_contrast(a, b, m):
    d = (a - b) * m
    ssum = np.bincount(e.sidx, d, minlength=e.nst)
    scnt = np.bincount(e.sidx, m.astype(float), minlength=e.nst)
    bs = ssum[e.BOOT].sum(1) / scnt[e.BOOT].sum(1)
    return {"diff": float(d.sum() / m.sum()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}


MAIN = json.load(open("docs/tables/explore/tie-1k.json"))
RE = e.groups["retrieval-eligible"]
seen = np.flatnonzero(counts[:V] > 0)
PS = ET.copy()
PS[:, seen] = ET[:, np.random.default_rng(4).permutation(seen)]
ARMS = {"U": (np.zeros(NP), "runs/explore/attreg-U-W.npy"),
        "BC": (np.load("runs/explore/attreg-BC-1e-02-1e-03-r1-p.npy"), "runs/explore/attreg-BC-1e-02-1e-03-r1-W.npy")}
for arm, (p, wpath) in ARMS.items():
    grid = {k: v for k, v in MAIN[arm].items() if k.startswith("lam_t") and v["complete"]}
    best = min(grid, key=lambda k: grid[k]["dev"])
    lt = float(best.split()[1])
    X, Xf, Xs = (states(DATA[k], p) for k in ("ro", "fit", "sel"))
    W0 = np.load(wpath)
    tok0 = pread.diagnostics(Xs, ys, W0, UNSEEN, COMMON)[0]
    out = {"chosen_lam_t": lt, "tied": grid[best]}
    Wt, bt, _ = fit_tied(X, W0, lt)
    tokT = pread.diagnostics(Xs, ys, Wt, UNSEEN, COMMON)[0]
    out["tied_retrieval_vs_untied_baseline"] = sub_contrast(tokT, tok0, RE)
    for name, kw in (("untied_same_penalty", dict(beta_free=False)), ("shuffled_prior", dict(prior=PS))):
        W, beta, r = fit_tied(X, W0, lt, **kw)
        tok = pread.diagnostics(Xs, ys, W, UNSEEN, COMMON)[0]
        r.update(beta=beta, dev=pread.dev_bits(qlm, Xf, yf, W), select=float(tok.mean()), retrieval_eligible=float(tok[RE].mean()),
                 tied_minus_this=e.contrast(tokT, tok), tied_minus_this_retrieval=sub_contrast(tokT, tok, RE))
        out[name] = r
        e.log(f"[TIEC] {arm} lam_t {lt:.0e} {name}: beta {beta:.3f}; dev {r['dev']:.4f} (tied {grid[best]['dev']:.4f}); select {r['select']:.4f}; "
              f"retrieval-eligible {r['retrieval_eligible']:.3f} (tied {grid[best]['retrieval_eligible']:.3f}); tied - this {r['tied_minus_this']['diff']:+.4f} "
              f"{[round(x, 4) for x in r['tied_minus_this']['ci95']]}, retrieval {r['tied_minus_this_retrieval']['diff']:+.4f} {[round(x, 4) for x in r['tied_minus_this_retrieval']['ci95']]}; complete {r['complete']}")
    e.log(f"[TIEC] {arm}: tied vs untied baseline on retrieval-eligible {out['tied_retrieval_vs_untied_baseline']}")
    res[arm] = out
    save()
