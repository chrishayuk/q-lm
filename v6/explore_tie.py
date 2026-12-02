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
Prototype status: mechanism prototype; soft read-channel tying: W_R penalised towards beta E^T, full vocabulary ->
qlm-block::readout::linear (linear_grouped_tied_nll_grad); parity: its full-vocabulary fits are the reference values of
v6/check_tied_grouped.py."""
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
RES = "docs/tables/explore/tie-1k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": "EXPLORATORY"}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
counts = np.bincount([w for s in e.train[:1000] for w in s], minlength=V1)
UNSEEN, COMMON = counts == 0, counts > 0


def fit_tied(X, W0, lt):
    shape = W0.shape
    nW = W0.size

    def fg(th):
        W = th[:nW].reshape(shape)
        beta = th[nW]
        f, g = qlm.linear_nll_grad(X, yr, np.ascontiguousarray(W))
        g = np.array(g)
        WC, R, b = W[:D], W[D:2 * D] - beta * ET, W[-1]
        f += 0.5 * LW * float((WC ** 2).sum()) + 0.5 * lt * float((R ** 2).sum()) + 0.5 * LB * float((b ** 2).sum())
        g[:D] += LW * WC
        g[D:2 * D] += lt * R
        g[-1] += LB * b
        gb = -lt * float((R * ET).sum())
        return f, np.concatenate([g.ravel(), [gb]])

    t0 = time.time()
    r = minimize(fg, np.concatenate([W0.ravel(), [0.0]]), jac=True, method="L-BFGS-B",
                 options={"maxiter": 3000, "maxcor": 20, "gtol": 1e-7, "ftol": 1e-14, "maxfun": 6000})
    f, g = fg(r.x)
    gmax = float(np.abs(g).max())
    return np.ascontiguousarray(r.x[:nW].reshape(shape)), float(r.x[nW]), {
        "objective": float(f), "grad_max": gmax, "iterations": int(r.nit), "stop": str(r.message),
        "complete": "CONVERGENCE" in str(r.message) and gmax <= 1e-5, "seconds": time.time() - t0}


ARMS = {"U": (np.zeros(NP), "runs/explore/attreg-U-W.npy"),
        "BC": (np.load("runs/explore/attreg-BC-1e-02-1e-03-r1-p.npy"), "runs/explore/attreg-BC-1e-02-1e-03-r1-W.npy")}
for arm, (p, wpath) in ARMS.items():
    X, Xf, Xs = (states(DATA[k], p) for k in ("ro", "fit", "sel"))
    W0 = np.load(wpath)
    tok0, d0 = pread.diagnostics(Xs, ys, W0, UNSEEN, COMMON)
    base = {"dev": pread.dev_bits(qlm, Xf, yf, W0), "select": d0["bits"], "retrieval_eligible": float(tok0[e.groups["retrieval-eligible"]].mean())}
    res.setdefault(arm, {"untied": base})
    e.log(f"[TIE] {arm} untied: {base}")
    for lt in (1e-5, 3e-5, 1e-4):  # overnight: 1e-3 already clearly worse overall (+0.105); 1e-2 skipped
        key = f"lam_t {lt:.0e}"
        if key in res[arm]:
            continue
        W, beta, r = fit_tied(X, W0, lt)
        tok, d = pread.diagnostics(Xs, ys, W, UNSEEN, COMMON)
        r.update(beta=beta, dev=pread.dev_bits(qlm, Xf, yf, W), select=d, retrieval_eligible=float(tok[e.groups["retrieval-eligible"]].mean()),
                 minus_untied=e.contrast(tok, tok0))
        res[arm][key] = r
        save()
        e.log(f"[TIE] {arm} {key}: beta {beta:.3f}; dev {r['dev']:.4f} (untied {base['dev']:.4f}); select {d['bits']:.4f}; retrieval-eligible {r['retrieval_eligible']:.3f} "
              f"(untied {base['retrieval_eligible']:.3f}); - untied {r['minus_untied']['diff']:+.4f} [{r['minus_untied']['ci95'][0]:+.4f}, {r['minus_untied']['ci95'][1]:+.4f}]; "
              f"{r['iterations']} it; complete {r['complete']}; {r['seconds']:.0f}s")
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
