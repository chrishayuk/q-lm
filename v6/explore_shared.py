"""EXPLORATORY overnight (1k, d = 32): SHARED representation corrections instead of per-word offsets.
Per-word offsets (REPRESENTATION-LEARN-001) memorise. Here one map shared by every word is learned:
    corrected(e) = e + A relu(P e),  P fixed random (64 x 32, seed 7, rows unit-norm), A learned (32 x 64)
relu(P e) is a fixed nonlinear feature of the word, so the correction is not a linear map of e and is not
absorbed by the readout; A is shared, so every occurrence of every word informs it.
  SV  values corrected (what attention reads)        SI  current-word input corrected
Attention fixed: U (uniform) and the cooperative BC (round 1, learned against the block-penalised readout).
Readout: the block penalty (lam_C 1e-5, lam_R 3e-5, lam_b 1e-5; exact sqrt(m) collapsed fit). A is learned by
local credit with the readout frozen (L2 lam_A, L-BFGS-B to convergence), alternating with the readout, 3
rounds; chosen on dev including round 0 (A = 0, the reference). lam_A in {1e-2, 1e-3}.
Results: docs/tables/explore/shared-1k.json.
Prototype status: mechanism prototype; shared ReLU corrections e + A relu(P e) (excluded by AGENTS.md: a shallow
neural network) -> not ported; parity: none."""
import json, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread, xdiag  # noqa: E402

qlm, e, DATA, NP, V, D, EMB0, attend, split = (G[k] for k in ("qlm", "e", "DATA", "NP", "V", "D", "EMB", "attend", "split"))
V1 = V + 1
K = 64
P = np.random.default_rng(7).standard_normal((K, D))
P /= np.linalg.norm(P, axis=1, keepdims=True)
PHI = np.maximum(EMB0 @ P.T, 0.0)  # rows x K, fixed features of every word
LWV = np.r_[np.full(D, 1e-5), np.full(D, 3e-5)]
LB = 1e-5
RES = "docs/tables/explore/shared-1k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": "EXPLORATORY overnight 2026-12-01"}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, 1000, ys)
tokU = np.load("runs/explore/attreg-U.tok.npy")


def pieces(d_, p):
    al, r = attend(d_, *split(p))
    phiread = np.stack([np.bincount(d_["pos"], al * PHI[d_["k"]][:, c], minlength=d_["n"]) for c in range(K)], 1) if len(al) else np.zeros((d_["n"], K))
    return EMB0[d_["cur"]], r, PHI[d_["cur"]], phiread


def X_of(kind, pc, A):
    ec, r, phic, phir = pc
    if kind == "SV":
        return np.ascontiguousarray(np.hstack([ec, r + phir @ A.T]))
    return np.ascontiguousarray(np.hstack([ec + phic @ A.T, r]))


def readout(X, Wc):
    return pread.fit_pre(qlm, X, yr, V1, LWV, LB, center=False, scale=False, sqrtm=True, W0c=Wc)


def run(att, p, kind, lam):
    key = f"{att} {kind} lam_A {lam:.0e}"
    if key in res:
        return
    t0 = time.time()
    PC = {k: pieces(DATA[k], p) for k in ("ro", "fit", "sel")}
    A = np.zeros((D, K))
    W, Wc, _ = readout(X_of(kind, PC["ro"], A), None)
    dev0 = pread.dev_bits(qlm, X_of(kind, PC["fit"], A), yf, W)
    tok0 = pread.diagnostics(X_of(kind, PC["sel"], A), ys, W, POPS["unseen"], POPS["common"])[0]
    ec, r, phic, phir = PC["ro"]
    feat = phir if kind == "SV" else phic
    cols = (D, 2 * D) if kind == "SV" else (0, D)
    rounds = []
    for rd in (1, 2, 3):
        def fg(x):
            Am = x.reshape(D, K)
            X = X_of(kind, PC["ro"], Am)
            f, gx = qlm.linear_nll_grad_input(X, yr, W, *cols)
            gA = np.asarray(gx).T @ feat  # D x K (credit already mean-scaled)
            return f + 0.5 * lam * float(x @ x), gA.ravel() + lam * x
        o = minimize(fg, A.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 300, "gtol": 1e-7})
        A = o.x.reshape(D, K)
        W, Wc, rb = readout(X_of(kind, PC["ro"], A), Wc)
        dev = pread.dev_bits(qlm, X_of(kind, PC["fit"], A), yf, W)
        rounds.append({"dev": dev, "step_converged": "CONVERGENCE" in str(o.message), "readout_complete": rb["complete"], "norm_A": float(np.linalg.norm(A))})
        np.save(f"runs/explore/sh-{att}-{kind}-{lam:.0e}-r{rd}-A.npy", A)
    ok = [i for i in range(3) if all(x["step_converged"] and x["readout_complete"] for x in rounds[:i + 1])]
    best = min(ok, key=lambda i: rounds[i]["dev"]) if ok else None
    if best is None or dev0 <= rounds[best]["dev"]:
        res[key] = {"chosen_round": 0, "dev_round0": dev0, "rounds": rounds, "seconds": time.time() - t0}
        save()
        e.log(f"[SH] {key}: round 0 (A = 0) chosen on dev ({dev0:.4f}); per round {[round(x['dev'], 4) for x in rounds]}")
        return
    A = np.load(f"runs/explore/sh-{att}-{kind}-{lam:.0e}-r{best + 1}-A.npy")
    W, _, _ = readout(X_of(kind, PC["ro"], A), None)
    tok = pread.diagnostics(X_of(kind, PC["sel"], A), ys, W, POPS["unseen"], POPS["common"])[0]
    np.save(f"runs/explore/sh-{att}-{kind}-{lam:.0e}.tok.npy", tok)
    out = {"chosen_round": best + 1, "dev": rounds[best]["dev"], "dev_round0": dev0, "select": float(tok.mean()), "select_round0": float(tok0.mean()), "rounds": rounds,
           "vs_round0": xdiag.report(e, tok, tok0, POPS, ys), "vs_U": xdiag.report(e, tok, tokU, POPS, ys), "seconds": time.time() - t0}
    res[key] = out
    save()
    e.log(f"[SH] {key}: dev {out['dev']:.4f} (A = 0: {dev0:.4f}; round {best + 1}); select {out['select']:.4f} (A = 0: {out['select_round0']:.4f}); "
          f"vs A = 0: {xdiag.line(out['vs_round0'])}; |A| {rounds[best]['norm_A']:.2f}; {out['seconds']:.0f}s")


ATT = {"U": np.zeros(NP), "BCcoop": np.load("runs/explore/coop-3e-05-r1-p.npy")}
for att in ("BCcoop", "U"):
    for kind in ("SV", "SI"):
        for lam in (1e-2, 1e-3):
            run(att, ATT[att], kind, lam)
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
e.log("[SH] done")
