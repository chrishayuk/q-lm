"""EXPLORATORY overnight (1k, d = 32): how retrieved information enters the state. Attention is held fixed (U:
uniform; BC: the 1k regularised diagnostic's BC, lam_M 1e-2, lam_q 1e-3, round 1); the readout is the exact
penalised rule (lam_w = lam_b = 1e-5, sqrt(m) collapsed fit), refitted for every variant, so every contrast is
refit-matched. Mathematical status of each variant:

  N0  [e(cur); read]                               baseline
  N1  [e(cur); read / |read|]                      normalised read: position-dependent scale, not absorbable
  N2  [e(cur); read; |read|]                       read norm as an extra feature (the readout chooses its use)
  --  scalar read gate g * read                    NOT RUN: absorbed by the readout's read block
  G1  [e(cur); g(q) read], g = 1 + tanh(w.e(cur) + c)       query-dependent gate (multiplicative; w, c learned)
  G2  [e(cur); g(z) read], z = [e(cur); H(alpha); max alpha; log(1 + n); 1]   context-dependent gate

Gates start at g = 1 (exactly N0) and are learned by local credit (the readout's credit to the read, times the
read) with the readout frozen, L2 1e-3, L-BFGS-B to convergence; alternating with the readout, 3 rounds,
round chosen on dev 0-999 among admissible chains. Reports: overall, retrieval-eligible, not-eligible, novel
bigrams, common set, each against N0 under the same attention, with story-bootstrap intervals.

FINDING (overnight): G1 and G2 learned a mean gate of about 1.48 and overfit. A gate that scales the whole read
lets the readout use a smaller W_R for the same effect, so it sidesteps the readout's L2 penalty. G1n / G2n
remove that route: g = exp(a) / mean over TRAINING positions of exp(a) (mean exactly 1 on training; the training
constant is reused on dev and select), so only the selection BETWEEN positions is learned. Their selection
includes round 0 (no gate, = N0).
Results: docs/tables/explore/integrate-1k.json.
Prototype status: mechanism prototype; read integration: normalised read, read norm, learned tanh gates G1/G2
(archived negative result) -> not ported; parity: none."""
import json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread, xdiag  # noqa: E402

qlm, e, DATA, NP, V, D, EMB, attend, split = (G[k] for k in ("qlm", "e", "DATA", "NP", "V", "D", "EMB", "attend", "split"))
V1 = V + 1
LW, LB, LG = 1e-5, 1e-5, 1e-3
RES = "docs/tables/explore/integrate-1k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": "EXPLORATORY overnight 2026-12-01"}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, 1000, ys)


def parts(d_, p):
    al, r = attend(d_, *split(p))
    n = d_["n"]
    nc = np.bincount(d_["pos"], minlength=n).astype(float)
    H = -np.bincount(d_["pos"], al * np.log(np.maximum(al, 1e-300)), minlength=n)
    mx = np.zeros(n)
    if len(al):
        mx[d_["segpos"]] = np.maximum.reduceat(al, d_["starts"])
    ec = EMB[d_["cur"]]
    z = np.hstack([ec, H[:, None], mx[:, None], np.log1p(nc)[:, None], np.ones((n, 1))])
    return ec, r, z


def X_of(kind, ec, r, z, th=None):
    if kind == "N0":
        return np.ascontiguousarray(np.hstack([ec, r]))
    nr = np.linalg.norm(r, axis=1, keepdims=True)
    if kind == "N1":
        return np.ascontiguousarray(np.hstack([ec, r / np.maximum(nr, 1e-12)]))
    if kind == "N2":
        return np.ascontiguousarray(np.hstack([ec, r, nr]))
    g = gate(kind, ec, z, th)[0]
    return np.ascontiguousarray(np.hstack([ec, g[:, None] * r]))


NORM = {}  # kind -> the training mean of exp(a) for the normalised gates


def gate(kind, ec, z, th):
    F = np.hstack([ec, np.ones((len(ec), 1))]) if kind in ("G1", "G1n") else z
    if kind in ("G1n", "G2n"):
        a = F @ th
        return np.exp(a) / NORM.get(kind, 1.0), F, None
    t = np.tanh(F @ th)
    return 1.0 + t, F, 1.0 - t * t


def nth(kind):
    return D + 1 if kind in ("G1", "G1n") else D + 4


def readout(X, Wc):
    W, Wc, r = pread.fit_pre(qlm, X, yr, V1, LW, LB, center=False, scale=False, sqrtm=True, W0c=Wc)
    return W, Wc, r


def run(att_name, p, kind):
    key = f"{att_name} {kind}"
    if key in res:
        return
    t0 = time.time()
    P = {k: parts(DATA[k], p) for k in ("ro", "fit", "sel")}
    if kind in ("N0", "N1", "N2"):
        W, _, rb = readout(X_of(kind, *P["ro"]), None)
        dev = pread.dev_bits(qlm, X_of(kind, *P["fit"]), yf, W)
        tok = pread.diagnostics(X_of(kind, *P["sel"]), ys, W, POPS["unseen"], POPS["common"])[0]
        out = {"dev": dev, "select": float(tok.mean()), "readout_complete": rb["complete"], "admissible": rb["complete"]}
    else:
        th = np.zeros(nth(kind))
        W, Wc, _ = readout(X_of(kind, *P["ro"], th), None)
        ec, r, z = P["ro"]
        rounds = []
        normed = kind in ("G1n", "G2n")
        F0 = np.hstack([ec, np.ones((len(ec), 1))]) if kind in ("G1", "G1n") else z
        for rd in (1, 2, 3):
            def fg(x):
                if normed:
                    ea = np.exp(F0 @ x)
                    pr = ea / ea.sum()
                    g = len(ea) * pr  # mean exactly 1 over training positions
                    X = np.ascontiguousarray(np.hstack([ec, g[:, None] * r]))
                    f, gx = qlm.linear_nll_grad_input(X, yr, W, D, 2 * D)
                    c = (np.asarray(gx) * r).sum(1)  # d f / d g_i (mean-scaled)
                    da = c * g - pr * float((c * g).sum())  # through the normalisation
                    return f + 0.5 * LG * float(x @ x), F0.T @ da + LG * x
                g, F, dg = gate(kind, ec, z, x)
                X = np.ascontiguousarray(np.hstack([ec, g[:, None] * r]))
                f, gx = qlm.linear_nll_grad_input(X, yr, W, D, 2 * D)
                dgate = (np.asarray(gx) * r).sum(1) * dg  # mean-scaled credit to the gate's pre-activation
                return f + 0.5 * LG * float(x @ x), F.T @ dgate + LG * x
            o = minimize(fg, th, jac=True, method="L-BFGS-B", options={"maxiter": 300, "gtol": 1e-7})
            th = o.x
            if normed:
                NORM[kind] = float(np.exp(F0 @ th).mean())
            W, Wc, rb = readout(X_of(kind, *P["ro"], th), Wc)
            dev = pread.dev_bits(qlm, X_of(kind, *P["fit"], th), yf, W)
            gsel = gate(kind, P["sel"][0], P["sel"][2], th)[0]
            rounds.append({"dev": dev, "step_converged": "CONVERGENCE" in str(o.message), "readout_complete": rb["complete"], "theta": th.tolist(),
                           "gate_sel_mean": float(gsel.mean()), "gate_sel_sd": float(gsel.std())})
        ok = [i for i in range(3) if all(x["step_converged"] and x["readout_complete"] for x in rounds[:i + 1])]
        if not ok:
            res[key] = {"admissible": False, "rounds": rounds}
            save()
            e.log(f"[INT] {key}: NO ADMISSIBLE ROUND")
            return
        ch = min(ok, key=lambda i: rounds[i]["dev"])
        if normed:
            n0 = json.load(open(RES)).get(f"{att_name} N0", {}).get("dev")
            if n0 is not None and n0 <= rounds[ch]["dev"]:
                res[key] = {"admissible": True, "chosen_round": 0, "note": "round 0 (no gate) has the best dev", "rounds": rounds, "dev_N0": n0}
                save()
                e.log(f"[INT] {key}: round 0 (no gate) chosen on dev ({n0:.4f} <= {rounds[ch]['dev']:.4f}); per round {[round(x['dev'], 4) for x in rounds]}")
                return
        th = np.array(rounds[ch]["theta"])
        if normed:
            NORM[kind] = float(np.exp(F0 @ th).mean())
        # refit the chosen round's readout deterministically from the chosen gate (exact, start-independent)
        W, _, rb = readout(X_of(kind, *P["ro"], th), None)
        tok = pread.diagnostics(X_of(kind, *P["sel"], th), ys, W, POPS["unseen"], POPS["common"])[0]
        out = {"dev": rounds[ch]["dev"], "select": float(tok.mean()), "chosen_round": ch + 1, "rounds": rounds, "admissible": True}
    np.save(f"runs/explore/int-{att_name}-{kind}.tok.npy", tok)
    ref = np.load(f"runs/explore/int-{att_name}-N0.tok.npy") if kind != "N0" else tok
    out["vs_N0"] = xdiag.report(e, tok, ref, POPS, ys)
    out["train_bits"] = None
    out["seconds"] = time.time() - t0
    res[key] = out
    save()
    e.log(f"[INT] {key}: dev {out['dev']:.4f}; select {out['select']:.4f}; vs N0: {xdiag.line(out['vs_N0'])}; {out['seconds']:.0f}s"
          + (f"; gate mean {out['rounds'][out['chosen_round'] - 1]['gate_sel_mean']:.3f} sd {out['rounds'][out['chosen_round'] - 1]['gate_sel_sd']:.3f} (round {out['chosen_round']})" if "rounds" in out else ""))


ATT = {"U": np.zeros(NP), "BC": np.load("runs/explore/attreg-BC-1e-02-1e-03-r1-p.npy")}
for att_name in ("U", "BC"):
    for kind in ("N0", "N1", "N2", "G1", "G2", "G1n", "G2n"):
        run(att_name, ATT[att_name], kind)
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
e.log("[INT] done")
