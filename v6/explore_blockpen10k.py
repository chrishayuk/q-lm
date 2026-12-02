"""EXPLORATORY overnight (10k, d = 32): the read-block penalty at 10k. Uses explore_tie10k.py's readout penalties
(lam_w, lam_b) and its BC attention (one round); refits BC's readout untied with lam_C = lam_w and lam_R in
{3 lam_w, 10 lam_w} (exact sqrt(m) collapsed fits), chosen on dev; reports against BC with the uniform penalty
and against U. Results: docs/tables/explore/blockpen-10k.json.
Prototype status: experiment harness; per-block readout penalties at 10k; uses qlm-block::readout::linear."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-10k", "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread, xdiag  # noqa: E402
qlm, e, DATA, states, V, D = (G[k] for k in ("qlm", "e", "DATA", "states", "V", "D"))
V1 = V + 1
T = json.load(open("docs/tables/explore/tie-10k.json"))
LW, LB = T["lam"]
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, 10000, ys)
p = np.load("runs/explore/t10-BC-p.npy")
X = {k: states(DATA[k], p) for k in ("ro", "fit", "sel")}
tokB, tokU = np.load("runs/explore/t10-BC.tok.npy"), np.load("runs/explore/t10-U.tok.npy")
RES = "docs/tables/explore/blockpen-10k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"lam": [LW, LB], "BC_uniform_penalty": T["BC"]}
for m in (3.0, 10.0):
    key = f"lam_R {m:g} x lam_w"
    if key in res:
        continue
    W, _, r = pread.fit_pre(qlm, X["ro"], yr, V1, np.r_[np.full(D, LW), np.full(D, m * LW)], LB, center=False, scale=False, sqrtm=True)
    tok = pread.diagnostics(X["sel"], ys, W, POPS["unseen"], POPS["common"])[0]
    np.save(f"runs/explore/bp10-BC-{m:g}.tok.npy", tok)
    res[key] = {"dev": pread.dev_bits(qlm, X["fit"], yf, W), "select": float(tok.mean()), "complete": r["complete"], "seconds": r["seconds"],
                "vs_BC_uniform_penalty": xdiag.report(e, tok, tokB, POPS, ys), "vs_U": xdiag.report(e, tok, tokU, POPS, ys)}
    json.dump(res, open(RES, "w"), indent=1)
    e.log(f"[BP10] {key}: dev {res[key]['dev']:.4f} (uniform penalty {T['BC']['dev']:.4f}); select {res[key]['select']:.4f}; vs BC uniform penalty: {xdiag.line(res[key]['vs_BC_uniform_penalty'])}; "
          f"vs U: {xdiag.line(res[key]['vs_U'])}; complete {r['complete']}; {r['seconds']:.0f}s")
