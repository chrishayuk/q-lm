"""EXPLORATORY overnight (1k, d = 32): separate penalties for the readout's two input blocks.
The tying controls showed BC's overall gain at lam_t = 3e-5 came from penalising the read block W_R more than
the current-word block W_C, not from the tie. Here, untied and exact (sqrt(m) collapsed fit; the penalty is
uniform across classes, so unseen classes stay interchangeable): lam_C (rows of e(cur)) in {3e-6, 1e-5},
lam_R (rows of the read) in {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}, lam_b 1e-5; U and BC (the 1k regularised BC,
attention fixed). Chosen on dev 0-999 per arm. Reports against the uniform-penalty readout (1e-5 everywhere) of
the same arm, with subgroup intervals. Results: docs/tables/explore/blockpen-1k.json.
Prototype status: experiment harness; per-block readout penalties (lam_rows in qlm-block::readout::linear); uses
qlm-block::readout::linear."""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread, xdiag  # noqa: E402

qlm, e, DATA, states, NP, V, D = (G[k] for k in ("qlm", "e", "DATA", "states", "NP", "V", "D"))
V1 = V + 1
RES = "docs/tables/explore/blockpen-1k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": "EXPLORATORY overnight 2026-12-01"}
save = lambda: (json.dump(res, open(RES + ".tmp", "w"), indent=1), os.replace(RES + ".tmp", RES))
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, 1000, ys)
ATT = {"U": np.zeros(NP), "BC": np.load("runs/explore/attreg-BC-1e-02-1e-03-r1-p.npy")}
for arm, p in ATT.items():
    X = {k: states(DATA[k], p) for k in ("ro", "fit", "sel")}
    ref = np.load(f"runs/explore/int-{arm}-N0.tok.npy")
    res.setdefault(arm, {})
    Wc = None
    for lc in (1e-5, 3e-6):
        for lr in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3):
            key = f"lam_C {lc:.0e} lam_R {lr:.0e}"
            if key in res[arm]:
                continue
            lw = np.r_[np.full(D, lc), np.full(D, lr)]
            W, Wc, r = pread.fit_pre(qlm, X["ro"], yr, V1, lw, 1e-5, center=False, scale=False, sqrtm=True, W0c=Wc)
            tok = pread.diagnostics(X["sel"], ys, W, POPS["unseen"], POPS["common"])[0]
            out = {"dev": pread.dev_bits(qlm, X["fit"], yf, W), "select": float(tok.mean()), "complete": r["complete"], "iterations": r["iterations"],
                   "seconds": r["seconds"], "vs_uniform_penalty": xdiag.report(e, tok, ref, POPS, ys)}
            np.save(f"runs/explore/bp-{arm}-{lc:.0e}-{lr:.0e}.tok.npy", tok)
            res[arm][key] = out
            save()
            e.log(f"[BP] {arm} {key}: dev {out['dev']:.4f}; select {out['select']:.4f}; vs uniform penalty: {xdiag.line(out['vs_uniform_penalty'])}; "
                  f"{r['iterations']} it; complete {r['complete']}; {r['seconds']:.0f}s")
    ok = {k: v for k, v in res[arm].items() if isinstance(v, dict) and v.get("complete")}
    best = min(ok, key=lambda k: ok[k]["dev"])
    res[arm]["chosen"] = best
    save()
    e.log(f"[BP] {arm} chosen on dev: {best}: dev {ok[best]['dev']:.4f}; select {ok[best]['select']:.4f}; vs uniform penalty: {xdiag.line(ok[best]['vs_uniform_penalty'])}")
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
e.log("[BP] done")
