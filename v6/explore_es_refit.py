"""EXPLORATORY: the uniform repeated-refit control for the EARLY-STOPPED rule at 1k. U's readout (from W = 0)
is refitted 3 more times, each from the previous W, attention uniform, exactly as BC's rounds refit it.
If select falls, part of early-stopped BC - U is extra readout optimisation. docs/tables/explore/es-refit-1k.json.
Prototype status: experiment harness; repeated-refit control for the early-stopped rule; uses qlm-block::readout::linear."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread  # noqa: E402
qlm, e, DATA, states, NP = (G[k] for k in ("qlm", "e", "DATA", "states", "NP"))
X, Xf, Xs = (states(DATA[k], np.zeros(NP)) for k in ("ro", "fit", "sel"))
y, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
W = np.load("runs/explore/pen-1k/ES-U-zero-W.npy")
out = {"start": {"dev": pread.dev_bits(qlm, Xf, yf, W), "select": pread.dev_bits(qlm, Xs, ys, W)}, "refits": []}
for k in range(3):
    W, r = e.fit_linear(X, y, Xf, yf, W, f"ES U refit {k + 1}", maxiter=1000)
    out["refits"].append({"dev": r["dev_fit_bits"], "select": pread.dev_bits(qlm, Xs, ys, W), "best_iter": r["best_iter"], "stop": r["stop"]})
    e.log(f"[R] ES U refit {k + 1}: {out['refits'][-1]}")
json.dump(out, open("docs/tables/explore/es-refit-1k.json", "w"), indent=1)
