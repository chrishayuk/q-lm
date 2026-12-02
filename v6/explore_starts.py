"""EXPLORATORY: start independence of the penalised readout at 1k (lam_w, lam_b = the grid's dev-best), full
8,526-class objective, from three compatible starts: the early-stopped U readout (from W = 0), small random
weights N(0, 0.01^2), and the converged solution plus a perturbation of 0.5 x its weights' standard deviation
(seed 2). Each is compared with the full fit from W = 0 (explore_pen.py item D). docs/tables/explore/starts-1k.json.
Prototype status: experiment harness; start independence of the penalised readout; uses qlm-block::readout::linear."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread  # noqa: E402
qlm, e, DATA, states, NP, V = (G[k] for k in ("qlm", "e", "DATA", "states", "NP", "V"))
V1 = V + 1
X, Xf, Xs = (states(DATA[k], np.zeros(NP)) for k in ("ro", "fit", "sel"))
y, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
R = json.load(open("docs/tables/explore/pen-1k.json"))
LW, LB = (float(x) for x in R["C_grid"]["best"].split(","))
Wz = np.load("runs/explore/pen-1k/D-zero-W.npy")
fz = R["D_start_independence"]["zero"]
rng = np.random.default_rng(2)
starts = {"early-stopped U": np.load("runs/explore/pen-1k/ES-U-zero-W.npy"),
          "small random": 0.01 * np.random.default_rng(1).standard_normal(Wz.shape),
          "converged + perturbation": Wz + 0.5 * Wz.std() * rng.standard_normal(Wz.shape)}
out = {"lam": [LW, LB], "reference": {"objective": fz["objective"], "dev": fz["dev"], "select": fz["select"]}}
for name, W0 in starts.items():
    W, r = pread.fit(qlm, X, y, W0, LW, LB)
    r["dev"], r["select"] = pread.dev_bits(qlm, Xf, yf, W), pread.dev_bits(qlm, Xs, ys, W)
    r["compare"] = {"objective_rel_diff": abs(r["objective"] - fz["objective"]) / fz["objective"], "dev_diff": abs(r["dev"] - fz["dev"]),
                    "select_diff": abs(r["select"] - fz["select"]), "kl_dev_bits": pread.kl_bits(Xf, Wz, W),
                    "param_rel_max_diff": float(np.abs(W - Wz).max() / np.abs(Wz).max())}
    r["start_dev"] = pread.dev_bits(qlm, Xf, yf, W0)
    out[name] = r
    e.log(f"[S] {name}: start dev {r['start_dev']:.3f}; {r['iterations']} it; complete {r['complete']}; {r['seconds']:.0f}s; {r['compare']}")
    json.dump(out, open("docs/tables/explore/starts-1k.json", "w"), indent=1)
