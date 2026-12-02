"""Parity of the native grouped objective (dev build) with the Python sqrt(m) fit at 1k, U states.
Usage: PYTHONPATH=v6:<dev pyrepr> python3 v6/check_native_grouped.py. Writes docs/tables/explore/native-grouped-1k.json.
Prototype status: experiment harness; parity check: native grouped objective against pread.py's Python fit; uses
qlm-block::readout::linear."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread  # noqa: E402
qlm, DATA, states, NP, V = (G[k] for k in ("qlm", "DATA", "states", "NP", "V"))
V1 = V + 1
X, Xf = states(DATA["ro"], np.zeros(NP)), states(DATA["fit"], np.zeros(NP))
y, yf = DATA["ro"]["y"], DATA["fit"]["y"]
out = {"engine_module": qlm.__file__}
# one-evaluation parity at a random point, against the Python fit_pre objective
lw, lb = 1e-5, 1e-3
Wn, Tn, rn = pread.fit_native(qlm, X, y, V1, lw, lb)
Wp, Tp, rp = pread.fit_pre(qlm, X, y, V1, lw, lb, center=False, scale=False, sqrtm=True)
out["fit"] = {"native": rn, "python": rp, "objective_rel_diff": abs(rn["objective"] - rp["objective"]) / rp["objective"],
              "kl_dev_bits": pread.kl_bits(Xf, Wp, Wn), "dev_native": pread.dev_bits(qlm, Xf, yf, Wn), "dev_python": pread.dev_bits(qlm, Xf, yf, Wp),
              "same_iterations": rn["iterations"] == rp["iterations"], "param_max_diff": float(np.abs(Wn - Wp).max())}
print(json.dumps({k: v for k, v in out["fit"].items() if k not in ("native", "python")}), rn["iterations"], rp["iterations"], f"{rn['seconds']:.1f}s vs {rp['seconds']:.1f}s")
json.dump(out, open("docs/tables/explore/native-grouped-1k.json", "w"), indent=1)
