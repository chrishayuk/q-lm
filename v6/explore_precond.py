"""EXPLORATORY: preconditioned collapsed readout fits at 1k, d = 32 (U states), against the plain collapsed
fits of explore_pen.py's grid. Same objective; checks objective, KL, dev and the full gradient; wall clock.
Results: docs/tables/explore/precond-1k.json.
Prototype status: experiment harness; preconditioned collapsed readout fits; uses qlm-block::readout::linear."""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "explore-pen-1k", "--d", "32", "--rep", "1000", "--att", "1000", "--ro", "1000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import pread  # noqa: E402

qlm, e, DATA, states, NP, V = (G[k] for k in ("qlm", "e", "DATA", "states", "NP", "V"))
RES = "docs/tables/explore/precond-1k.json"
res = json.load(open(RES)) if os.path.exists(RES) else {"note": "EXPLORATORY"}
V1 = V + 1
p0 = np.zeros(NP)
Xr, Xf = states(DATA["ro"], p0), states(DATA["fit"], p0)
yr, yf = DATA["ro"]["y"], DATA["fit"]["y"]
VARIANTS = {"sqrtm": dict(center=False, scale=False, sqrtm=True), "center+scale": dict(center=True, scale=True, sqrtm=False),
            "all": dict(center=True, scale=True, sqrtm=True)}
for pair in ("1e-05,1e-03", "1e-05,1e-02", "1e-06,1e-03"):
    lw, lb = (float(x) for x in pair.split(","))
    ref_rec = json.load(open("docs/tables/explore/pen-1k.json"))["C_partial"].get(pair)
    Wref = np.load(f"runs/explore/pen-1k/C-{pair}-W.npy") if ref_rec else None
    for name, kw in VARIANTS.items():
        key = f"{pair} {name}"
        if key in res:
            continue
        W, _, r = pread.fit_pre(qlm, Xr, yr, V1, lw, lb, **kw)
        r["dev"] = pread.dev_bits(qlm, Xf, yf, W)
        if Wref is not None:
            r["vs_plain"] = {"plain_iterations": ref_rec["iterations"], "plain_seconds": ref_rec["seconds"], "plain_complete": ref_rec["complete"],
                             "objective_diff": r["objective"] - ref_rec["objective"], "dev_diff": r["dev"] - ref_rec["dev"],
                             "kl_dev_bits": pread.kl_bits(Xf, Wref, W), "wall_speedup": ref_rec["seconds"] / r["seconds"]}
        res[key] = r
        tmp = RES + ".tmp"
        json.dump(res, open(tmp, "w"), indent=1)
        os.replace(tmp, RES)
        e.log(f"[P] {key}: {r['iterations']} it, {r['seconds']:.1f}s, complete {r['complete']}, |g_full| {r['grad_max']:.1e}, dev {r['dev']:.5f}"
              + (f"; vs plain {r['vs_plain']['plain_iterations']} it {r['vs_plain']['plain_seconds']:.0f}s: objective diff {r['vs_plain']['objective_diff']:+.2e}, "
                 f"dev diff {r['vs_plain']['dev_diff']:+.1e}, KL {r['vs_plain']['kl_dev_bits']:.1e}, wall speedup {r['vs_plain']['wall_speedup']:.1f}x" if Wref is not None else ""))
