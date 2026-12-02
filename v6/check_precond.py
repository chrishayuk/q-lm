"""CHECK (2026-12-01): pread.fit_grouped_native(precond="row") (the peer session's per-row scaling, qlm PR #9)
reaches the same optimum as the unscaled fit. Cold from zero, both arms, on the 1k U (untied, uniform penalty),
the 1k cooperative BC tied readout and, with a warm-start round trip, the 10k penalised BC (untied). Reports
objective, max |W| difference relative to max |W|, iterations and seconds. Results: docs/tables/precond-check.json.
Usage: python3 v6/check_precond.py 1k|10k
Prototype status: experiment harness; check: row-preconditioned native fit reaches the same optimum; uses
qlm-block::fit::attention, qlm-block::readout::linear."""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = sys.argv[1]
N = {"1k": 1000, "10k": 10000}[CELL]
sys.argv = ["lcurve.py", "--tag", f"precond-check-{CELL}", "--d", "32", "--rep", str(N), "--att", str(N), "--ro", str(N), "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import native, pread  # noqa: E402

man = native.install(G, splits=("att", "ro"))
qlm, e, DATA, NP, V, D, EMB0 = (G[k] for k in ("qlm", "e", "DATA", "NP", "V", "D", "EMB"))
V1 = V + 1
yr = DATA["ro"]["y"]
PRIOR = np.ascontiguousarray(np.vstack([np.zeros((D, V1)), EMB0[:V1].T]))
lr = lambda c, r: np.r_[np.full(D, c), np.full(D, r)]
MODELS = {"1k": [("U pen", np.zeros(NP), lr(1e-5, 1e-5), 1e-5, None),
                 ("BC coop tied", "coop-3e-05-r1-p", lr(1e-5, 3e-5), 1e-5, PRIOR)],
          "10k": [("BC pen (t10-BC)", "t10-BC-p", lr(1e-6, 1e-6), 1e-5, None)]}
P = "docs/tables/precond-check.json"
out = json.load(open(P)) if os.path.exists(P) else {}
cell = out[CELL] = {"backend": man.get("readout"), "models": {}}
for name, p, LR, LB, prior in MODELS[CELL]:
    p = p if isinstance(p, np.ndarray) else np.load(f"runs/explore/{p}.npy")
    X = G["states"](DATA["ro"], p)
    rs = {}
    for arm in (None, "row"):
        W, beta, th, rec = pread.fit_grouped_native(qlm, X, yr, V1, LR, LB, prior=prior, beta_free=prior is not None, precond=arm)
        rs[arm or "none"] = (W, th, rec)
        e.log(f"[precond {CELL}] {name} {arm or 'none'}: objective {rec['objective']:.12f}; |g| {rec['grad_max']:.1e}; beta {rec['beta']:.5f}; "
              f"{rec['iterations']} it; {rec['seconds']:.0f}s; complete {rec['complete']}")
    (W0, th0, r0), (W1, th1, r1) = rs["none"], rs["row"]
    # a warm-start round trip: the scaled fit restarted from its own (unscaled-coordinate) theta stops at once
    _, _, _, rw = pread.fit_grouped_native(qlm, X, yr, V1, LR, LB, prior=prior, beta_free=prior is not None, W0c=th1, precond="row")
    cell["models"][name] = {"none": r0, "row": r1, "objective_diff": r1["objective"] - r0["objective"],
                            "objective_rel_diff": (r1["objective"] - r0["objective"]) / abs(r0["objective"]),  # LEARNING-CURVE-001 7.6.1: relative
                            "W_max_rel_diff": float(np.abs(W1 - W0).max() / np.abs(W0).max()),
                            "iterations_ratio": r1["iterations"] / max(r0["iterations"], 1), "warm_roundtrip_iterations": rw["iterations"]}
    e.log(f"[precond {CELL}] {name}: objective diff {cell['models'][name]['objective_diff']:+.2e}; W rel diff {cell['models'][name]['W_max_rel_diff']:.1e}; "
          f"iterations {r1['iterations']}/{r0['iterations']}; warm round trip {rw['iterations']} it")
    json.dump(out, open(P, "w"), indent=1)
