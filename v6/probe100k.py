"""TIMING PROBE ONLY (2026-12-01, advisor item 5): cost of one penalised-readout objective+gradient evaluation
at 100k, d = 64, uniform attention (U's states), for the 15k readout rows (the matched historical fitting
set) and the full 100k rows. Exact sqrt(m) collapsed kernel (qlm.linear_grouped_nll_grad_l2, rescale on) at
lam = 1e-6 from theta = 0. Chooses nothing; no dev or select bits are computed.
    python3 v6/probe100k.py RO      (RO = 15000 or 100000)
Output appended to docs/tables/probe100k.json.
Prototype status: analysis or report; timing probe of the readout objective at 100k; uses qlm-block::readout::linear."""
import json, os, resource, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RO = int(sys.argv[1])
sys.argv = ["lcurve.py", "--tag", f"probe100k-ro{RO}", "--d", "64", "--rep", "100000", "--att", "15000", "--ro", str(RO), "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
t0 = time.time()
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
qlm, DATA, states, NP, V = (G[k] for k in ("qlm", "DATA", "states", "NP", "V"))
V1 = V + 1
t1 = time.time()
X = states(DATA["ro"], np.zeros(NP))
y = np.asarray(DATA["ro"]["y"], dtype=np.int64)
t2 = time.time()
seen = np.bincount(y, minlength=V1) > 0
S = np.flatnonzero(seen)
m = V1 - len(S)
remap = np.full(V1, -1)
remap[S] = np.arange(len(S))
yc = remap[y]
Vc = len(S) + (1 if m else 0)
mult = np.ones(Vc)
mult[-1] = m
theta = np.zeros((X.shape[1] + 1, Vc))
ts = []
for _ in range(3):
    a = time.time()
    f, g = qlm.linear_grouped_nll_grad_l2(X, yc, theta, mult, 1e-6, 1e-6, True)
    ts.append(time.time() - a)
rec = {"ro_sentences": RO, "positions": int(X.shape[0]), "features": int(X.shape[1]), "seen_classes": int(len(S)), "unseen_merged": int(m), "collapsed_classes": Vc,
       "eval_seconds": ts, "load_seconds": t1 - t0, "states_seconds": t2 - t1, "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
       "threads": os.cpu_count(), "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
print(json.dumps(rec))
P = "docs/tables/probe100k.json"
allr = json.load(open(P)) if os.path.exists(P) else []
allr.append(rec)
json.dump(allr, open(P, "w"), indent=1)
