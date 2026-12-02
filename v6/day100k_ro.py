"""EXPLORATORY (daytime programme 2026-12-01, workstream 3: fitting exposure).
day100k's BCh (the historical round-3 BC attention, runs/attnscale/100k/BC-100k-round3-params.npy) with its
penalised readout fitted on MORE sentences: N_ro 40k instead of 15k, at the same penalties (lam_w 1e-6, lam_b 1e-5,
chosen on dev at 15k; not re-chosen at 40k). Attention, representations (d 64, N_rep 100k) and penalties are
unchanged, so BCh40 - BCh (15k) is the contribution of readout fitting exposure at fixed attention and penalty.
40k matches BLOCK-PARITY-001's F3 40k readout reference. Warm start: BCh's full W collapsed to the 40k seen set
(the optimum is unique; the start only saves time). If the day deadline arrives first, the last iterate is kept
and reported INCOMPLETE (descriptive only).
Results: docs/tables/day100k-ro40k.json; arrays runs/day100k/BCh40-*.
Prototype status: experiment harness; 100k readout fitted on more sentences; uses qlm-block::fit::attention,
qlm-block::readout::linear."""
import json, os, resource, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NRO = 40000
DEADLINE = float(open("runs/explore/day-deadline.txt").read())
sys.argv = ["lcurve.py", "--tag", "day100k-ro40k", "--d", "64", "--rep", "100000", "--att", "15000", "--ro", str(NRO), "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import native, pread, xdiag  # noqa: E402

MAN = native.install(G, splits=("ro", "fit", "sel"))
qlm, e, DATA, states, V = (G[k] for k in ("qlm", "e", "DATA", "states", "V"))
V1 = V + 1
yr, yf, ys = DATA["ro"]["y"], DATA["fit"]["y"], DATA["sel"]["y"]
POPS = xdiag.populations(e, 15000, ys)  # the same populations as day100k (unseen/common defined at 15k)
R = json.load(open("docs/tables/day100k.json"))
LW, LB = R["lam"]
p = np.load("runs/day100k/BCh-p.npy")
W15 = np.load("runs/day100k/BCh-W.npy")
cpu = lambda: sum(resource.getrusage(resource.RUSAGE_SELF)[:2])
t0, c0 = time.time(), cpu()
X = states(DATA["ro"], p)
e.log(f"[RO40k] N_ro {NRO}: {DATA['ro']['n']} positions; lam ({LW:.0e}, {LB:.0e}); {(DATA['ro']['y'] >= 0).sum()} targets; "
      f"seen classes {(np.bincount(yr, minlength=V1) > 0).sum()}; {(DEADLINE - time.time()) / 3600:.2f} h to the day deadline")
W, _, _, rec = pread.fit_grouped_native(qlm, X, yr, V1, LW, LB, W0c=pread.to_collapsed(W15, yr, V1), deadline=DEADLINE - 900, partial=True)
del X
tok = pread.diagnostics(states(DATA["sel"], p), ys, W, POPS["unseen"], POPS["common"])[0]
np.save("runs/day100k/BCh40-W.npy", W)
np.save("runs/day100k/BCh40.tok.npy", tok)
refs = {"BCh (15k readout)": "runs/day100k/BCh.tok.npy", "U pen (15k)": "runs/day100k/U.tok.npy", "hist BC": "runs/attnscale/100k/BC-100k.tok.npy"}
out = {"note": __doc__.split("\n")[0], "manifest": MAN, "N_ro": NRO, "lam": [LW, LB], "select": float(tok.mean()),
       "dev": pread.dev_bits(qlm, states(DATA["fit"], p), yf, W), "readout": rec, "seconds": time.time() - t0, "cpu_seconds": cpu() - c0,
       "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
       "contrasts": {k: xdiag.report(e, tok, np.load(v), POPS, ys) for k, v in refs.items()}}
json.dump(out, open("docs/tables/day100k-ro40k.json", "w"), indent=1)
e.log(f"[RO40k] BCh40: select {out['select']:.4f}; dev {out['dev']:.4f}; complete {rec['complete']} ({rec['stop']}); {rec['iterations']} it; "
      + "; ".join(f"vs {k}: {xdiag.line(v)}" for k, v in out["contrasts"].items()))
