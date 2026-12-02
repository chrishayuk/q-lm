"""READING ONLY (overnight 2026-12-02): paired story-bootstrap contrasts for the 100k role arms of v6/ctx10k.py
(CTXCELL=100k: BCh attention, 15k readout, the 100k HMM; runs/explore/ctx100k-*.tok.npy) against each other and BCh
(runs/day100k/BCh.tok.npy) and BCh40 (runs/day100k/BCh40.tok.npy). Output: docs/tables/explore/ctx100k-contrasts.json.
Prototype status: analysis or report; paired contrasts of the 100k role arms; no qlm engine use."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "ctx100k-contrasts", "--d", "64", "--rep", "100000", "--att", "15000", "--ro", "15000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import xdiag  # noqa: E402
e, DATA = G["e"], G["DATA"]
ys = DATA["sel"]["y"]
POPS = xdiag.populations(e, 15000, ys)
T = {"BCh": "runs/day100k/BCh.tok.npy", "BCh40": "runs/day100k/BCh40.tok.npy", "H1@10": "runs/explore/ctx100k-H1@10.tok.npy", "K2@10": "runs/explore/ctx100k-K2@10.tok.npy", "H1@3": "runs/explore/ctx100k-H1@3.tok.npy"}
tok = {a: np.load(p) for a, p in T.items()}
pos_t = np.concatenate([np.arange(len(s)) for s in e.sel])
out = {"note": __doc__.split("\n")[0], "select": {a: float(v.mean()) for a, v in tok.items()}}
for a, b in (("H1@10", "K2@10"), ("H1@10", "BCh"), ("K2@10", "BCh"), ("H1@10", "BCh40"), ("H1@3", "BCh"), ("H1@3", "BCh40"), ("H1@3", "K2@10"), ("H1@3", "H1@10")):
    r = xdiag.report(e, tok[a], tok[b], POPS, ys)
    r["early_pos_le4"] = xdiag.sub_contrast(e, tok[a], tok[b], pos_t <= 4)
    r["late_pos_gt4"] = xdiag.sub_contrast(e, tok[a], tok[b], pos_t > 4)
    out[f"{a} - {b}"] = r
    print(f"{a} - {b}: {xdiag.line(r)}")
json.dump(out, open("docs/tables/explore/ctx100k-contrasts.json", "w"), indent=1)
