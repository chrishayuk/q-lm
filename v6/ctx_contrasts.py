"""READING ONLY (contextual session 2026-12-01): paired story-bootstrap contrasts between the completed arms of
v6/ctx10k.py and v6/ctx_addr10k.py (select split, per-token bits). Output: docs/tables/explore/ctx-contrasts.json.
Prototype status: analysis or report; paired contrasts of the 10k contextual arms; no qlm engine use."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "ctx-contrasts", "--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import xdiag  # noqa: E402
e, DATA = G["e"], G["DATA"]
ys = DATA["sel"]["y"]
POPS = xdiag.populations(e, 10000, ys)
T = {"K0": "runs/explore/role10k-K0.tok.npy", "CA": "runs/explore/ctx-addr10k-CA.tok.npy"}
T |= {a: f"runs/explore/ctx10k-{a}.tok.npy" for a in ("H1", "H1s", "T1", "T1q", "K2", "HD", "HDs", "H1@10", "K2@10", "H1@30", "K2+HD") if os.path.exists(f"runs/explore/ctx10k-{a}.tok.npy")}
tok = {a: np.load(p) for a, p in T.items()}
pos_t = np.concatenate([np.arange(len(s)) for s in e.sel])
out = {"note": __doc__.split("\n")[0], "select": {a: float(v.mean()) for a, v in tok.items()}}
for a, b in (("H1", "H1s"), ("H1s", "K0"), ("H1", "K0"), ("T1", "T1q"), ("T1", "K0"), ("T1q", "K0"), ("CA", "K0"), ("H1", "K2"), ("K2", "K0"), ("H1s", "K2"), ("HD", "K0"), ("H1@10", "K2@10"), ("H1@10", "K0"), ("K2@10", "K0"), ("H1@10", "H1"), ("HD", "HDs"), ("K2+HD", "K2"), ("H1@10", "H1@30")):
    if a not in tok or b not in tok:
        continue
    r = xdiag.report(e, tok[a], tok[b], POPS, ys)
    r["early_pos_le4"] = xdiag.sub_contrast(e, tok[a], tok[b], pos_t <= 4)
    r["late_pos_gt4"] = xdiag.sub_contrast(e, tok[a], tok[b], pos_t > 4)
    out[f"{a} - {b}"] = r
    print(f"{a} - {b}: {xdiag.line(r)}; early {r['early_pos_le4']['diff']:+.4f} [{r['early_pos_le4']['ci95'][0]:+.4f}, {r['early_pos_le4']['ci95'][1]:+.4f}]; late {r['late_pos_gt4']['diff']:+.4f}")
json.dump(out, open("docs/tables/explore/ctx-contrasts.json", "w"), indent=1)
