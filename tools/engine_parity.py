"""Engine repoint parity (2026-12-02): does a new qlm build reproduce the build the experiments used?

Run once per build (QLM_REPR selects it); each run writes runs/parity/<tag>.npz. Then `compare` checks two runs.
Per cell (10k, 100k), on the readout's own fixed attention parameters and weights:
  - lcurve's native.install(check=True): native AttentionStep against the NumPy reference (states, loss, gradient);
  - native attention states on the select split, and the native readout's select bits for the recorded model
    (10k t10-BC -> 5.193624813830677 in docs/tables/explore/bind-night-10k.json; 100k BCh40 -> 4.551671543320948);
  - HMM roles: the engine's qlm.Hmm.forward against v5/hmm.py (the reference the role features use) on 300 select
    sentences.
Usage: QLM_REPR=<dir> python3 tools/engine_parity.py run <tag> 10k|100k
       python3 tools/engine_parity.py compare <tagA> <tagB>
Prototype status: experiment harness; engine-build parity: native attention (against v6/lcurve.py), readout bits,
qlm.Hmm against v5/hmm.py; uses qlm-block::fit::attention, qlm-block::readout::linear, qlm-block::hmm."""
import os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.join(HERE, "..", "v6")
if sys.argv[1] == "compare":
    out = {}
    for c in ("10k", "100k"):
        a, b = (np.load(f"runs/parity/{t}-{c}.npz") for t in sys.argv[2:4])
        for k in a.files:
            if k in b.files:
                d = float(np.max(np.abs(a[k].astype(float) - b[k].astype(float)))) if a[k].size else 0.0
                out[f"{c} {k}"] = d
                print(f"{c} {k}: max |A - B| = {d:.3e}" + (f" (A {float(a[k].ravel()[0]):.12f})" if a[k].size == 1 else ""))
    sys.exit(0 if all(v < 1e-9 for v in out.values()) else 1)

TAG, CELL = sys.argv[2], sys.argv[3]
ARGS = {"10k": ["--d", "32", "--rep", "10000", "--att", "10000", "--ro", "10000"], "100k": ["--d", "64", "--rep", "100000", "--att", "15000", "--ro", "15000"]}[CELL]
sys.argv = ["lcurve.py", "--tag", f"parity-{TAG}-{CELL}"] + ARGS + ["--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(V6, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(V6, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(V6, "lcurve.py"), "exec"), G)
sys.path.insert(0, V6)
sys.path.insert(0, os.path.join(V6, "..", "v5"))
import native, pread  # noqa: E402

qlm, e, DATA = G["qlm"], G["e"], G["DATA"]
print("engine module:", qlm.__file__, flush=True)
MAN = native.install(G, splits=("att", "fit", "sel"), check=True)
for k, v in MAN["parity"].items():
    print(k, v, flush=True)
p, W = {"10k": ("runs/explore/t10-BC-p.npy", "runs/explore/t10-BC-W.npy"), "100k": ("runs/day100k/BCh-p.npy", "runs/day100k/BCh40-W.npy")}[CELL]
p, W = np.load(p), np.load(W)
X = np.ascontiguousarray(G["states"](DATA["sel"], p))
bits = pread.dev_bits(qlm, X, DATA["sel"]["y"], W)
print(f"select bits {bits:.12f}", flush=True)
import hmm  # noqa: E402

H = hmm.HMM.load({"10k": "data/ts/hmm-10000-50.npz", "100k": "data/ts/hmm-100000-50.npz"}[CELL], None)
Hq = qlm.Hmm(np.ascontiguousarray(H.pi, float), np.ascontiguousarray(H.A, float), np.ascontiguousarray(H.E, float))
ref, nat = [], []
for s in e.sel[:300]:
    ref.append(np.asarray(H.forward(s)[0]))
    nat.append(np.asarray(Hq.forward(list(map(int, s)))[0]))
ref, nat = np.vstack(ref), np.vstack(nat)
print(f"HMM roles, engine against v5/hmm.py: max abs diff {np.abs(ref - nat).max():.3e}", flush=True)
os.makedirs("runs/parity", exist_ok=True)
pv = {f"install {k} {m}": np.array(v[m]) for k, v in MAN["parity"].items() for m in ("states_max_abs_diff", "loss_rel_diff", "grad_max_rel_diff") if m in v}
np.savez(f"runs/parity/{TAG}-{CELL}.npz", sel_states=X, sel_bits=np.array(bits), hmm_roles=nat, hmm_vs_reference=np.array(np.abs(ref - nat).max()), **pv)
