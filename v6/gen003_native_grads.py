"""EXPLORATORY (2026-12-06, QLM-GEN-003 native port): the engine's read-parameter credit (BlockModel.read_grads, qlm
branch engine/heads-context) against v6/gen003.py's numpy gradients, on the H2xL engine checkpoint and dev sentences
0-999 (14,199 positions): states (BlockModel.states vs X_of), the readout's credit, and the gradients of the primary
value table (dV), the context map (Ux) and head 2's values (V2). Also the time per objective evaluation, native
(states + credit + read_grads) against numpy (X_of + credit + sparse scatters).
Usage: QLM_REPR=<engine with read_grads> python3 v6/gen003_native_grads.py"""
import json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
import storygen as sg  # noqa: E402
import gen003 as G3  # noqa: E402

D = G3.D
m = sg.qlm.BlockModel(sg.FRS + "-open-g3H2xL")
th = G3.theta("H2xL")
F = G3.F_fit()
seqs = [list(map(int, s)) for s in G3.SRC["fit"]]
t0 = time.time()
Xn, y = m.states(seqs)
Xn = np.asarray(Xn)
f, g = G3.qlm.linear_nll_grad_input(np.ascontiguousarray(Xn), np.asarray(y), np.ascontiguousarray(G3.WF), 0, 2 * D)
gr = np.ascontiguousarray(np.asarray(g)[:, D:])
R = m.read_grads(seqs, gr)
t_native = time.time() - t0
t0 = time.time()
X = G3.X_of(F, th)
f2, g2 = G3.qlm.linear_nll_grad_input(X, F["y"], np.ascontiguousarray(G3.WF), 0, 2 * D)
g2 = np.asarray(g2)[:, D:]
ref = {"dV": F["A"].T @ g2, "Ux": F["HCX"].T @ g2, "V2": F["A2"].T @ g2}
t_numpy = time.time() - t0
rel = lambda a, b: float(np.abs(np.asarray(a) - np.asarray(b)).max() / max(1e-300, np.abs(b).max()))  # noqa: E731
out = {"positions": int(len(y)), "states_max_abs_diff": float(np.abs(Xn - X).max()), "loss_rel_diff": abs(f - f2) / abs(f2),
       "grad_rel_diff": {"values (dV)": rel(R["values"], ref["dV"]), "context (Ux)": rel(R["context"], ref["Ux"]),
                         "head2 values (V2)": rel(R["heads"][0]["values"], ref["V2"])},
       "seconds_per_evaluation": {"native": t_native, "numpy": t_numpy}}
print(json.dumps(out, indent=1))
assert out["states_max_abs_diff"] < 1e-9 and max(out["grad_rel_diff"].values()) < 1e-9, out
json.dump(out, open("docs/tables/explore/gen003-native-grads.json", "w"), indent=1)
