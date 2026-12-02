"""Parity and speed of the native attention-step loss and gradient against the numpy reference
(v6/attnscale.py's loss_grad), on ATTENTION-SCALE-001's real data: 100k, the first 15,000
training sentences, the BC-100k round-3 relevance and readout.

The vocabulary forward pass and the readout's credit to the read, (P - Y) W_R^T, move to the
engine (qlm.linear_nll_grad_input). The attention (scores, softmax, read) and its parameter
gradient stay as in the reference, so parity isolates the native part.

    <qlm venv python> -E -P -u v6/attngrad_bench.py
Prototype status: experiment harness; parity and speed check: native attention-step loss and gradient against
v6/attnscale.py's loss_grad; uses qlm-block::readout::linear.
"""
import json, math, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "attnscale.py")).read()
src = src.split("\ndef step_attention(")[0]  # definitions and data only; no training
src = src.replace('"attnscale-100k-smoke" if SMOKE else "attnscale-100k"', '"attngrad-bench-100k"')
assert '"attngrad-bench-100k"' in src
G = {"__name__": "attnscale_defs", "__file__": os.path.join(HERE, "attnscale.py")}
exec(compile(src, "attnscale.py (definitions)", "exec"), G)
e, qlm, DATA, PROF = G["e"], G["qlm"], G["DATA"], G["PROF"]
split, attend, loss_grad, EMB, EQ, D, Q1 = (G[k] for k in ("split", "attend", "loss_grad", "EMB", "EQ", "D", "Q1"))
R = "runs/attnscale/100k"
p, W = np.load(f"{R}/BC-100k-round3-params.npy"), np.load(f"{R}/BC-100k-round3-W.npy")


def loss_grad_native(params, d_, W, want_grad=True):
    M, bb, qb = split(params)
    t0 = time.time()
    al, r = attend(d_, M, bb, qb)
    X = np.ascontiguousarray(np.hstack([EMB[d_["cur"]], r]))
    y = np.ascontiguousarray(d_["y"], dtype=np.int64)
    t1 = time.time()
    if not want_grad:
        f = qlm.linear_nll(X, y, W)
        return f, {"attention": t1 - t0, "native": time.time() - t1, "attention_grad": 0.0}
    f, g = qlm.linear_nll_grad_input(X, y, W, D, 2 * D)  # mean nats; g already divided by n
    t2 = time.time()
    g = np.asarray(g) * d_["n"]  # the reference accumulates sums, then divides by n
    a = np.einsum("pd,pd->p", g[d_["pos"]], EMB[d_["k"]])
    abar = np.bincount(d_["pos"], al * a, minlength=d_["n"])
    ds = al * (a - abar[d_["pos"]])
    Qd = EQ[d_["q"]] * ds[:, None]
    dM = Qd.T @ EQ[d_["k"]]
    dbb = np.bincount(d_["b"], ds, minlength=4)
    dqb = np.stack([np.bincount(d_["b"], Qd[:, c], minlength=4) for c in range(Q1)], 1)
    grad = np.concatenate([dM.ravel(), dbb, dqb.ravel()]) / d_["n"]
    return (f, grad), {"attention": t1 - t0, "native": t2 - t1, "attention_grad": time.time() - t2}


out = {"engine_module": qlm.__file__, "threads": os.cpu_count()}
for name, d_ in (("train", DATA["train"]), ("fit", DATA["fit"])):
    want = name == "train"
    for k in PROF: PROF[k] = 0.0 if k != "evals" else 0
    t = time.time(); ref = loss_grad(p, d_, W, want_grad=want); t_np = time.time() - t
    prof_np = dict(PROF)
    t = time.time(); nat, prof_nat = loss_grad_native(p, d_, W, want_grad=want); t_nat = time.time() - t
    t = time.time(); nat2, _ = loss_grad_native(p, d_, W, want_grad=want); t_nat2 = time.time() - t
    if want:
        (fr, gr), (fn, gn), (_, gn2) = ref, nat, nat2
        rel = float(np.abs(gn - gr).max() / np.abs(gr).max())
        cos = float(gn @ gr / np.linalg.norm(gn) / np.linalg.norm(gr))
        det = bool(np.array_equal(gn, gn2))
    else:
        fr, fn = ref, nat
        rel = cos = None
        det = bool(nat2 == nat)
    row = {"positions": d_["n"], "nll_numpy": fr, "nll_native": fn, "nll_rel_diff": abs(fn - fr) / abs(fr),
           "grad_max_rel_diff": rel, "grad_cosine": cos, "deterministic": det,
           "seconds_numpy": t_np, "seconds_native": t_nat, "seconds_native_repeat": t_nat2,
           "speedup": t_np / min(t_nat, t_nat2), "profile_numpy": prof_np, "profile_native": prof_nat}
    out[name] = row
    e.log(f"{name}: nll numpy {fr:.12f} native {fn:.12f} (rel {row['nll_rel_diff']:.1e}); grad max rel diff {rel}; cos {cos}; "
          f"deterministic {det}; {t_np:.2f}s numpy vs {min(t_nat, t_nat2):.2f}s native ({row['speedup']:.1f}x); native profile {prof_nat}")
    if want:
        assert row["nll_rel_diff"] < 1e-10 and rel < 1e-8, "native and numpy disagree"
    else:
        assert row["nll_rel_diff"] < 1e-10, "native and numpy disagree"
with open("docs/tables/attngrad-bench-100k.json", "w") as f:
    json.dump(out, f, indent=1)
print("PARITY OK")
