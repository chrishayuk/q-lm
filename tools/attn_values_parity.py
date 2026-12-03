"""ATTN-VALUES parity (2026-12-03): does the engine's attention step with a separate value table
(qlm.AttentionStep(..., values=VAL), qlm-block::fit::attention::AttnStep::with_values) reproduce v6/coop_attn.py's
numpy both-pathway attention (the read of the augmented value [e(k); s_K4 T[k] P] and its parameter gradient)?

Runs v6/coop_attn.py's setup (its source up to the stages) on the 10k cell, then, on the select split DATA["sel"] and
the training split DATA["ro"], at the base attention p0 and at a perturbed one (p0 + 0.05 N(0, 1) on the learned
parameters, as coop_attn.py's check):
  - read: native A.read(p) (n x (D + 32)) against numpy [r, sum_j a_j s_K4 TP[k_j]] (coop_attn.py's `reads`);
  - grad: native A.grad(p, g_aug) against coop_attn.py's `loss_grad(p, W0, "both")`, with g_aug = the readout's
    mean-scaled credit to the r and K4 columns [g_r, g_K4] (the same `linear_nll_grad_input` call);
  - default: the engine without a value table reads bit-identically the first D columns of the augmented read.
Usage: QLM_ENGINE=<engine checkout> QLM_REPR=<dir holding its build's qlm.so> <qlm venv python> -E -P tools/attn_values_parity.py
Output: docs/tables/explore/attn-values-parity.json (max abs and relative differences).
Prototype status: experiment harness; engine parity: qlm-block::fit::attention's value table against v6/coop_attn.py's
numpy both-pathway read and gradient (coop_attn.py's `reads`, `loss_grad`, `VAL`)."""
import hashlib, json, os, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.join(HERE, "..", "v6")
SRC_PATH = os.path.join(V6, "coop_attn.py")
sys.argv = ["coop_attn.py", "attnval-parity"]  # coop_attn.py's STAGE (only names its lcurve tag)
G = {"__file__": SRC_PATH, "__name__": "coop_defs"}
exec(compile(open(SRC_PATH).read().split('\nif STAGE == "check":')[0], SRC_PATH, "exec"), G)
qlm, DATA, SRC, EMB, EQ, D = (G[k] for k in ("qlm", "DATA", "SRC", "EMB", "EQ", "D"))
START = G["G"]["START"]  # lcurve.py's definitions (coop_attn.py's own G)
VAL, NORM, W0, p0, NP, MASK = (G[k] for k in ("VAL", "NORM", "W0", "p0", "NP", "MASK"))
reads, state, loss_grad = G["reads"], G["state"], G["loss_grad"]
OUT = "docs/tables/explore/attn-values-parity.json"
T0 = time.time()


def diff(native, ref):
    native, ref = np.asarray(native), np.asarray(ref)
    a = float(np.abs(native - ref).max()) if ref.size else 0.0
    return {"max_abs_diff": a, "max_rel_diff": a / max(float(np.abs(ref).max()), 1e-300), "ref_max_abs": float(np.abs(ref).max())}


res = {"note": __doc__.split("\n")[0], "engine_module": qlm.__file__,
       "engine_module_sha256": hashlib.sha256(open(qlm.__file__, "rb").read()).hexdigest(),
       "engine_revision": subprocess.run(["git", "-C", os.path.expanduser(os.environ.get("QLM_ENGINE", "~/chris-source/qlm")), "rev-parse", "HEAD"],
                                         capture_output=True, text=True).stdout.strip(),
       "value_table": f"VAL = [EMB; s_K4 TP], {VAL.shape[0]} x {VAL.shape[1]} (s_K4 {NORM['K4'][1]:.6g})", "splits": {}}
rng = np.random.default_rng(1)
points = {"base p0": p0, "perturbed p0 + 0.05 N(0,1) (masked)": p0 + 0.05 * rng.standard_normal(NP) * MASK}
for k in ("sel", "ro"):
    d_ = DATA[k]
    tok = np.concatenate([np.asarray(s, dtype=np.int64) for s in SRC[k]])
    off = np.r_[0, np.cumsum([len(s) for s in SRC[k]])].astype(np.int64)
    assert np.array_equal(tok, d_["y"]), k
    cur = np.asarray(qlm.attn_queries(tok, off, START))
    assert np.array_equal(cur, d_["cur"]), k
    A = qlm.AttentionStep(EMB, EQ, tok, off, cur, (1, 3, 7), values=np.ascontiguousarray(VAL))
    A0 = qlm.AttentionStep(EMB, EQ, tok, off, cur, (1, 3, 7))
    assert A.dv == VAL.shape[1] and A.has_values and not A0.has_values
    rec = {"positions": int(A.n), "pairs": int(A.pairs)}
    for name, p in points.items():
        p = np.ascontiguousarray(p, dtype=np.float64)
        _, r, k4 = reads(k, p)
        rn = np.asarray(A.read(p))
        # the readout's credit to [r | K4], as coop_attn.py's loss_grad forms it (mean-scaled)
        X = state(k, p)[1]
        f, g = qlm.linear_nll_grad_input(X, d_["y"], np.ascontiguousarray(W0), D, X.shape[1])
        g = np.asarray(g)
        g_aug = np.ascontiguousarray(np.hstack([g[:, :D], g[:, D + 32:D + 64]]))
        f_np, gr_np = loss_grad(p, W0, "both", k)
        assert f == f_np, (k, name, f, f_np)
        gr_n = np.asarray(A.grad(p, g_aug))
        rec[name] = {"read (embedding part r)": diff(rn[:, :D], r), "read (attended role part, s_K4 sum a TP)": diff(rn[:, D:], NORM["K4"][1] * k4),
                     "read (whole)": diff(rn, np.hstack([r, NORM["K4"][1] * k4])), "grad (both pathways)": diff(gr_n, gr_np),
                     "grad (learned parameters only)": diff(gr_n[MASK], gr_np[MASK]), "mean_nll": f,
                     "default engine read == first D columns (bitwise)": bool(np.array_equal(np.asarray(A0.read(p)), rn[:, :D]))}
        print(k, name, json.dumps(rec[name]), flush=True)
    res["splits"][k] = rec
res["max_abs_diff_read"] = max(r_[n]["read (whole)"]["max_abs_diff"] for r_ in res["splits"].values() for n in points)
res["max_rel_diff_read"] = max(r_[n]["read (whole)"]["max_rel_diff"] for r_ in res["splits"].values() for n in points)
res["max_abs_diff_grad"] = max(r_[n]["grad (both pathways)"]["max_abs_diff"] for r_ in res["splits"].values() for n in points)
res["max_rel_diff_grad"] = max(r_[n]["grad (both pathways)"]["max_rel_diff"] for r_ in res["splits"].values() for n in points)
res["default_bit_identical"] = all(r_[n]["default engine read == first D columns (bitwise)"] for r_ in res["splits"].values() for n in points)
res["seconds"] = time.time() - T0
json.dump(res, open(OUT + ".tmp", "w"), indent=1)
os.replace(OUT + ".tmp", OUT)
print(json.dumps({k_: v for k_, v in res.items() if k_.startswith(("max", "default"))}, indent=1), flush=True)
assert res["max_rel_diff_read"] < 1e-12 and res["max_rel_diff_grad"] < 1e-10 and res["default_bit_identical"], res
