"""Reproduce one complete BC-100k learning round of ATTENTION-SCALE-001 (attention step, then readout
step) with the attention step's loss and gradient on the native vocabulary path, and compare with
the recorded numpy run: dev trajectory, chosen iteration, parameters, readout result and wall clock.

Same start (relevance 0, U-100k's readout), data (first 15,000 sentences), mask and rules: the
definitions are executed from v6/attnscale.py unchanged, with only loss_grad replaced.

    <qlm venv python> -E -P -u v6/native_round_check.py
Prototype status: experiment harness; check: one BC-100k round on the native vocabulary path against the recorded
run; uses qlm-block::model, qlm-block::readout::linear.
"""
import json, math, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "attnscale.py")).read().split("\nm0 = qlm.BlockModel(CK)")[0]
src = src.replace('"attnscale-100k-smoke" if SMOKE else "attnscale-100k"', '"native-round-check-100k"')
assert '"native-round-check-100k"' in src
G = {"__name__": "attnscale_defs", "__file__": os.path.join(HERE, "attnscale.py")}
exec(compile(src, "attnscale.py (definitions)", "exec"), G)
G["DEADLINE"] = time.time() + 3 * 3600
e, qlm, DATA, PROF = G["e"], G["qlm"], G["DATA"], G["PROF"]
split, attend, EMB, EQ, D, Q1, NP = (G[k] for k in ("split", "attend", "EMB", "EQ", "D", "Q1", "NP"))


def loss_grad_native(params, d_, W, want_grad=True):
    ta = time.time()
    M, bb, qb = split(params)
    al, r = attend(d_, M, bb, qb)
    X = np.ascontiguousarray(np.hstack([EMB[d_["cur"]], r]))
    y = np.ascontiguousarray(d_["y"], dtype=np.int64)
    PROF["attention_s"] += time.time() - ta
    t1 = time.time()
    if not want_grad:
        f = qlm.linear_nll(X, y, W)
        PROF["vocab_s"] += time.time() - t1
        return f
    f, g = qlm.linear_nll_grad_input(X, y, W, D, 2 * D)
    PROF["vocab_s"] += time.time() - t1
    t3 = time.time()
    g = np.asarray(g) * d_["n"]
    a = np.einsum("pd,pd->p", g[d_["pos"]], EMB[d_["k"]])
    abar = np.bincount(d_["pos"], al * a, minlength=d_["n"])
    ds = al * (a - abar[d_["pos"]])
    Qd = EQ[d_["q"]] * ds[:, None]
    dM = Qd.T @ EQ[d_["k"]]
    dbb = np.bincount(d_["b"], ds, minlength=4)
    dqb = np.stack([np.bincount(d_["b"], Qd[:, c], minlength=4) for c in range(Q1)], 1)
    PROF["gradient_s"] += time.time() - t3
    PROF["evals"] += 1
    return f, np.concatenate([dM.ravel(), dbb, dqb.ravel()]) / d_["n"]


G["loss_grad"] = loss_grad_native
R = "runs/attnscale/100k"
rec = json.load(open("docs/tables/attnscale-100k.json"))["arms"]["BC-100k"]["rounds"][0]
mask = G["MASKS"]["BC"] if "MASKS" in G else np.r_[np.ones(Q1 * Q1), np.zeros(4), np.ones(4 * Q1)]
W0 = np.load(f"{R}/U-W.npy")
t0 = time.time()
p, ra = G["step_attention"](np.zeros(NP), W0, mask, "BC-100k round 1 (native)")
t_att = time.time() - t0
t1 = time.time()
Xtr, Xf = G["states"](DATA["train"], p), G["states"](DATA["fit"], p)
W, rb = e.fit_linear(Xtr, DATA["train"]["y"], Xf, DATA["fit"]["y"], W0, "BC-100k round 1 readout (native check)")
t_ro = time.time() - t1
p_ref, W_ref = np.load(f"{R}/BC-100k-round1-params.npy"), np.load(f"{R}/BC-100k-round1-W.npy")
out = {
    "attention": {"native": {k: ra[k] for k in ("dev_bits", "best_iter", "stop", "trajectory", "seconds", "profile")},
                  "numpy": {k: rec["attention"][k] for k in ("dev_bits", "best_iter", "stop", "trajectory", "seconds", "profile")},
                  "same_trajectory": ra["trajectory"] == rec["attention"]["trajectory"],
                  "params_max_abs_diff": float(np.abs(p - p_ref).max()), "params_max_abs": float(np.abs(p_ref).max())},
    "readout": {"native_attention_then_readout": {k: rb[k] for k in ("dev_fit_bits", "best_iter", "stop", "trajectory", "seconds")},
                "numpy": {k: rec["readout"][k] for k in ("dev_fit_bits", "best_iter", "stop", "trajectory", "seconds")},
                "W_max_abs_diff": float(np.abs(W - W_ref).max())},
    "round_seconds": {"native": t_att + t_ro, "numpy": rec["attention"]["seconds"] + rec["readout"]["seconds_total"]},
}
out["round_speedup"] = out["round_seconds"]["numpy"] / out["round_seconds"]["native"]
out["attention_step_speedup"] = rec["attention"]["seconds"] / ra["seconds"]
with open("docs/tables/native-round-check-100k.json", "w") as f:
    json.dump(out, f, indent=1)
e.log(json.dumps({k: out[k] for k in ("round_seconds", "round_speedup", "attention_step_speedup")}),
      f"same trajectory {out['attention']['same_trajectory']}; params diff {out['attention']['params_max_abs_diff']:.2e}; W diff {out['readout']['W_max_abs_diff']:.2e}; "
      f"dev {ra['dev_bits']:.6f} vs {rec['attention']['dev_bits']:.6f}; readout dev {rb['dev_fit_bits']:.6f} vs {rec['readout']['dev_fit_bits']:.6f}")
print("DONE")
