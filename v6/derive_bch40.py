"""EXPLORATORY (overnight 2026-12-02, generation diagnostics): checkpoint BCh40 (the BCh attention with its penalised
readout refitted on 40k sentences; runs/day100k/BCh40-W.npy, select 4.5517) as ckpt/day-100k-BCh40-pen, check the engine
reproduces its per-token select bits (max gap < 1e-8), fit its temperature T* on dev 0-999 (W / T, v6/day_temp.py's
method) and write ckpt/day-100k-BCh40-pen-T. Index entries in docs/tables/day100k-ckpts.json.
Prototype status: experiment harness; checkpoint derivation and engine verification; uses qlm-block::fit::attention,
qlm-block::model, qlm-block::readout::linear."""
import json, math, os, sys

import numpy as np
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "derive-bch40", "--d", "64", "--rep", "100000", "--att", "15000", "--ro", "15000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import ckpt, native  # noqa: E402

native.install(G, splits=("fit", "sel"), check=False)
e, DATA, states, qlm = (G[k] for k in ("e", "DATA", "states", "qlm"))
yf, ys = DATA["fit"]["y"], DATA["sel"]["y"]
IDX = "docs/tables/day100k-ckpts.json"
idx = json.load(open(IDX))
src, out = "ckpt/fblock-F1-100k-att-learnBC", "ckpt/day-100k-BCh40-pen"
p, W, tok = np.load("runs/day100k/BCh-p.npy"), np.load("runs/day100k/BCh40-W.npy"), np.load("runs/day100k/BCh40.tok.npy")
q1 = 17
rep = {"m": p[:q1 * q1].reshape(q1, q1), "bb": p[q1 * q1:q1 * q1 + 4], "qb": p[q1 * q1 + 4:].reshape(4, q1)}


def nll_bits(Z, y):
    Z = Z - Z.max(1, keepdims=True)
    return float((np.log(np.exp(Z).sum(1)) - Z[np.arange(len(y)), y]).mean() / math.log(2))


Zf = np.hstack([states(DATA["fit"], p), np.ones((len(yf), 1))]) @ W
Zs = np.hstack([states(DATA["sel"], p), np.ones((len(ys), 1))]) @ W
o = minimize_scalar(lambda lt: nll_bits(Zf * math.exp(-lt), yf), bounds=(-1.0, 1.0), method="bounded", options={"xatol": 1e-6})
T = math.exp(o.x)
for name, Wx, note in ((out, W, "BCh40 penalised readout (40k sentences, lam_w 1e-6, lam_b 1e-5)"),
                       (out + "-T", W / T, f"BCh40 readout / dev-fitted T* {T:.6f}")):
    if not os.path.exists(name):
        ckpt.derive(src, name, note=f"EXPLORATORY overnight 2026-12-02: {note} (v6/derive_bch40.py)", readout=Wx, replace=rep)
    mc = qlm.BlockModel(name)
    got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
    ref = tok if Wx is W else -(Zs / T - np.log(np.exp(Zs / T - (Zs / T).max(1, keepdims=True)).sum(1, keepdims=True)) - (Zs / T).max(1, keepdims=True))[np.arange(len(ys)), ys] / math.log(2)
    gap = float(np.abs(got - ref).max())
    e.log(f"{name}: engine select {got.mean():.6f}; reference {ref.mean():.6f}; max per-token gap {gap:.1e}")
    assert gap < 1e-8, gap
    idx[name] = {"arm": "BCh40" + ("" if Wx is W else f" / T* {T:.4f}"), "select": float(ref.mean()), "engine_select": float(got.mean()), "max_token_gap": gap, "source": src}
idx[out + "-T"]["T_star"] = T
idx[out + "-T"]["dev_T1"], idx[out + "-T"]["dev_Tstar"] = nll_bits(Zf, yf), nll_bits(Zf / T, yf)
json.dump(idx, open(IDX, "w"), indent=1)
print("T*", T, json.dumps(idx[out + "-T"]))
