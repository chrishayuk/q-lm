"""EXPLORATORY (daytime 2026-12-01, workstream 6: a matched sampling control). The penalised 100k readouts are
over-dispersed (v6/day_sharpness.py: entropy - NLL +0.19 bits against -0.12 for the early-stopped readout) and
generate worse text at temperature 1. For a linear softmax readout, temperature T is exactly W / T (bias included),
so one scalar per readout is fitted on dev 0-999 (the fit split: never select, never confirm5) by minimising dev
NLL, and reported on select. Checkpoints ckpt/day-100k-{U,BC}-pen-T (W / T*, everything else as
ckpt/day-100k-{U,BC}-pen) are written for generation (gen001 AMEND=2 DAYT=1) and checked through the engine.
The historical early-stopped readouts' T* are reported for comparison; the historical BC also gets
ckpt/day-100k-histBC-T (its own readout / T*), the matched sampling control.
Output: docs/tables/explore/day-temp.json; index entries in docs/tables/day100k-ckpts.json.
Prototype status: experiment harness; dev-fitted readout temperature W / T; uses qlm-block::fit::attention,
qlm-block::model, qlm-block::readout::linear."""
import json, math, os, sys

import numpy as np
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["lcurve.py", "--tag", "day-temp", "--d", "64", "--rep", "100000", "--att", "15000", "--ro", "15000", "--deadline", "2099-01-01T00:00:00Z", "--arms", "U"]
G = {"__file__": os.path.join(HERE, "lcurve.py"), "__name__": "lcurve_defs"}
exec(compile(open(os.path.join(HERE, "lcurve.py")).read().split("\nst = json.load(open(STATE))")[0], os.path.join(HERE, "lcurve.py"), "exec"), G)
sys.path.insert(0, HERE)
import ckpt, native  # noqa: E402

native.install(G, splits=("fit", "sel"), check=False)
e, DATA, states, qlm = (G[k] for k in ("e", "DATA", "states", "qlm"))
yf, ys = DATA["fit"]["y"], DATA["sel"]["y"]
IDX = "docs/tables/day100k-ckpts.json"
idx = json.load(open(IDX))


def nll_bits(Z, y):
    Z = Z - Z.max(1, keepdims=True)
    return float((np.log(np.exp(Z).sum(1)) - Z[np.arange(len(y)), y]).mean() / math.log(2))


def ent_bits(Z):
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z)
    P /= P.sum(1, keepdims=True)
    return float(-(P * np.log2(np.maximum(P, 1e-300))).sum(1).mean())


ARMS = {"U pen": ("runs/day100k/U-p.npy", "runs/day100k/U-W.npy", "ckpt/day-100k-U-pen"),
        "BCh pen": ("runs/day100k/BCh-p.npy", "runs/day100k/BCh-W.npy", "ckpt/day-100k-BC-pen"),
        "U refit3 early-stopped (historical)": ("runs/day100k/U-p.npy", "ckpt/fblock-F1-100k-att-uniformU-refit3", None),
        "BC early-stopped (historical)": ("runs/day100k/BCh-p.npy", "ckpt/fblock-F1-100k-att-learnBC", "ckpt/fblock-F1-100k-att-learnBC")}
out = {"note": __doc__.split("\n")[0]}
for name, (pp, wsrc, ck) in ARMS.items():
    p = np.load(pp)
    W = np.load(wsrc) if wsrc.endswith(".npy") else ckpt.load(wsrc)[1]["w"]
    Zf = np.hstack([states(DATA["fit"], p), np.ones((len(yf), 1))]) @ W
    Zs = np.hstack([states(DATA["sel"], p), np.ones((len(ys), 1))]) @ W
    o = minimize_scalar(lambda lt: nll_bits(Zf * math.exp(-lt), yf), bounds=(-1.0, 1.0), method="bounded", options={"xatol": 1e-6})
    T = math.exp(o.x)
    r = {"T_star": T, "dev_T1": nll_bits(Zf, yf), "dev_Tstar": nll_bits(Zf / T, yf), "select_T1": nll_bits(Zs, ys), "select_Tstar": nll_bits(Zs / T, ys),
         "select_entropy_T1": ent_bits(Zs), "select_entropy_Tstar": ent_bits(Zs / T)}
    if ck is not None:
        outc = ck + "-T" if ck.startswith("ckpt/day-") else "ckpt/day-100k-histBC-T"
        if ck not in idx:  # the historical checkpoint: its own source, its own readout
            idx[ck] = {"arm": "BC early-stopped (historical)", "source": ck, "select": r["select_T1"]}
        if not os.path.exists(outc):
            src = idx[ck]["source"]
            pr = np.load(pp)
            q1 = 17
            ckpt.derive(src, outc, note=f"EXPLORATORY daytime 2026-12-01: {ck} with its readout divided by the dev-fitted temperature T* = {T:.6f} (v6/day_temp.py)",
                        readout=W / T, replace={"m": pr[:q1 * q1].reshape(q1, q1), "bb": pr[q1 * q1:q1 * q1 + 4], "qb": pr[q1 * q1 + 4:].reshape(4, q1)})
        mc = qlm.BlockModel(outc)
        got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
        r["engine_select"] = float(got.mean())
        assert abs(r["engine_select"] - r["select_Tstar"]) < 1e-8, (r["engine_select"], r["select_Tstar"])
        idx[outc] = {"arm": idx[ck]["arm"] + f" / T* {T:.4f}", "select": r["select_Tstar"], "engine_select": r["engine_select"], "source": idx[ck]["source"]}
        json.dump(idx, open(IDX, "w"), indent=1)
    out[name] = r
    e.log(f"[TEMP] {name}: T* {T:.4f}; dev {r['dev_T1']:.4f} -> {r['dev_Tstar']:.4f}; select {r['select_T1']:.4f} -> {r['select_Tstar']:.4f}; "
          f"select entropy {r['select_entropy_T1']:.3f} -> {r['select_entropy_Tstar']:.3f}")
json.dump(out, open("docs/tables/explore/day-temp.json", "w"), indent=1)
