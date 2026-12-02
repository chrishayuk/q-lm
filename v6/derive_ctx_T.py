"""EXPLORATORY (overnight 2026-12-02, generation diagnostics): dev-fitted temperatures for the 10k contextual-role
engine checkpoints of v6/derive_ctx.py, the matched sampling control (v6/day_temp.py's method). States come from the
native engine (BlockModel.states, role block included; build QLM_REPR = the engine/ctx-roles build, merged as qlm
743e45d); T* minimises dev 0-999 bits of [x, 1] W / T; ckpt/ctx10k-<arm>-T holds W / T* (everything else as the source
checkpoint) and is checked through the engine against the numpy reference on select (max per-token gap < 1e-8).
Usage: python3 v6/derive_ctx_T.py ARM [ARM...].
Index: docs/tables/ctx10k-ckpts.json, key "temperature".
Prototype status: experiment harness; dev-fitted temperatures for role-block checkpoints; uses qlm-block::model."""
import json, math, os, sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt, qexp  # noqa: E402

qlm = qexp.qlm
e = qexp.Exp("10k", "derive-ctx-T")
IDX = "docs/tables/ctx10k-ckpts.json"
idx = json.load(open(IDX))
tem = idx.setdefault("temperature", {})


def bits(Z, y):
    Z = Z - Z.max(1, keepdims=True)
    return (np.log(np.exp(Z).sum(1)) - Z[np.arange(len(y)), y]) / math.log(2)


for arm in sys.argv[1:]:
    src = f"ckpt/ctx10k-{arm}"
    out = src + "-T"
    W = ckpt.load(src)[1]["w"]
    mc = qlm.BlockModel(src)
    Xf, yf = mc.states([list(s) for s in e.fit])
    Xs, ys = mc.states([list(s) for s in e.sel])
    Zf = np.hstack([np.asarray(Xf), np.ones((len(yf), 1))]) @ W
    Zs = np.hstack([np.asarray(Xs), np.ones((len(ys), 1))]) @ W
    yf, ys = np.asarray(yf), np.asarray(ys)
    o = minimize_scalar(lambda lt: float(bits(Zf * math.exp(-lt), yf).mean()), bounds=(-1.0, 1.0), method="bounded", options={"xatol": 1e-6})
    T = math.exp(o.x)
    if not os.path.exists(out):
        ckpt.derive(src, out, note=f"EXPLORATORY overnight 2026-12-02: {src} with its readout divided by the dev-fitted T* = {T:.6f} (v6/derive_ctx_T.py)", readout=W / T)
    ref = bits(Zs / T, ys)
    got = np.concatenate([qlm.BlockModel(out).run(list(s))["logp"] for s in e.sel]) / -math.log(2)
    gap = float(np.abs(got - ref).max())
    assert gap < 1e-8, gap
    tem[arm] = {"checkpoint": out, "T_star": T, "dev_T1": float(bits(Zf, yf).mean()), "dev_Tstar": float(bits(Zf / T, yf).mean()),
                "select_T1": float(bits(Zs, ys).mean()), "select_Tstar": float(ref.mean()), "engine_select_Tstar": float(got.mean()), "max_token_gap": gap,
                "source_complete_fit": arm not in ("K2@10", "H1@30")}
    json.dump(idx, open(IDX, "w"), indent=1)
    print(arm, json.dumps(tem[arm]), flush=True)
