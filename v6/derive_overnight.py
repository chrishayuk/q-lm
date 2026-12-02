"""Checkpoint the overnight 1k models and check the engine reproduces their per-token select scores (exploratory).
  ckpt/explore-1k-BCcoop        cooperative BC (attention learned against the block-penalised readout), untied
  ckpt/explore-1k-BCcoop-tied   the same attention, soft-tied readout (lam_t = lam_R = 3e-5)
Prototype status: experiment harness; checkpoint derivation and engine verification; uses qlm-block::model."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt, qexp  # noqa: E402
e = qexp.Exp("100k", "derive-overnight")
qlm = qexp.qlm
p = np.load("runs/explore/coop-3e-05-r1-p.npy")
q1 = 17
M, bb, qb = p[:q1 * q1].reshape(q1, q1), p[q1 * q1:q1 * q1 + 4], p[q1 * q1 + 4:].reshape(4, q1)
for out, W, tok in (("ckpt/explore-1k-BCcoop", np.load("runs/explore/coop-3e-05-r1-W.npy"), np.load("runs/explore/coop-3e-05.tok.npy")),
                    ("ckpt/explore-1k-BCcoop-tied", np.load("runs/explore/combo-tied-W.npy"), np.load("runs/explore/combo-tied.tok.npy"))):
    if not os.path.exists(out):
        ckpt.derive("ckpt/fblock-F1-1k", out, note=f"EXPLORATORY overnight 2026-12-01: {os.path.basename(out)} (v6/explore_coop.py, explore_combo.py)",
                    attention={"selection": "all", "weighting": "softmax", "temp": 1.0}, readout=W, replace={"m": M, "bb": bb}, add={"qb": qb})
    mc = qlm.BlockModel(out)
    got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
    gap = float(np.abs(got - tok).max())
    e.log(f"{out}: engine select {got.mean():.6f}; numpy {tok.mean():.6f}; max per-token gap {gap:.1e}")
    assert gap < 1e-8
print("REPRODUCED")

# 10k: the penalised BC (one round), explore_tie10k.py
p10 = np.load("runs/explore/t10-BC-p.npy")
M, bb, qb = p10[:q1 * q1].reshape(q1, q1), p10[q1 * q1:q1 * q1 + 4], p10[q1 * q1 + 4:].reshape(4, q1)
out = "ckpt/explore-10k-BC-pen"
if not os.path.exists(out):
    ckpt.derive("ckpt/fblock-F1-10k", out, note="EXPLORATORY overnight 2026-12-01: 10k penalised BC, one round (v6/explore_tie10k.py)",
                attention={"selection": "all", "weighting": "softmax", "temp": 1.0}, readout=np.load("runs/explore/t10-BC-W.npy"), replace={"m": M, "bb": bb}, add={"qb": qb})
mc = qlm.BlockModel(out)
got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
tok = np.load("runs/explore/t10-BC.tok.npy")
gap = float(np.abs(got - tok).max())
e.log(f"{out}: engine select {got.mean():.6f}; numpy {tok.mean():.6f}; max per-token gap {gap:.1e}")
assert gap < 1e-8
print("REPRODUCED 10k")
