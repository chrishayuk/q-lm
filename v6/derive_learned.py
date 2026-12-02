"""Checkpoint an ATTENTION-SCALE-001 learned-attention arm (relevance M, bb, qb and its readout W from
the arm's chosen round) and check that the engine, loading it from disk, reproduces the recorded
select scores.

    <qlm venv python> -E -P -u v6/derive_learned.py SRC OUT PARAMS.npy W.npy RECORDED_TOK.npy NOTE
Prototype status: experiment harness; checkpoint derivation and engine verification; uses qlm-block::model.
"""
import math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt, qexp  # noqa: E402

SRC, OUT, PAR, WP, REC, NOTE = sys.argv[1:7]
size = SRC.rsplit("-", 1)[-1]
e = qexp.Exp(size, f"derive-{os.path.basename(OUT)}")
qlm = qexp.qlm
ATT = {"selection": "all", "weighting": "softmax", "temp": 1.0}
p, W = np.load(PAR), np.load(WP)
q1 = int(round((-4 + math.sqrt(16 + 4 * (p.size - 4))) / 2))  # p = q1^2 + 4 + 4 q1
assert q1 * q1 + 4 + 4 * q1 == p.size, p.size
M, bb, qb = p[:q1 * q1].reshape(q1, q1), p[q1 * q1:q1 * q1 + 4], p[q1 * q1 + 4:].reshape(4, q1)
cid = ckpt.derive(SRC, OUT, note=NOTE, attention=ATT, readout=W, replace={"m": M, "bb": bb}, add={"qb": qb})
mc = qlm.BlockModel(OUT)  # from disk, verified
got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
ref = np.load(REC)
gap = float(np.abs(got - ref).max())
e.log(f"derived {OUT} ({cid[:16]}): attention {mc.attention_config()}; select {got.mean():.6f} vs recorded {ref.mean():.6f}; max per-token gap {gap:.1e}")
assert gap < 1e-9, "the derived checkpoint does not reproduce the recorded scores"
print("REPRODUCED")
