"""Derive an attention-configured F1 checkpoint with its matched readout refit, and check that the
engine, loading it from disk, reproduces the scores recorded for that configuration.

    <qlm venv python> -E -P -u v6/derive_attention.py SRC OUT RECORDED_TOK.npy '{"selection": ...}'
Prototype status: experiment harness; checkpoint derivation and engine verification; uses qlm-block::model.
"""
import json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt, qexp  # noqa: E402

SRC, OUT, REC, ATT = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
size = SRC.rsplit("-", 1)[-1]
e = qexp.Exp(size, f"derive-{os.path.basename(OUT)}")
qlm = qexp.qlm
m0 = qlm.BlockModel(SRC)
m = m0.with_attention(ATT)
# the matched refit, as in ATTENTION-GAP-001 (revision 1 warm start)
XK0 = np.asarray(m0.states(e.train)[0])
Xtr, ytr = m.states(e.train)
Xf, yf = m.states(e.fit)
Xtr = np.asarray(Xtr)
d = Xtr.shape[1] // 2
scale = float(np.linalg.norm(XK0[:, d:], axis=1).mean() / np.linalg.norm(Xtr[:, d:], axis=1).mean())
W0 = m0.readout().copy()
W0[d:2 * d] *= scale
W, rec = e.fit_linear(Xtr, ytr, Xf, yf, W0, os.path.basename(OUT))
cid = ckpt.derive(SRC, OUT, note=f"attention {json.dumps(ATT, sort_keys=True)}; readout refit (FBLOCK rule, warm start x{scale:.4f})",
                  attention=ATT, readout=W)
mc = qlm.BlockModel(OUT)  # from disk, verified
got = np.concatenate([mc.run(s)["logp"] for s in e.sel]) / -math.log(2)
ref = np.load(REC)
gap = float(np.abs(got - ref).max())
e.log(f"derived {OUT} ({cid[:16]}): attention {mc.attention_config()}; select {got.mean():.6f} vs recorded {ref.mean():.6f}; max per-token gap {gap:.1e}")
assert gap < 1e-9, "the derived checkpoint does not reproduce the recorded scores"
print("REPRODUCED")
