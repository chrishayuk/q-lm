"""LEARNING-CURVE-001 section 7.2: classes unseen in training at each N, and what unseen-target
tokens cost the 10k readouts of checks 2-3 (warm start vs W = 0). Log: docs/tables/lcurve-unseen.log.
Prototype status: analysis or report; unseen classes and their cost; uses qlm-block::model."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qexp  # noqa: E402

e = qexp.Exp("100k", "lcurve-unseen")
V1 = len(e.vocab) + 1
fit = np.array([w for s in e.fit for w in s])
sel = np.array([w for s in e.sel for w in s])
for N in (1000, 2000, 5000, 10000, 20000, 40000, 100000):
    un = np.bincount([w for s in e.train[:N] for w in s], minlength=V1) == 0
    e.log(f"{N:>6}: unseen classes {un.sum():5d}/{V1}; dev 0-999 tokens with an unseen target {un[fit].mean():.4f}; select {un[sel].mean():.4f}")
un = np.bincount([w for s in e.train[:10000] for w in s], minlength=V1) == 0
m = un[sel]
for k, p in {"BC warm (ATTENTION-LEARN-003)": "runs/attnlearn3/10k/BC.tok.npy", "BC from W=0 (check 3)": "runs/lcurve/check-10k-d32/BC.tok.npy",
             "U from W=0 (check 2)": "runs/lcurve/check-10k-d32/U.tok.npy"}.items():
    t = np.load(p)
    assert len(t) == len(sel)
    e.log(f"{k}: select {t.mean():.4f}; {m.sum()} unseen-target tokens at {t[m].mean():.2f} bits each = {t[m].sum() / len(t):.4f} of the mean; seen tokens {t[~m].sum() / len(t):.4f}")
for k, p in {"BC warm (ATTENTION-LEARN-003) round 3": "runs/attnlearn3/10k/BC-round3-W.npy", "BC from W=0 round 3": "runs/lcurve/check-10k-d32/BC-round3-W.npy",
             "U from W=0": "runs/lcurve/check-10k-d32/U-W.npy"}.items():
    w = np.load(p)
    b = w[-1] - w[-1].mean()
    e.log(f"{k}: centred bias unseen {b[un].mean():.3f}, seen {b[~un].mean():.3f}; weight-column norm unseen {np.linalg.norm(w[:-1][:, un]):.1f}, seen {np.linalg.norm(w[:-1][:, ~un]):.1f}")
