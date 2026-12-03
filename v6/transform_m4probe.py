"""EXPLORATORY (2026-12-03): QLM-TRANSFORM-001 stage 0, the M4 information probe (docs/qlm-transform-001-design.md,
advisor amendment 4). Development data only (readout split, dev 0-999); select and confirm5 are never read.

Question: H1 = (h P - mu) s, with h the HMM forward posterior after the current word and P the 32-column SVD projection.
The proposed next-role forecast M4 = h A P is another linear map of the same h, so [H1; M4] W = h (P W1 + A P W2): any
gain is either grammatical anticipation or the recovery of directions of h that P discards. The probe separates them by
adding, to the FROZEN FR predictor, one block at a time:
  M4        (h A P), 32 columns
  M4-CC     (h A~ P) with A~ = A with its rows permuted (a shuffled transition matrix; causal), 32 columns
  wider-H1  h U[:, 32:] S[32:]: the SVD components P drops (the rest of the rank), same construction as P
  full-h    h itself, K = 257 columns (the information reference: everything a linear map of h can carry)
  full-hA   h A, 257 columns
Each block Z is standardised on the readout split and enters as a log-linear correction to FR's logits:
  P'(y | i) ∝ P_FR(y | i) exp(Z_i B_y),   B (k x V) fitted by L-BFGS on a 60,000-position random subsample of the readout
  split (rng 0), mean NLL + lam ||B||^2, lam in {1e-1, 3e-2, 1e-2, 3e-3}
  (warm-started down the grid), at most 150 iterations. (A first run with lam in {1e-4, 1e-3} on 30,000 positions
  overfitted, both worse than FR on dev; stopped after its first block; log runs/explore/tdiag/m4probe-10k-run1-lam-too-small.log.)
FR's own readout stays frozen: this measures the extra information the block carries beyond FR (a block-only probe), not
what a joint refit would give. lam is chosen on one half of dev 0-999 (stories by parity of story id) and scored on the
other, and vice versa. Reported: cross-fitted dev bits minus FR, by population, story bootstrap (10,000, rng 0).
Usage: TDCELL=10k python3 v6/transform_m4probe.py. Output docs/tables/explore/transform-m4probe-{cell}.json.
Prototype status: diagnostic; numpy/scipy; the fitted corrections are discarded."""
import json, os, sys, time

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = os.environ.get("TDCELL", "10k")
os.environ["COOPCELL"] = CELL
T0 = time.time()
sys.argv = [os.path.join(HERE, "coop_attn.py"), "tprobe"]
G2 = {"__file__": os.path.join(HERE, "coop_attn.py"), "__name__": "coop_defs"}
exec(compile(open(os.path.join(HERE, "coop_attn.py")).read().split('\nif STAGE == "check":')[0], os.path.join(HERE, "coop_attn.py"), "exec"), G2)
DATA, SRC, H, K, P, D, V1, post_ro, state, U_, S_ = (G2[k] for k in ("DATA", "SRC", "H", "K", "P", "D", "V1", "post_ro", "state", "U_", "S_"))
OUT = f"docs/tables/explore/transform-m4probe-{CELL}.json"
pFR, WFR = np.load(f"runs/explore/coop{CELL}-FR-p.npy"), np.load(f"runs/explore/coop{CELL}-FR-W.npy")
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)  # noqa: E731


def cur_post(k):
    tp = post_ro if k == "ro" else np.vstack([np.asarray(H.forward(s)[0]) for s in SRC[k]])
    off = np.r_[0, np.cumsum([len(s) for s in SRC[k]])]
    out = np.zeros_like(tp)
    for a, b in zip(off[:-1], off[1:]):
        out[a + 1:b] = tp[a:b - 1]
    return out


def logsm(Z):
    Z = Z - Z.max(1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


rng = np.random.default_rng(0)
SUB = np.sort(rng.choice(DATA["ro"]["n"], min(60000, DATA["ro"]["n"]), replace=False))
HP = {"ro": cur_post("ro")[SUB], "fit": cur_post("fit")}
Y = {"ro": DATA["ro"]["y"][SUB], "fit": DATA["fit"]["y"]}
LP = {"ro": logsm(state("ro", pFR)[1][SUB] @ WFR[:-1] + WFR[-1]), "fit": logsm(state("fit", pFR)[1] @ WFR[:-1] + WFR[-1])}
fr_tok = -LP["fit"][np.arange(len(Y["fit"])), Y["fit"]] / np.log(2)
log("FR dev", fr_tok.mean())
Aperm = H.A[np.random.default_rng(5).permutation(K)]
rk = int((S_ > 1e-9 * S_[0]).sum())
BLOCKS = {"M4 (h A P)": lambda h: h @ H.A @ P, "M4-CC (h A~ P, rows of A permuted)": lambda h: h @ Aperm @ P,
          f"wider-H1 (h U[:, 32:{rk}] S)": lambda h: h @ (U_[:, 32:rk] * S_[32:rk]), "full-h (K)": lambda h: h, "full-hA (K)": lambda h: h @ H.A}
sid = np.array([int(x) for x in open("data/ts/dev.txt.story")][:1000])
sid_tok = np.repeat(sid, [len(s) for s in SRC["fit"]])
HALF = sid_tok % 2
ug, inv = np.unique(sid_tok, return_inverse=True)
BOOT = np.random.default_rng(0).integers(0, len(ug), size=(10000, len(ug)))
SC = np.bincount(inv).astype(float)
END = int(SRC["fit"][0][-1])
cnt = np.bincount(DATA["ro"]["y"], minlength=V1)
bg = set(zip(DATA["ro"]["cur"].tolist(), DATA["ro"]["y"].tolist()))
yd, cd = Y["fit"], DATA["fit"]["cur"]
novel = np.array([cnt[y] > 0 and (c, y) not in bg for c, y in zip(cd.tolist(), yd.tolist())]) & (yd != END)
POS = np.concatenate([np.arange(len(s)) for s in SRC["fit"]])
POPS = {"all": np.ones(len(yd), bool), "novel bigram": novel, "pos <= 4": POS <= 4, "pos > 4": POS > 4}


def boot(d):
    s_ = np.bincount(inv, d, minlength=len(ug))[BOOT].sum(1) / SC[BOOT].sum(1)
    return [float(d.mean()), float(np.quantile(s_, 0.025)), float(np.quantile(s_, 0.975))]


def fit(Z, lam, b0=None):
    n, k = Z.shape
    Yi = np.arange(n)

    def fg(b):
        B = b.reshape(k, V1)
        L = LP["ro"] + Z @ B
        L -= L.max(1, keepdims=True)
        E = np.exp(L)
        Ssum = E.sum(1)
        f = -(L[Yi, Y["ro"]] - np.log(Ssum)).mean() + lam * (b @ b)
        G = E / Ssum[:, None]
        G[Yi, Y["ro"]] -= 1
        return f, (Z.T @ G / n).ravel() + 2 * lam * b
    r = minimize(fg, np.zeros(k * V1) if b0 is None else b0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 150})
    return r.x.reshape(k, V1), r


res = {"note": __doc__.split("\n")[0], "cell": CELL, "FR_dev_bits": float(fr_tok.mean()), "subsample": int(len(SUB)), "blocks": {}}
for name, fn in BLOCKS.items():
    Zr = fn(HP["ro"])
    mu, sd = Zr.mean(0), Zr.std(0) + 1e-9
    Zr, Zd = (Zr - mu) / sd, (fn(HP["fit"]) - mu) / sd
    tb, info = {}, {}
    B = None
    for lam in (1e-1, 3e-2, 1e-2, 3e-3):
        B, r = fit(Zr, lam, B)
        L = LP["fit"] + Zd @ B
        tb[lam] = -logsm(L)[np.arange(len(yd)), yd] / np.log(2)
        info[str(lam)] = {"iterations": int(r.nit), "message": str(r.message), "dev_bits": float(tb[lam].mean())}
        log(name, lam, info[str(lam)])
    xf = np.empty(len(yd))
    for h in (0, 1):
        best = min(tb, key=lambda l_: tb[l_][HALF == h].mean())
        xf[HALF != h] = tb[best][HALF != h]
    d = xf - fr_tok
    res["blocks"][name] = {"columns": int(Zr.shape[1]), "fits": info, "minus FR [95% story bootstrap]": boot(d),
                           "by population (minus FR)": {g: float(d[m].mean()) for g, m in POPS.items()}}
    log(name, res["blocks"][name]["minus FR [95% story bootstrap]"])
    json.dump(res, open(OUT, "w"), indent=1)
res["seconds"] = time.time() - T0
json.dump(res, open(OUT, "w"), indent=1)
log("done")
