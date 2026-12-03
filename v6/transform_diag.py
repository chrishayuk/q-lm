"""EXPLORATORY (2026-12-03): QLM-TRANSFORM-001 stage 0 diagnostics (docs/qlm-transform-001-design.md). No model is fitted.
Development data only: the readout split (training) and dev 0-999. Select and confirm5 are never read.

Base: the frozen FR (COOP-ATTN-001: cooperative attention step + readout refit) at TDCELL=10k or 100k, its state
x = [e; r; H1; K4] and its readout. Setup is coop_attn.py's (the same normalisers, HMM, projections, reads).

1. Where FR's dev loss sits, by population: retrieval-eligible (target earlier in the sentence), novel bigrams (the
   (current word, target) pair never occurs in the readout split, both words seen), target-frequency bands on the
   readout split (top 50, 51-500, rarer, unseen, END), and position <= 4 / > 4.
2. Residual headroom of a discrete context key k (held-out predictive cross-entropy with smoothing and backoff; NOT an
   upper bound on what a mechanism keyed on k can achieve, and not a lower bound either):
     on the readout split, c(k, y) = target counts and m(k, y) = sum of FR's predicted P(y | i) over positions i with key k;
     the corrected predictor is  P'(y | i) ∝ P_FR(y | i) * ((c(k_i, y) + beta) / (m(k_i, y) + beta)) ** w,
   i.e. FR multiplied by the smoothed ratio of what happened to what FR expected in that context, backing off to FR
   (ratio 1) as the counts thin out. (beta, w) is chosen from a fixed grid on one half of dev 0-999 (stories split by
   parity of the story id) and scored on the other half, and vice versa (two-fold cross-fitting); every dev token is
   scored by parameters chosen without it. Reported: cross-fitted bits minus FR, overall and by population, with a
   paired story bootstrap (10,000 resamples, rng 0) over dev stories.
   Keys (all causal: functions of the current word and of earlier words only):
     attention-free:  w (current word), s (current word's top HMM state), f (top state of the HMM's next-state
                      forecast post(cur) A), km-eH1 (k-means on [e; H1])
     after attention: rs (top state of the attended static role sum_j a_j T[k_j]), s x rs (M2's key), s x f, w x rs,
                      km-er (k-means on [e; r]: F3's key), km-full (k-means on [e; r; H1; K4]: M1's key), km-rK4
     capacity controls (CC, same key sizes, information removed; causal): s x rs with rs permuted among positions with
                      the same s; km-full with assignments permuted among positions with the same current word.
   k-means: Lloyd, 25 iterations from k-means++ seeding (rng 0) on 60,000 readout-split positions (standardised
   columns); every position assigned to the nearest centroid.
Usage: TDCELL=10k|100k python3 v6/transform_diag.py. Output docs/tables/explore/transform-diag-{cell}.json.
Prototype status: diagnostic; numpy; no fitted parameters beyond the two-number (beta, w) cross-fitted grid choice."""
import hashlib, json, os, sys, time

import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = os.environ.get("TDCELL", "10k")
os.environ["COOPCELL"] = CELL
T0 = time.time()
sys.argv = [os.path.join(HERE, "coop_attn.py"), "tdiag"]
G2 = {"__file__": os.path.join(HERE, "coop_attn.py"), "__name__": "coop_defs"}
src = open(os.path.join(HERE, "coop_attn.py")).read().split('\nif STAGE == "check":')[0]
exec(compile(src, os.path.join(HERE, "coop_attn.py"), "exec"), G2)
DATA, SRC, H, K, P, H1RAW, NORM, EMB, D, V1, e, avg_after, post_ro = (G2[k] for k in (
    "DATA", "SRC", "H", "K", "P", "H1RAW", "NORM", "EMB", "D", "V1", "e", "avg_after", "post_ro"))
attend_np, split, state = G2["attend_np"], G2["split"], G2["state"]
EXTRA = os.environ.get("TD_EXTRA") == "1"
OUT = f"docs/tables/explore/transform-diag-{CELL}{'-extra' if EXTRA else ''}.json"
pFR = np.load(f"runs/explore/coop{CELL}-FR-p.npy")
WFR = np.load(f"runs/explore/coop{CELL}-FR-W.npy")
coop = json.load(open(f"docs/tables/explore/coop-attn-{CELL}.json"))
res = {"note": __doc__.split("\n")[0], "cell": CELL, "manifest": G2["MAN"],
       "FR": {f"{x}_sha256": hashlib.sha256(open(f"runs/explore/coop{CELL}-FR-{x}.npy", "rb").read()).hexdigest() for x in ("p", "W")}}
save = lambda: (json.dump(res, open(OUT + ".tmp", "w"), indent=1), os.replace(OUT + ".tmp", OUT))  # noqa: E731
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)  # noqa: E731


def offsets(k):
    return np.r_[0, np.cumsum([len(s) for s in SRC[k]])]


def cur_post(k):
    """The HMM forward posterior after the current word (zeros at the sentence's first position), as H1's input."""
    if k == "ro":
        tp = post_ro
    else:
        tp = np.vstack([np.asarray(H.forward(s)[0]) for s in SRC[k]])
    off = offsets(k)
    out = np.zeros_like(tp)
    for a, b in zip(off[:-1], off[1:]):
        out[a + 1:b] = tp[a:b - 1]
    return out


def att_role(k):
    """sum_j a_j T[k_j] (K-dim, unprojected) under FR's attention."""
    d_ = DATA[k]
    al, _ = attend_np(d_, *split(pFR))
    return np.stack([np.bincount(d_["pos"], al * avg_after[d_["k"], c], minlength=d_["n"]) for c in range(K)], 1)


SPL = ("ro", "fit")
X = {k: state(k, pFR)[1] for k in SPL}
Y = {k: DATA[k]["y"] for k in SPL}
CUR = {k: DATA[k]["cur"] for k in SPL}
POS = {k: np.concatenate([np.arange(len(s)) for s in SRC[k]]) for k in SPL}
HP = {k: cur_post(k) for k in SPL}
RR = {k: att_role(k) for k in SPL}
log("states", {k: X[k].shape for k in SPL})


def logits(Xk):
    return Xk @ WFR[:-1] + WFR[-1]


def logsm(Z):
    Z = Z - Z.max(1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


LPd = logsm(logits(X["fit"]))
fr_tok = -LPd[np.arange(len(Y["fit"])), Y["fit"]] / np.log(2)
res["FR"].update(dev_bits=float(fr_tok.mean()), dev_bits_recorded=coop["arms"]["FR"]["dev_bits"])
log("FR dev", fr_tok.mean(), "recorded", coop["arms"]["FR"]["dev_bits"])
assert abs(fr_tok.mean() - coop["arms"]["FR"]["dev_bits"]) < 1e-6

# ---- populations on dev 0-999
END = int(SRC["fit"][0][-1])
assert all(int(s[-1]) == END for s in SRC["fit"])
cnt = np.bincount(Y["ro"], minlength=V1)
rank = np.empty(V1, int)
rank[np.argsort(-cnt, kind="stable")] = np.arange(V1)
bg = set(zip(CUR["ro"].tolist(), Y["ro"].tolist()))
yd, cd = Y["fit"], CUR["fit"]
elig = np.zeros(len(yd), bool)
i = 0
for s in SRC["fit"]:
    for t, w in enumerate(s):
        elig[i] = int(w) != END and int(w) in set(int(x) for x in s[:t])
        i += 1
cntc = np.bincount(CUR["ro"], minlength=max(V1, int(CUR["ro"].max()) + 1))
novel = np.array([cntc[c] > 0 and cnt[y] > 0 and (c, y) not in bg for c, y in zip(cd.tolist(), yd.tolist())]) & (yd != END)
POPS = {"all": np.ones(len(yd), bool), "retrieval-eligible": elig, "not eligible": ~elig, "novel bigram": novel,
        "freq top50": (rank[yd] < 50) & (yd != END), "freq 51-500": (rank[yd] >= 50) & (rank[yd] < 500) & (yd != END),
        "freq rarer (seen)": (rank[yd] >= 500) & (cnt[yd] > 0) & (yd != END), "freq unseen": cnt[yd] == 0, "END": yd == END,
        "pos <= 4": POS["fit"] <= 4, "pos > 4": POS["fit"] > 4}
res["populations"] = {g: {"tokens": int(m.sum()), "share": float(m.mean()), "FR_bits": float(fr_tok[m].mean()) if m.any() else None,
                          "share_of_FR_loss": float(fr_tok[m].sum() / fr_tok.sum())} for g, m in POPS.items()}
log(json.dumps(res["populations"]))

sid = np.array([int(x) for x in open("data/ts/dev.txt.story")][:1000])
sid_tok = np.repeat(sid, [len(s) for s in SRC["fit"]])
HALF = sid_tok % 2  # two-fold: choose on one half, score the other
ug, inv = np.unique(sid_tok, return_inverse=True)
BOOT = np.random.default_rng(0).integers(0, len(ug), size=(10000, len(ug)))
SC = np.bincount(inv).astype(float)


def boot(d):
    s_ = np.bincount(inv, d, minlength=len(ug))[BOOT].sum(1) / SC[BOOT].sum(1)
    return [float(d.mean()), float(np.quantile(s_, 0.025)), float(np.quantile(s_, 0.975))]


# ---- keys
def top(A, empty):
    k = A.argmax(1)
    k[A.sum(1) <= 0] = empty
    return k


S = {k: top(HP[k], K) for k in SPL}
RS = {k: top(RR[k], K) for k in SPL}
F = {k: top(HP[k] @ H.A, K) for k in SPL}


def kmeans(name, cols, kk):
    rng = np.random.default_rng(0)
    Z = {k: X[k][:, cols] for k in SPL}
    mu, sd = Z["ro"].mean(0), Z["ro"].std(0) + 1e-9
    Z = {k: ((v - mu) / sd).astype(np.float32) for k, v in Z.items()}
    sub = Z["ro"][rng.choice(len(Z["ro"]), min(60000, len(Z["ro"])), replace=False)]
    C = [sub[rng.integers(len(sub))]]  # k-means++
    d2 = ((sub - C[0]) ** 2).sum(1)
    for _ in range(kk - 1):
        C.append(sub[rng.choice(len(sub), p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((sub - C[-1]) ** 2).sum(1))
    C = np.array(C)

    def assign(A):
        out = np.empty(len(A), int)
        for a in range(0, len(A), 20000):
            B = A[a:a + 20000]
            out[a:a + 20000] = ((B ** 2).sum(1)[:, None] - 2 * B @ C.T + (C ** 2).sum(1)[None]).argmin(1)
        return out
    for _ in range(25):
        lab = assign(sub)
        for j in range(kk):
            m = lab == j
            if m.any():
                C[j] = sub[m].mean(0)
    log("kmeans", name, kk)
    return {k: assign(Z[k]) for k in SPL}


cE, cR, cH, cK = np.arange(D), np.arange(D, 2 * D), np.arange(2 * D, 2 * D + 32), np.arange(2 * D + 32, 2 * D + 64)
KEYS = {"w": CUR, "s": S, "f": F,
        "rs": RS,
        "s x rs": {k: S[k] * (K + 1) + RS[k] for k in SPL},
        "s x f": {k: S[k] * (K + 1) + F[k] for k in SPL},
        "w x rs": {k: CUR[k] * (K + 1) + RS[k] for k in SPL}}
KM_N = int(os.environ.get("TD_KM", "1024"))
KEYS[f"km{KM_N}-eH1"] = kmeans("eH1", np.r_[cE, cH], KM_N)
KEYS[f"km{KM_N}-er"] = kmeans("er", np.r_[cE, cR], KM_N)
KEYS[f"km{KM_N}-full"] = kmeans("full", np.r_[cE, cR, cH, cK], KM_N)
KEYS[f"km{KM_N}-rK4"] = kmeans("rK4", np.r_[cR, cK], KM_N)
KEYS["km256-full"] = kmeans("full256", np.r_[cE, cR, cH, cK], 256)


def permute_within(key, group, seed):
    """Capacity control: permute key values among positions sharing `group` (causal: no target information)."""
    out = {}
    for j, k in enumerate(SPL):
        rng = np.random.default_rng(seed + j)
        kv, g = key[k].copy(), group[k]
        o = np.argsort(g, kind="stable")
        gs = g[o]
        b = np.r_[0, np.flatnonzero(np.diff(gs)) + 1, len(gs)]
        for a, c in zip(b[:-1], b[1:]):
            idx = o[a:c]
            kv[idx] = key[k][idx][rng.permutation(c - a)]
        out[k] = kv
    return out


KEYS["CC: s x rs, rs permuted within s"] = {k: S[k] * (K + 1) + v for k, v in permute_within(RS, S, 11).items()}
KEYS[f"CC: km{KM_N}-full permuted within w"] = permute_within(KEYS[f"km{KM_N}-full"], CUR, 13)
if EXTRA:  # TD_EXTRA=1: the follow-up pass (lower beta grid, 2048 centroids, pairwise combinations)
    KEYS["km2048-full"] = kmeans("full2048", np.r_[cE, cR, cH, cK], 2048)
    KEYS = {k: KEYS[k] for k in ("w", "s x rs", f"km{KM_N}-full", f"km{KM_N}-rK4", "km2048-full")}
GROUP = {"w": "attention-free", "s": "attention-free", "f": "attention-free", f"km{KM_N}-eH1": "attention-free"}

# ---- c (counts) and m (FR's expected counts) on the readout split, for the keys that occur in dev
MAPS = {}
for name, kv in KEYS.items():
    u = np.unique(kv["fit"])
    MAPS[name] = (u, np.searchsorted(u, kv["fit"]), np.searchsorted(u, kv["ro"]), np.isin(kv["ro"], u))
C_ = {n: np.zeros((len(m[0]), V1), np.float32) for n, m in MAPS.items()}
M_ = {n: np.zeros((len(m[0]), V1), np.float32) for n, m in MAPS.items()}
n_ro = len(Y["ro"])
for a in range(0, n_ro, 20000):
    sl = slice(a, min(a + 20000, n_ro))
    Pc = np.exp(logsm(logits(X["ro"][sl]))).astype(np.float32)
    for n, (u, kd, kr, ok) in MAPS.items():
        okc, krc, yc = ok[sl], kr[sl], Y["ro"][sl]
        rows = np.flatnonzero(okc)
        oh = sparse.csr_matrix((np.ones(len(rows), np.float32), (krc[rows], rows)), shape=(len(u), len(okc)))
        M_[n] += oh @ Pc
        np.add.at(C_[n], (krc[okc], yc[okc]), 1.0)
log("counts done")

BETAS = (0.1, 0.25, 0.5, 2.0, 8.0) if EXTRA else (0.5, 2.0, 8.0, 32.0)
WS = (0.25, 0.5, 0.75, 1.0)
res["grid"] = {"beta": BETAS, "w": WS, "folds": "dev stories by parity of story id; choose on one, score the other"}
res["keys"] = {}
yi = np.arange(len(yd))
for n, (u, kd, kr, ok) in MAPS.items():
    tb = {}
    for b in BETAS:
        LR_ = (np.log(C_[n] + b) - np.log(M_[n] + b))[kd]
        for w in WS:
            Z = LPd + w * LR_
            Z -= Z.max(1, keepdims=True)
            tb[(b, w)] = -(Z[yi, yd] - np.log(np.exp(Z).sum(1))) / np.log(2)
    xf = np.empty(len(yd))
    chosen = {}
    for h in (0, 1):
        tr = HALF == h
        best = min(tb, key=lambda bw: tb[bw][tr].mean())
        chosen[f"chosen on half {h}"] = best
        xf[~tr] = tb[best][~tr]
    d = xf - fr_tok
    r = {"group": GROUP.get(n, "control" if n.startswith("CC") else "after attention"), "distinct_keys_in_dev": int(len(u)),
         "readout-split positions covered": float(ok.mean()), "median train count of dev key": float(np.median(C_[n].sum(1)[kd])),
         **{k: [float(x) for x in v] for k, v in chosen.items()}, "cross-fitted dev bits": float(xf.mean()),
         "minus FR [95% story bootstrap]": boot(d),
         "by population (minus FR)": {g: float(d[m].mean()) for g, m in POPS.items() if m.any()}}
    res["keys"][n] = r
    log(f"{n:40s} {r['minus FR [95% story bootstrap]']} elig {r['by population (minus FR)']['retrieval-eligible']:+.4f} "
        f"novel {r['by population (minus FR)']['novel bigram']:+.4f} keys {len(u)}")
    save()
if EXTRA:
    # pairwise products P' ∝ P_FR rho1^w1 rho2^w2, each rho at its key's cross-fitted beta; (w1, w2) cross-fitted on a grid
    res["combinations"] = {}
    for n1, n2 in (("s x rs", f"km{KM_N}-full"), ("s x rs", f"km{KM_N}-rK4"), (f"km{KM_N}-full", "w"), ("s x rs", "km2048-full")):
        LRs = []
        for n in (n1, n2):
            b = res["keys"][n]["chosen on half 0"][0]
            LRs.append((np.log(C_[n] + b) - np.log(M_[n] + b))[MAPS[n][1]])
        tb = {}
        for w1 in (0.25, 0.5, 0.75, 1.0):
            for w2 in (0.0, 0.25, 0.5, 0.75, 1.0):
                Z = LPd + w1 * LRs[0] + w2 * LRs[1]
                Z -= Z.max(1, keepdims=True)
                tb[(w1, w2)] = -(Z[yi, yd] - np.log(np.exp(Z).sum(1))) / np.log(2)
        xf = np.empty(len(yd))
        ch = {}
        for h in (0, 1):
            best = min(tb, key=lambda bw: tb[bw][HALF == h].mean())
            ch[f"chosen (w1, w2) on half {h}"] = best
            xf[HALF != h] = tb[best][HALF != h]
        d = xf - fr_tok
        res["combinations"][f"{n1} + {n2}"] = {**ch, "minus FR [95% story bootstrap]": boot(d),
                                              "by population (minus FR)": {g: float(d[m].mean()) for g, m in POPS.items() if m.any()}}
        log(f"{n1} + {n2}", res["combinations"][f"{n1} + {n2}"]["minus FR [95% story bootstrap]"], ch)
        save()
res["seconds"] = time.time() - T0
save()
log("done")
