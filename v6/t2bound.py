"""FBLOCK-TRACE-001 T2 diagnostic D5c (plan: "T2 diagnostic D5c"): information against estimation.

On the dev 3000-4999 same-slot sweep only, per key (B, C; G, H with memory): routing from
in-sample (k = 0, k = 5) and cross-fitted (sentence-parity folds, k = 5) per-key estimates, for
two objectives: u (slot-centred utility, ranked and replace-only routes) and g (the realised
gain of the substitution itself; one selective replacement per position, only if estimated
positive), with g's realised gain by key frequency. No fit-sentence data; no confirmation set.

    <qlm venv python> -E -P -u v6/t2bound.py CKPT DIR N
Prototype status: analysis or report; T2 diagnostic D5c: information against estimation; uses qlm-block::model.
"""
import hashlib, json, math, os, sys, time

import numpy as np
import qlm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "..", "v2"))
import ckpt  # noqa: E402
import core  # noqa: E402

CK, DDIR, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
log = lambda *a: print(*a, flush=True)
t00 = time.time()
man, AR, vocab = ckpt.load(CK)
core.setup(DDIR, N)
assert hashlib.sha256(open(os.path.join(DDIR, "vocab.txt"), "rb").read()).hexdigest() == man["data"]["vocab_sha256"]
m = qlm.BlockModel(CK)
cfg = man["config"]
V = len(vocab)
END, START, V2 = V, V + 1, V + 2
eq1, M0, bb0 = AR["eq1"], AR["m"], AR["bb"]
B1, B2, B3 = cfg["bands"]
HAS_MEM = cfg["use_ffn"]
LN2 = math.log(2)
DEC = [[core.wid[w] for w in core.dev[i]] + [END] for i in range(3000, 5000)]
n_dec = sum(len(s) for s in DEC)
log(f"T2 D5c on {cfg['arm']} checkpoint {man['checkpoint_id'][:12]}")


def band(dist):
    return np.where(dist <= B1, 0, np.where(dist <= B2, 1, np.where(dist <= B3, 2, 3)))


PASS = []
for s in DEC:
    o = m.run(s)
    PASS.append({"routes": o["routes"], "mk": np.array([k[0] for k in o["memory_keys"]]) if "memory_keys" in o else None})
e0 = m.evaluate(DEC)
sw = m.slot_sweep(DEC)
S_, P_, K_, J_, LP, BASE = sw["sent"], sw["pos"], sw["slot"], sw["node"], sw["logp"], sw["base"]
OCC = sw["occupant"]
gkey = (S_ * 1000 + P_) * 8 + K_
cut = np.flatnonzero(np.diff(gkey)) + 1
LO, HI = np.r_[0, cut], np.r_[cut, len(gkey)]
U = np.zeros(len(LP))  # slot-centred utility (slots with >= 2 candidates)
UK = np.zeros(len(LP), bool)
for a, b in zip(LO, HI):
    if b - a >= 2:
        U[a:b] = LP[a:b] - LP[a:b].mean()
        UK[a:b] = True
G = LP - BASE  # the substitution's realised gain (0 for the occupant itself)
NOT_OCC = J_ != OCC


def keys(s, p, j):
    cur = np.array([START if pp == 0 else DEC[ss][pp - 1] for ss, pp in zip(s, p)], dtype=np.int64)
    prev = np.array([START if pp < 2 else DEC[ss][pp - 2] for ss, pp in zip(s, p)], dtype=np.int64)
    cand = np.array([DEC[ss][jj] for ss, jj in zip(s, j)], dtype=np.int64)
    bd = band(p - 1 - j).astype(np.int64)
    out = {"band": bd, "cb": cand * 4 + bd, "B": (cur * V2 + cand) * 4 + bd, "C": ((prev * V2 + cur) * V2 + cand) * 4 + bd}
    if HAS_MEM:
        mkt = np.array([PASS[ss]["mk"][pp] for ss, pp in zip(s, p)], dtype=np.int64)
        mkc = np.array([PASS[ss]["mk"][jj + 1] for ss, jj in zip(s, j)], dtype=np.int64)
        out.update(G=(mkt * V2 + cand) * 4 + bd, Hc=mkc * 4 + bd, H=(mkt * 4096 + mkc) * 4 + bd)
    return out


CHAIN = {"B": ["band", "cb", "B"], "C": ["band", "cb", "B", "C"], "G": ["band", "cb", "B", "G"], "H": ["band", "Hc", "H"]}
RK = keys(S_, P_, J_)  # keys of sweep rows
FOLD = S_ % 2


def estimate(kind, vals, use, kshr, qk, qmask=None):
    """Shrunk backoff means of `vals` over rows `use`, looked up for query keys qk. Returns
    (estimates, count of the full key in the estimation rows)."""
    est = np.zeros(len(qk["band"]))
    cnt_full = np.zeros(len(est))
    for lvl in CHAIN[kind]:
        uk, inv = np.unique(RK[lvl][use], return_inverse=True)
        Ssum, Nn = np.bincount(inv, vals[use]), np.bincount(inv).astype(float)
        i = np.minimum(np.searchsorted(uk, qk[lvl]), max(len(uk) - 1, 0))
        hit = uk[i] == qk[lvl] if len(uk) else np.zeros(len(est), bool)
        Sx, Nx = np.where(hit, Ssum[i], 0.0), np.where(hit, Nn[i], 0.0)
        est = (Sx + kshr * est) / (Nx + kshr) if kshr > 0 else np.where(Nx > 0, Sx / np.maximum(Nx, 1), est)
        cnt_full = Nx
    return est, cnt_full


# all (sentence, position, earlier node) pairs at covered positions, for u-routing
ps, pp, pj = [], [], []
for si, s in enumerate(DEC):
    for t in range(2, len(s)):
        if PASS[si]["routes"][t]:
            ps += [si] * (t - 1)
            pp += [t] * (t - 1)
            pj += list(range(t - 1))
ps, pp, pj = np.array(ps), np.array(pp), np.array(pj)
PK = keys(ps, pp, pj)
m0p = np.einsum("ia,ab,ib->i", eq1[np.array([START if p_ == 0 else DEC[s_][p_ - 1] for s_, p_ in zip(ps, pp)])], M0,
                eq1[np.array([DEC[s_][j_] for s_, j_ in zip(ps, pj)])]) + bb0[band(pp - 1 - pj)]
slots0 = sum(len(r) for x in PASS for r in x["routes"])


def u_routing(score):
    ranked = [[list(r) for r in x["routes"]] for x in PASS]
    repl = [[list(r) for r in x["routes"]] for x in PASS]
    key = ps * 1000 + pp
    c = np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(key)]
    for a, b in zip(c[:-1], c[1:]):
        si, t = int(ps[a]), int(pp[a])
        r0 = PASS[si]["routes"][t]
        order = np.lexsort((-pj[a:b], m0p[a:b], score[a:b]))[::-1]
        top = [int(pj[a + i]) for i in order[: len(r0)]]
        ranked[si][t] = [(j, w) for j, (_, w) in zip(top, r0)]
        occ = [j0 for j0, _ in r0]
        new = [j for j in top if j not in occ]
        repl[si][t] = [(j0, w) if j0 in top else (new.pop(0), w) for j0, w in r0]
    er = m.evaluate(DEC, [("explicit", x) for x in ranked])
    ep = m.evaluate(DEC, [("explicit", x) for x in repl])
    return e0["bits"] - er["bits"], e0["bits"] - ep["bits"]


def g_routing(est, cnt):
    """One selective replacement per position: the (slot, node) with the highest positive
    estimate. Realised gain read exactly from the sweep; breakdown by the chosen key's count."""
    pos = S_.astype(np.int64) * 1000 + P_
    cand = NOT_OCC & (est > 0)
    gain, changed = 0.0, 0
    bins = {"1": [0, 0.0], "2-4": [0, 0.0], "5-19": [0, 0.0], "20+": [0, 0.0], "unseen": [0, 0.0]}
    if cand.any():
        idx = np.flatnonzero(cand)
        order = idx[np.lexsort((-est[idx], pos[idx]))]
        first = order[np.r_[True, np.diff(pos[order]) != 0]]
        for i in first:
            gain += G[i]
            changed += 1
            c = cnt[i]
            b = "unseen" if c == 0 else "1" if c == 1 else "2-4" if c < 5 else "5-19" if c < 20 else "20+"
            bins[b][0] += 1
            bins[b][1] += G[i]
    return {"gain_bits": gain / n_dec / LN2, "positions_changed": changed,
            "by_key_count": {k: {"positions": v[0], "gain_bits": v[1] / n_dec / LN2, "mean_nats": (v[1] / v[0]) if v[0] else None} for k, v in bins.items()}}


res = {"arm": cfg["arm"], "checkpoint_id": man["checkpoint_id"], "t0_bits": e0["bits"], "keys": {}}
for kind in ["B", "C"] + (["G", "H"] if HAS_MEM else []):
    t = time.time()
    r = {}
    allr = np.ones(len(LP), bool)
    for nm, kshr in (("in_sample_k0", 0.0), ("in_sample_k5", 5.0)):
        ue, _ = estimate(kind, U, UK, kshr, PK)
        ge, gc = estimate(kind, G, NOT_OCC, kshr, RK)
        rk, rp = u_routing(ue)
        r[nm] = {"u_ranked_gain": rk, "u_replace_only_gain": rp, "g_selective": g_routing(ge, gc)}
    # cross-fitted: each fold's estimates from the other fold
    ue = np.zeros(len(ps))
    ge, gc = np.zeros(len(LP)), np.zeros(len(LP))
    for f in (0, 1):
        qm = (ps % 2) == f
        e_, _ = estimate(kind, U, UK & (FOLD != f), 5.0, {k: v[qm] for k, v in PK.items()})
        ue[qm] = e_
        rm = FOLD == f
        g_, c_ = estimate(kind, G, NOT_OCC & (FOLD != f), 5.0, {k: v[rm] for k, v in RK.items()})
        ge[rm], gc[rm] = g_, c_
    rk, rp = u_routing(ue)
    r["cross_fitted_k5"] = {"u_ranked_gain": rk, "u_replace_only_gain": rp, "g_selective": g_routing(ge, gc)}
    res["keys"][kind] = r
    log(f"{kind}: " + json.dumps(r) + f"; {time.time() - t:.0f}s")
res["seconds"] = time.time() - t00
log("RESULT " + json.dumps(res))
