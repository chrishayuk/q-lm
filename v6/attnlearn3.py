"""QLM-ATTENTION-LEARN-003 (docs/qlm-attention-learn-003-protocol.md): query-dependent bands, s = q M k + bb[band] + q . qb[band];
from ATTENTION-LEARN-002's code:
QLM-ATTENTION-LEARN-001 (docs/qlm-attention-learn-001-protocol.md): learn the relevance (M, bb)
against next-word prediction by local credit through the attention operation (readout frozen),
alternated with the readout refit. Candidates: every earlier word; dense softmax with the
temperature absorbed into (M, bb).

    <qlm venv python> -E -P -u v6/attnlearn.py
Prototype status: mechanism prototype; local attention credit with query-dependent bands q . qb[band] ->
qlm-block::fit::attention and qlm-block::address (qb) (ported from the successor v6/lcurve.py); parity: none
(v6/lcurve.py is the reference).
"""
import json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt, qexp  # noqa: E402

e = qexp.Exp("10k", "attnlearn3-10k")
qlm = qexp.qlm
OUT = "runs/attnlearn3/10k"
os.makedirs(OUT, exist_ok=True)
man, A, _ = ckpt.load("ckpt/fblock-F1-10k")
EQ, EMB = A["eq1"], A["ein"]  # addressing vectors (rows x q1), value rows = embedding (rows x d)
Q1, D = EQ.shape[1], EMB.shape[1]
BANDS = man["config"]["bands"]
START = EMB.shape[0] - 1
band = lambda dist: 0 if dist <= BANDS[0] else 1 if dist <= BANDS[1] else 2 if dist <= BANDS[2] else 3
e.log(f"=== ATTENTION-LEARN-003 10k at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; q1 {Q1}, d {D}, bands {BANDS}")


def pairs(seqs):
    """Flattened (position, query token, candidate token, band) over every earlier word, plus each
    position's current token and target."""
    pos, qt, kt, bd, cur, y = [], [], [], [], [], []
    n = 0
    for s in seqs:
        for t in range(len(s)):
            c = s[t - 1] if t > 0 else START
            cur.append(c)
            y.append(s[t])
            for j in range(t - 1):
                pos.append(n), qt.append(c), kt.append(s[j]), bd.append(band(t - 1 - j))
            n += 1
    return {k: np.array(v) for k, v in dict(pos=pos, q=qt, k=kt, b=bd, cur=cur, y=y).items()} | {"n": n}


DATA = {sp: pairs(sq) for sp, sq in (("train", e.train), ("fit", e.fit), ("sel", e.sel))}
for sp, d_ in DATA.items():
    d_["QK"] = None
e.log("pairs: " + ", ".join(f"{sp} {len(d_['pos'])} over {d_['n']} positions" for sp, d_ in DATA.items()))


def attend(d_, M, bb, qb):
    """Softmax weights per pair and the read per position (pairs are contiguous by position)."""
    Q = EQ[d_["q"]]
    s = ((Q @ M) * EQ[d_["k"]]).sum(1) + bb[d_["b"]] + (Q * qb[d_["b"]]).sum(1)
    if d_.get("starts") is None:
        st = np.flatnonzero(np.r_[True, d_["pos"][1:] != d_["pos"][:-1]]) if len(d_["pos"]) else np.array([], int)
        d_["starts"], d_["segpos"] = st, d_["pos"][st]
    mx = np.full(d_["n"], 0.0)
    if len(s):
        mx[d_["segpos"]] = np.maximum.reduceat(s, d_["starts"])
    ex = np.exp(s - mx[d_["pos"]])
    z = np.bincount(d_["pos"], ex, minlength=d_["n"])
    al = ex / z[d_["pos"]]
    V = EMB[d_["k"]]
    r = np.stack([np.bincount(d_["pos"], al * V[:, c], minlength=d_["n"]) for c in range(D)], 1)
    return al, r


def split(params):
    return params[:Q1 * Q1].reshape(Q1, Q1), params[Q1 * Q1:Q1 * Q1 + 4], params[Q1 * Q1 + 4:].reshape(4, Q1)


def loss_grad(params, d_, W, want_grad=True):
    M, bb, qb = split(params)
    al, r = attend(d_, M, bb, qb)
    WC, WR, b0 = W[:D], W[D:2 * D], W[-1]
    nll, g = 0.0, np.zeros((d_["n"], D))
    for lo in range(0, d_["n"], 4000):
        hi = min(lo + 4000, d_["n"])
        zz = EMB[d_["cur"][lo:hi]] @ WC + r[lo:hi] @ WR + b0
        zz -= zz.max(1, keepdims=True)
        lse = np.log(np.exp(zz).sum(1))
        yy = d_["y"][lo:hi]
        nll -= float((zz[np.arange(hi - lo), yy] - lse).sum())
        if want_grad:
            p = np.exp(zz - lse[:, None])
            p[np.arange(hi - lo), yy] -= 1.0
            g[lo:hi] = p @ WR.T
    if not want_grad:
        return nll / d_["n"]
    a = np.einsum("pd,pd->p", g[d_["pos"]], EMB[d_["k"]])  # utility of reading each candidate
    abar = np.bincount(d_["pos"], al * a, minlength=d_["n"])
    ds = al * (a - abar[d_["pos"]])
    dM = (EQ[d_["q"]] * ds[:, None]).T @ EQ[d_["k"]]
    dbb = np.bincount(d_["b"], ds, minlength=4)
    Qd = EQ[d_["q"]] * ds[:, None]
    dqb = np.stack([np.bincount(d_["b"], Qd[:, c], minlength=4) for c in range(Q1)], 1)
    return nll / d_["n"], np.concatenate([dM.ravel(), dbb, dqb.ravel()]) / d_["n"]


MASK = None  # parameters free to move (1) or held at their start (0)


def step_attention(params0, W, tag):
    """FBLOCK's rule: L-BFGS-B, maxiter 200, dev 0-999 every 10 iterations, best kept, stop after 30."""
    t0 = time.time()
    dev = lambda p: loss_grad(p, DATA["fit"], W, want_grad=False) / math.log(2)
    best, it, hist = [dev(params0), params0.copy(), 0], [0], []
    hist.append(f"0: {best[0]:.4f}")

    class Stop(Exception):
        pass

    def cb(pk):
        it[0] += 1
        if it[0] % 10 == 0:
            b_ = dev(pk)
            hist.append(f"{it[0]}: {b_:.4f}")
            if b_ < best[0] - 1e-5:
                best[:] = [b_, pk.copy(), it[0]]
            elif it[0] - best[2] >= 30:
                raise Stop

    stop = "iteration cap"
    try:
        free = np.flatnonzero(MASK)
        def sub(x):
            p_ = params0.copy()
            p_[free] = x
            return p_
        def fg(x):
            f_, g_ = loss_grad(sub(x), DATA["train"], W)
            return f_, g_[free]
        cbs = lambda x: cb(sub(x))
        res = minimize(fg, params0[free], jac=True, method="L-BFGS-B", callback=cbs, options={"maxiter": 200, "maxcor": 20})
        res.x = sub(res.x)
        stop = str(res.message)
        b_ = dev(res.x)
        if b_ < best[0]:
            best[:] = [b_, res.x.copy(), it[0]]
    except Stop:
        stop = "early stopping (dev 0-999)"
    e.log(f"  {tag} attention step: dev 0-999 {hist[0].split()[-1]} -> {best[0]:.4f} (best at {best[2]}); {stop}; {'; '.join(hist)}; {time.time() - t0:.0f}s")
    return best[1], {"dev_start": float(hist[0].split()[-1]), "dev_bits": best[0], "best_iter": best[2], "stop": stop, "trajectory": hist, "seconds": time.time() - t0}


def states(d_, params):
    _, r = attend(d_, *split(params))
    return np.hstack([EMB[d_["cur"]], r])


def outcome(stop):
    return "early stopping" if stop.startswith("early") else "convergence" if "CONVERGENCE" in stop else "budget" if "LIMIT" in stop or "cap" in stop else "numerical"


# gradient check on dev 0-999 (finite differences along 3 random directions)
_rng = np.random.default_rng(0)
_p = 0.3 * _rng.standard_normal(Q1 * Q1 + 4 + 4 * Q1)
_W = qlm.BlockModel("ckpt/fblock-F1-10k-att-uniform").readout()
_f, _g = loss_grad(_p, DATA["fit"], _W)
for _ in range(3):
    _u = _rng.standard_normal(len(_p))
    _u /= np.linalg.norm(_u)
    _h = 1e-5
    _fd = (loss_grad(_p + _h * _u, DATA["fit"], _W, False) - loss_grad(_p - _h * _u, DATA["fit"], _W, False)) / (2 * _h)
    e.log(f"gradient check: directional {float(_g @ _u):+.8e} vs finite difference {_fd:+.8e}")
    assert abs(_fd - _g @ _u) <= 1e-5 * max(1.0, abs(_fd)), "gradient check failed"
m0 = qlm.BlockModel("ckpt/fblock-F1-10k")
M0, bb0 = m0.relevance()
TAU = json.load(open("docs/tables/attngap-10k-d.json"))["sweep"]["2tau0"]["tau"]
NP = Q1 * Q1 + 4 + 4 * Q1
START_ARMS = {
    "B": (np.zeros(NP), "ckpt/fblock-F1-10k-att-uniform", np.r_[np.zeros(Q1 * Q1 + 4), np.ones(4 * Q1)]),
    "BC": (np.zeros(NP), "ckpt/fblock-F1-10k-att-uniform", np.r_[np.ones(Q1 * Q1), np.zeros(4), np.ones(4 * Q1)]),
}
res = {"tau": TAU, "arms": {}}
for arm, (p0, src, mask) in START_ARMS.items():
    MASK = mask
    W = qlm.BlockModel(src).readout()
    # the starting point reproduces the source checkpoint's dev 0-999 score (the numpy model is the engine's)
    d0 = loss_grad(p0, DATA["fit"], W, want_grad=False) / math.log(2)
    eng = qlm.BlockModel(src).evaluate(e.fit)["bits"]
    e.log(f"{arm}: start dev 0-999 {d0:.6f} (numpy) vs {eng:.6f} (engine, {src})")
    assert abs(d0 - eng) < 1e-6, "the numpy attention does not reproduce the engine"
    params, rounds = p0, []
    for rd in range(1, 4):
        params, ra = step_attention(params, W, f"{arm} round {rd}")
        Xtr, Xf = states(DATA["train"], params), states(DATA["fit"], params)
        W, rb = e.fit_linear(Xtr, DATA["train"]["y"], Xf, DATA["fit"]["y"], W, f"{arm} round {rd} readout")
        rounds.append({"attention": ra, "readout": rb, "dev_bits": rb["dev_fit_bits"], "outcomes": [outcome(ra["stop"]), outcome(rb["stop"])]})
        np.save(f"{OUT}/{arm}-round{rd}-params.npy", params)
        np.save(f"{OUT}/{arm}-round{rd}-W.npy", W)
        e.log(f"{arm} round {rd}: dev 0-999 after readout {rb['dev_fit_bits']:.4f}; outcomes {rounds[-1]['outcomes']}")
    adm = [i for i, r_ in enumerate(rounds) if all(o in ("early stopping", "convergence") for o in r_["outcomes"])]
    best = min(adm, key=lambda i: (round(rounds[i]["dev_bits"], 6), i)) if adm else None
    res["arms"][arm] = {"rounds": rounds, "chosen_round": None if best is None else best + 1}
    e.log(f"{arm}: chosen round {None if best is None else best + 1} (admissible {[i + 1 for i in adm]})")
# scoring through the engine (the learned relevance as a native configuration), then the contrasts
tok = {"U": np.concatenate([qlm.BlockModel("ckpt/fblock-F1-10k-att-uniform").run(s)["logp"] for s in e.sel]) / -math.log(2),
       "CP": np.concatenate([qlm.BlockModel("ckpt/fblock-F1-10k-att-learnU").run(s)["logp"] for s in e.sel]) / -math.log(2),
       "P": np.load("runs/attnlearn2/10k/P.tok.npy")}
for arm, r_ in res["arms"].items():
    if r_["chosen_round"] is None:
        continue
    params = np.load(f"{OUT}/{arm}-round{r_['chosen_round']}-params.npy")
    W = np.load(f"{OUT}/{arm}-round{r_['chosen_round']}-W.npy")
    Mx, bbx, qbx = split(params)
    mm = m0.with_attention({"selection": "all", "weighting": "softmax", "temp": 1.0}).with_relevance(
        np.ascontiguousarray(Mx), [float(x) for x in bbx], np.ascontiguousarray(qbx)).with_readout(np.ascontiguousarray(W))
    tok[arm] = np.concatenate([mm.run(s)["logp"] for s in e.sel]) / -math.log(2)
    np_sel = loss_grad(params, DATA["sel"], W, want_grad=False) / math.log(2)
    e.log(f"{arm}: select {tok[arm].mean():.6f} (engine) vs {np_sel:.6f} (numpy)")
    assert abs(tok[arm].mean() - np_sel) < 1e-6
    np.save(f"{OUT}/{arm}.tok.npy", tok[arm])
    st = [mm.attention(s) for s in e.sel[:500]]
    eff = [p["effective_reads"] for sent in st for t, p in enumerate(sent) if t >= 11]
    res["arms"][arm]["select"] = e.breakdown(tok[arm])
    res["arms"][arm]["qb"] = qbx.tolist()
    res["arms"][arm]["qb_norm_by_band"] = [float(np.linalg.norm(qbx[b])) for b in range(4)]
    res["arms"][arm]["qb_constant_component"] = [float(qbx[b, -1]) for b in range(4)]
    res["arms"][arm]["qb_query_part_norm"] = [float(np.linalg.norm(qbx[b, :-1])) for b in range(4)]
    res["arms"][arm]["effective_reads_10plus_first500"] = float(np.mean(eff))
res["contrasts"] = {}
for a_, b_ in (("B", "P"), ("B", "U"), ("CP", "B"), ("BC", "B"), ("BC", "CP")):
    if a_ in tok:
        c = e.contrast(tok[a_], tok[b_])
        res["contrasts"][f"{a_} - {b_}"] = c
        e.log(f"{a_} - {b_}: {c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] counts {c['counts']}  "
              + " ".join(f"{g_}={v_:+.3f}" for g_, v_ in c["by_group"].items() if g_.startswith("pos")))
res["select_U"], res["select_CP"] = float(tok["U"].mean()), float(tok["CP"].mean())
if "B" in tok:
    res["share_of_CP_gain_recovered_by_B"] = float((tok["U"].mean() - tok["B"].mean()) / (tok["U"].mean() - tok["CP"].mean()))
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(res, open("docs/tables/attnlearn3-10k.json", "w"), indent=1)
e.log("written docs/tables/attnlearn3-10k.json")
