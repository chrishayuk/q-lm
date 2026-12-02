"""FBLOCK-TRACE-001 T3-lite (plan revision 1): can F0's embeddings improve from measured
interventions through the frozen readout?

F0's state is e(current word), so every position with the same current word shares one state and
one logit vector z_a = W e_a + b. The training objective is exactly
    L = - sum_a sum_y c(a, y) log softmax(W e_a + b)_y
over the (current word, next token) counts c, so each intervention is evaluated exactly with one
softmax per word: z' = z + W dx (cheap replay at the output).

One cycle:
1. intervene: for each word a, the candidate moves dx are +/- DELTA on each embedding axis, and
   DELTA toward each of its 8 nearest neighbours; dL is measured over a's training counts;
2. update: apply each word's best improving move (none if no move improves);
3. refit the readout (maximum-likelihood linear softmax, L-BFGS, warm start, early stopping on
   development 0-999);
4. measure held-out bits on development 3000-4999 (the decision partition) and the select split.
Control (--random SEED): each word whose T3-lite move was accepted in that cycle gets a random
axis move of the same size instead (the acceptance pattern is read from a T3-lite log).
Development 7000-8999 is read only with --confirm, once, at the end.

    <qlm venv python> -E -P -u v6/t3lite.py DIR N --embed EMB.npz [--cycles 5] [--delta 0.1] [--random SEED --accept LOG.json] [--confirm]
Prototype status: mechanism prototype; T3-lite embedding moves from measured interventions through the frozen
readout -> not ported; parity: none.
"""
import json, math, os, sys, time

import numpy as np
from scipy.optimize import minimize

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "v2"))
import core  # noqa: E402

args = sys.argv[1:]


def take(flag, default=None):
    if flag in args:
        i = args.index(flag)
        v = args[i + 1]
        del args[i:i + 2]
        return v
    return default


EMB = take("--embed")
CYCLES = int(take("--cycles", "5"))
DELTA = float(take("--delta", "0.1"))
SEED = take("--random")
READOUT_ONLY = "--readout-only" in args  # control: no embedding moves, the same refits
args = [a for a in args if a != "--readout-only"]
ALT = "--alternating" in args  # control: ordinary alternating optimisation (embeddings by L-BFGS with the readout frozen)
args = [a for a in args if a != "--alternating"]
ACCEPT = take("--accept")
OUT = take("--out", "")
CONFIRM = "--confirm" in args
args = [a for a in args if a != "--confirm"]
d_dir, n = args[0], int(args[1])
t0 = time.time()
core.setup(d_dir, n)
V, enc, wid, dev = core.V, core.enc, core.wid, core.dev
END, START, V1 = V, V + 1, V + 1
log = lambda *a: print(*a, flush=True)

E = np.load(EMB)["matrix"].astype(np.float64)[:V]
E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
d = E.shape[1]
first = np.array([s[0] for s in enc if s])
st = E[first].mean(0)
Ein = np.vstack([E, np.zeros((1, d)), st / np.linalg.norm(st)])  # words, END (never an input), START

# (current, next) counts
cur = np.concatenate([np.r_[START, s] for s in enc])
nxt = np.concatenate([np.r_[s, END] for s in enc])
rows = np.unique(cur)
ridx = {a: i for i, a in enumerate(rows)}
Cnt = np.zeros((len(rows), V1))
np.add.at(Cnt, (np.array([ridx[a] for a in cur]), nxt), 1.0)
Ntr = Cnt.sum()


def dev_counts(lo, hi):
    c, y = [], []
    for i in range(lo, hi):
        ids = [wid[w] for w in dev[i]]
        c.append(np.r_[START, ids])
        y.append(np.r_[ids, END])
    return np.concatenate(c), np.concatenate(y)


DFc, DFy = dev_counts(0, 1000)       # readout early stopping
DDc, DDy = dev_counts(3000, 5000)    # the decision partition
DSc, DSy = dev_counts(1000, 3000)    # select split (reported)


def bits(W, Em, c, y):
    z = Em[c] @ W[:-1] + W[-1]
    z -= z.max(1, keepdims=True)
    return float(-np.mean((z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))) / math.log(2)))


def fit_readout(Em, W0):
    X = Em[rows]

    def nll(wf):
        W = wf.reshape(d + 1, V1)
        z = X @ W[:-1] + W[-1]
        z -= z.max(1, keepdims=True)
        lz = np.log(np.exp(z).sum(1, keepdims=True))
        lp = z - lz
        P = np.exp(lp)
        G = P * Cnt.sum(1, keepdims=True) - Cnt
        return float(-np.sum(Cnt * lp)) / Ntr, np.vstack([X.T @ G, G.sum(0)[None, :]]).ravel() / Ntr

    best = [bits(W0, Em, DFc, DFy), W0.ravel().copy(), 0]
    it = [0]

    class Stop(Exception):
        pass

    def cb(wk):
        it[0] += 1
        if it[0] % 10 == 0:
            b = bits(wk.reshape(d + 1, V1), Em, DFc, DFy)
            if b < best[0] - 1e-5:
                best[:] = [b, wk.copy(), it[0]]
            elif it[0] - best[2] >= 30:
                raise Stop

    try:
        res = minimize(nll, W0.ravel(), jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 400, "maxcor": 20})
        b = bits(res.x.reshape(d + 1, V1), Em, DFc, DFy)
        if b < best[0]:
            best[:] = [b, res.x.copy(), it[0]]
    except Stop:
        pass
    return best[1].reshape(d + 1, V1), it[0]


def row_loss(z, c):
    z = z - z.max(-1, keepdims=True)
    return -(c * (z - np.log(np.exp(z).sum(-1, keepdims=True)))).sum(-1)


W, its = fit_readout(Ein, np.zeros((d + 1, V1)))
hist = []
SOFTMAX = [0]  # row-softmax evaluations spent on refinement (the compute budget)


def report(cyc, moved, extra=""):
    r = {"cycle": cyc, "moved": int(moved), "train": None, "decision": bits(W, Ein, DDc, DDy), "select": bits(W, Ein, DSc, DSy)}
    hist.append(r)
    log(f"cycle {cyc}: moved {moved} words{extra}; decision (dev 3000-4999) {r['decision']:.4f} bits; select (dev 1000-2999) {r['select']:.4f}; {time.time() - t0:.0f}s")


log(f"T3-lite{' random control seed ' + SEED if SEED else ''}{' alternating-optimisation control' if ALT else ''}: {n} sentences, d {d}, delta {DELTA}; readout fitted in {its} iterations")
report(0, 0)
acc_log = json.load(open(ACCEPT)) if ACCEPT else None
accepted_all = []
rng = np.random.default_rng(int(SEED) if SEED else 0)
for cyc in range(1, CYCLES + 1):
    X = Ein[rows]
    Z = X @ W[:-1] + W[-1]
    base = row_loss(Z, Cnt)
    En = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    newE = Ein.copy()
    accepted = []
    if READOUT_ONLY:
        pass
    elif SEED is None and not ALT:
        Wd = W[:-1]  # d x V1
        for i, a in enumerate(rows):
            if a == START:
                continue
            nb = np.argsort(-(En @ En[i]))[1:9]
            cands = [s_ * DELTA * np.eye(d)[k] for k in range(d) for s_ in (1, -1)]
            for j in nb:
                v = X[j] - X[i]
                nv = np.linalg.norm(v)
                if nv > 1e-12:
                    cands.append(DELTA * v / nv)
            Dx = np.array(cands)
            Zc = Z[i][None, :] + Dx @ Wd  # z' = z + W dx
            SOFTMAX[0] += len(Dx)
            dl = row_loss(Zc, Cnt[i][None, :]) - base[i]
            k = int(np.argmin(dl))
            if dl[k] < -1e-9:
                newE[a] = Ein[a] + Dx[k]
                accepted.append(int(a))
    elif ALT:
        Wd, bW = W[:-1], W[-1]
        nz = np.array([a != START for a in rows])
        X0 = X[nz]
        Cz = Cnt[nz]

        def f_e(xf):
            Xe = xf.reshape(-1, d)
            z = Xe @ Wd + bW
            z -= z.max(1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(1, keepdims=True))
            G = np.exp(lp) * Cz.sum(1, keepdims=True) - Cz
            return float(-np.sum(Cz * lp)) / Ntr, (G @ Wd.T).ravel() / Ntr

        res = minimize(f_e, X0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 50, "maxcor": 20})
        SOFTMAX[0] += res.nfev * len(X0)
        Xn = res.x.reshape(-1, d)
        for a, x in zip(rows[nz], Xn):
            newE[a] = x
            accepted.append(int(a))
    else:
        for a in acc_log[cyc - 1]:
            k = rng.integers(d)
            newE[a] = Ein[a] + rng.choice((-1, 1)) * DELTA * np.eye(d)[k]
            accepted.append(int(a))
    accepted_all.append(accepted)
    Ein = newE
    W, its = fit_readout(Ein, W)
    report(cyc, len(accepted), f" (readout refit {its} iterations; refinement compute so far {SOFTMAX[0]:,} row softmaxes)")
if OUT:
    json.dump({"history": hist, "accepted": accepted_all}, open(OUT, "w"))
    json.dump(accepted_all, open(OUT.replace(".json", ".acc.json"), "w"))
gains = [hist[0]["decision"] - h["decision"] for h in hist]
mono = all(hist[i]["decision"] < hist[i - 1]["decision"] for i in range(1, len(hist)))
log(f"total decision gain {gains[-1]:+.4f} bits over {CYCLES} cycles; falls every cycle: {mono}")
if CONFIRM:
    Dc, Dy = dev_counts(7000, 9000)
    log(f"CONFIRM (dev 7000-8999, read once): {bits(W, Ein, Dc, Dy):.4f} bits")
