"""FBLOCK-TRACE-001 T2 revision 1 (plan: "T2 revision 1, approved with a correction").

Frozen: the embeddings, the readout (the evaluator) and the baseline map. Only routing changes.
Base: F1 (embeddings + attention), or with --arm F3 the full block (the memory f([e_cur; r]) frozen
and re-run on every substituted read), with the maximum-likelihood readout, built by v6/fblock.py's
own code (executed up to the end of learning), as in v6/t2.py (v0, kept unchanged).

Matched slots: at each position T0's route fixes the read count k and the weights a_1 >= ... >= a_k.
The learned relevance ranks the earlier nodes (no threshold); the top k fill the slots in rank
order, at T0's weights. Read count, mass and coverage equal T0's by construction.

One cycle:
1. measure (same-slot substitutions): for each slot s (weight a_s, occupant o_s) and every
   candidate j not occupying another slot, u(s, j) = log p(y | slot s holds j), exact through the
   frozen readout (z' = z + W_r a_s (e_j - e_o)); centred on the slot's candidate mean.
2. refit relevance (bilinear M + band bias) by weighted least squares to the centred values
   (a pair's target: its mean centred value over the slots it was measured in; weight: that count).
3. re-route; evaluate with the readout frozen.
Control: --shuffle SEED (targets permuted across pairs before each refit; weights stay with features).
Confirmation: dev 9000-10999 (fresh for revision 1), read once with --confirm.

    <qlm venv python> -E -P -u v6/t2r1.py DIR N --embed EMB.npz [--cycles 4] [--fit-sents 5000] [--shuffle SEED] [--qualify] [--confirm] [--gen N --gen-path P]
Prototype status: mechanism prototype; matched-slot routing and same-slot utility measurement -> qlm-block::route
(Policy::Matched), qlm-block::trace (slot_sweep, replay); the T2r1 relevance refit is not ported; parity: reference
for engine python/tests/test_block_parity.py.
"""
import math, os, sys, time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
a = sys.argv[1:]


def take(flag, default=None):
    if flag in a:
        i = a.index(flag)
        v = a[i + 1]
        del a[i:i + 2]
        return v
    return default


CYCLES = int(take("--cycles", "4"))
GEN_N = int(take("--gen", "0"))
GEN_PATH = take("--gen-path", "")
FITS = int(take("--fit-sents", "5000"))
SHUF = take("--shuffle")
ARM = take("--arm", "F1")  # F1 [e_cur; r] or F3 [e_cur; r; f([e_cur; r])] (memory frozen)
assert ARM in ("F1", "F3")
QUAL = "--qualify" in a
CONF = "--confirm" in a
CONF_LO, CONF_HI = 9000, 11000
a = [x for x in a if x not in ("--qualify", "--confirm")]
sys.argv = [os.path.join(here, "fblock.py")] + a + ["--arm", ARM, "--readout", "ml"]
src = open(os.path.join(here, "fblock.py")).read()
G = {"__name__": "t2r1", "__file__": os.path.join(here, "fblock.py")}
exec(compile(src[: src.index("t_learn = time.time()")], "fblock.py", "exec"), G)
log, Ein, Eq1, d, TOP, BANDS = G["log"], G["Ein"], G["Eq1"], G["d"], G["TOP"], G["BANDS"]
enc, dev, wid, END, START, V1 = G["enc"], G["dev"], G["wid"], G["END"], G["START"], G["V1"]
Wml = G["W_ml"]
Wc, Wr, bz = Wml[:d], Wml[d:2 * d], Wml[-1]  # readout blocks: current embedding, read
Wf, ffn = (Wml[2 * d:3 * d], G["ffn"]) if ARM == "F3" else (None, None)  # transformation block (F3)
M0, bb0 = G["M"].copy(), G["bb"].copy()
t0 = time.time()


def bandv(dist):
    return np.where(dist <= BANDS[0], 0, np.where(dist <= BANDS[1], 1, np.where(dist <= BANDS[2], 2, 3)))


def scores(seq, M, bb):
    L = len(seq)
    cur = np.r_[START, seq[:-1]]
    S = (Eq1[cur] @ M) @ Eq1[seq].T
    tt, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    return S + bb[bandv(tt - 1 - jj)], cur


def route0(Srow, t):
    """T0's rule (S2): top TOP earlier nodes with s > 0, alpha = s / (sum s + 1); sorted by score."""
    sel = sorted([(-Srow[j], j) for j in range(t - 1) if Srow[j] > 0])[:TOP]
    z = sum(-v for v, _ in sel) + 1.0
    return [(j, -v / z) for v, j in sel]


def routes(seq, M, bb):
    """Matched-slot routes: T0's slot weights, filled by the learned relevance's top-k (rank order)."""
    S0, cur = scores(seq, M0, bb0)
    S, _ = scores(seq, M, bb)
    out = [[] for _ in range(len(seq))]
    t0_ = [[] for _ in range(len(seq))]
    for t in range(2, len(seq)):
        r0 = route0(S0[t], t)
        t0_[t] = r0
        if not r0:
            continue
        order = sorted(range(t - 1), key=lambda j: (-S[t, j], j))[: len(r0)]
        out[t] = [(j, al) for j, (_, al) in zip(order, r0)]
    return out, t0_, cur


def read(seq, sel):
    r = np.zeros((len(seq), d))
    for t, s in enumerate(sel):
        for j, al in s:
            r[t] += al * Ein[seq[j]]
    return r


def zlog(ce, r):
    """Readout logits for rows (ce, r); under F3 the frozen memory is re-run on [ce; r]."""
    z = ce @ Wc + r @ Wr + bz
    return z + ffn(np.hstack([ce, r])) @ Wf if ARM == "F3" else z


def lsm(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def evaluate(lo, hi, M, bb):
    tot, n, cov, mass, reads, slots, changed = 0.0, 0, 0, 0.0, 0, 0, 0
    for i in range(lo, hi):
        seq = np.array([wid[w] for w in dev[i]] + [END])
        sel, sel0, cur = routes(seq, M, bb)
        r = read(seq, sel)
        lp = lsm(zlog(Ein[cur], r))
        tot -= lp[np.arange(len(seq)), seq].sum()
        n += len(seq)
        cov += sum(1 for s in sel if s)
        mass += sum(al for s in sel for _, al in s)
        reads += sum(len(s) for s in sel)
        for s, s0 in zip(sel, sel0):
            slots += len(s0)
            changed += sum(1 for (j, _), (j0, _) in zip(s, s0) if j != j0)
    evaluate.stats = dict(cov=cov / n, mass=mass / n, reads=reads / n, changed=changed / max(slots, 1))
    return tot / n / math.log(2)


def measure(M, bb, check=False):
    """(features, centred target, weight) per (position, earlier node) on the fit sentences."""
    X, Y, W, worst, spread = [], [], [], 0.0, []
    for s in enc[:FITS]:
        seq = np.array(list(s) + [END])
        L = len(seq)
        if L < 3:
            continue
        sel, _, cur = routes(seq, M, bb)
        ce, r = Ein[cur], read(seq, sel)
        for t in range(2, L):
            if not sel[t]:
                continue
            occ = [j for j, _ in sel[t]]
            acc, cnt = np.zeros(t - 1), np.zeros(t - 1)
            DR, IDX = [], []
            for si, (o, al) in enumerate(sel[t]):
                cand = [j for j in range(t - 1) if j == o or j not in occ]
                if len(cand) < 2:
                    continue
                cand = np.array(cand)
                DR.append(al * (Ein[seq[cand]] - Ein[seq[o]][None, :]))
                IDX.append((cand, si))
            if not DR:
                continue
            R2 = r[t][None, :] + np.vstack(DR)
            u = lsm(zlog(np.repeat(ce[t][None, :], len(R2), 0), R2))[:, seq[t]]
            k = 0
            for cand, si in IDX:
                uu = u[k:k + len(cand)]
                k += len(cand)
                c = uu - uu.mean()
                acc[cand] += c
                cnt[cand] += 1
                spread.append(uu.std())
                if check and t == L - 1:  # explicit re-run of the state with the last candidate in this slot
                    j = cand[-1]
                    sel2 = [list(x) for x in sel]
                    sel2[t][si] = (j, sel[t][si][1])
                    r2 = read(seq, sel2)
                    lpx = lsm(zlog(ce[t][None, :], r2[t][None, :]))[0, seq[t]]
                    worst = max(worst, abs(lpx - uu[-1]))
            js = np.nonzero(cnt)[0]
            X.append(np.hstack([(Eq1[cur[t]][None, :, None] * Eq1[seq[js]][:, None, :]).reshape(len(js), -1), np.eye(4)[bandv(t - 1 - js)]]))
            Y.append(acc[js] / cnt[js])
            W.append(cnt[js])
    measure.spread = float(np.mean(spread))
    return np.vstack(X), np.concatenate(Y), np.concatenate(W), worst


def refit(X, y, w):
    P = X.shape[1]
    XtX = (X * w[:, None]).T @ X
    sol = np.linalg.solve(XtX + 1e-3 * np.trace(XtX) / P * np.eye(P), X.T @ (w * y))
    return sol[:-4].reshape(M0.shape), sol[-4:]  # selection is by rank: no rescaling


M, bb = M0.copy(), bb0.copy()
rng = np.random.default_rng(int(SHUF) if SHUF else 0)
b0d = evaluate(3000, 5000, M, bb)
st0 = evaluate.stats
b0s = evaluate(1000, 3000, M, bb)
tag = f" {ARM}" + (f" shuffled-credit control seed {SHUF}" if SHUF else "")
log(f"T2r1{tag}: cycle 0 ({ARM} as fitted, matched slots = T0): decision {b0d:.4f} bits, select {b0s:.4f}; "
    f"reads per position {st0['reads']:.3f}, read mass {st0['mass']:.4f}, coverage {st0['cov']:.1%}, slots changed {st0['changed']:.1%}")
if QUAL:
    _, _, _, worst = measure(M, bb, check=True)
    ok = worst < 1e-9 and st0["changed"] == 0.0
    log(f"qualification: same-slot fast value against an explicit re-run of the state, worst log-probability difference {worst:.1e}; "
        f"cycle 0 slots changed {st0['changed']:.1%} (must be 0); {'QUALIFIED' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)
for cyc in range(1, CYCLES + 1):
    X, y, w, _ = measure(M, bb)
    y_meas = y.copy()
    if SHUF:
        y = rng.permutation(y)
    M, bb = refit(X, y, w)
    bd = evaluate(3000, 5000, M, bb)
    sd = evaluate.stats
    bs = evaluate(1000, 3000, M, bb)
    log(f"cycle {cyc}: {len(y)} (position, node) targets from {int(w.sum())} same-slot comparisons{'; the refit used them shuffled' if SHUF else ''}; "
        f"centred credit: mean |target| {np.abs(y_meas).mean():.4f}, within-slot spread {measure.spread:.4f}; "
        f"reads {sd['reads']:.3f} (T0 {st0['reads']:.3f}), mass {sd['mass']:.4f} (T0 {st0['mass']:.4f}), coverage {sd['cov']:.1%} (T0 {st0['cov']:.1%}), "
        f"slots changed from T0 {sd['changed']:.1%}; decision {bd:.4f} ({b0d - bd:+.4f}), select {bs:.4f} ({b0s - bs:+.4f}); {time.time() - t0:.0f}s")
log(f"T2r1{tag} total decision gain {b0d - bd:+.4f} bits over {CYCLES} cycles")
if CONF:
    bc0 = evaluate(CONF_LO, CONF_HI, M0, bb0)
    bc = evaluate(CONF_LO, CONF_HI, M, bb)
    log(f"CONFIRM (dev {CONF_LO}-{CONF_HI - 1}, fresh for revision 1, read once): T0 {bc0:.4f}, this arm {bc:.4f} ({bc0 - bc:+.4f})")

if GEN_N:
    import json
    inv = {i: w_ for w_, i in wid.items()}
    rng_g = np.random.default_rng(1)
    with open(f"{GEN_PATH}-topp1.0.txt", "w") as f, open(f"{GEN_PATH}-topp1.0.meta.jsonl", "w") as mf:
        f.write(f"# T2r1 {ARM}{' shuffled ' + SHUF if SHUF else ''} final checkpoint ({CYCLES} cycles); matched slots; frozen readout; seed 1; top-p 1.0\n")
        for k in range(GEN_N):
            sent = []
            while len(sent) < 40:
                seq = np.array(sent + [END])  # the state at the last position depends only on sent
                sel, _, cur = routes(seq, M, bb)
                r = read(seq, sel)
                p = np.exp(lsm(zlog(Ein[cur[-1]][None, :], r[-1][None, :]))[0])
                w_ = int(rng_g.choice(V1, p=p / p.sum()))
                if w_ == END:
                    break
                sent.append(w_)
            f.write(f"\n## story {k + 1}\n\n" + " ".join(inv[x] for x in sent) + "\n")
            mf.write(json.dumps({"story": k + 1, "sentence": 1, "tokens": len(sent), "stopped": "end" if len(sent) < 40 else "cap"}) + "\n")
    log(f"generated {GEN_N} sentences: {GEN_PATH}-topp1.0.txt")
