"""FBLOCK-TRACE-001 T2: learning attention routes from measured read utility (plan, T2 section).

Frozen: the embeddings, the readout (the evaluator) and the baseline map. Only routing changes.
Base: F1 (embeddings + attention) with the maximum-likelihood readout, built by v6/fblock.py's
own code (executed up to the end of learning).

One cycle:
1. measure, on training positions, for every earlier node j the value of including it at the
   read budget TOP: v_j = L(without j) - L(with j). A node not selected is swapped in for the
   weakest selected read (or added if fewer than TOP are selected) at the selected reads' mean
   weight. Exact through the frozen readout: z' = z + W_r dr.
2. refit relevance (bilinear M + band bias) by least squares to v_j; rescale so that the mean
   selected score matches the original's (read mass held comparable: routing, not magnitude).
3. re-address; evaluate with the readout frozen.
Control: --shuffle SEED (v_j permuted across pairs before each refit).

    <qlm venv python> -E -P -u v6/t2.py DIR N --embed EMB.npz [--cycles 4] [--fit-sents 5000] [--shuffle SEED] [--qualify] [--confirm]
Prototype status: mechanism prototype; T2 route learning from measured read utility (least-squares relevance refit)
-> not ported (the engine provides slot_sweep/replay in qlm-block::trace); parity: none.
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
QUAL = "--qualify" in a
CONF = "--confirm" in a
a = [x for x in a if x not in ("--qualify", "--confirm")]
sys.argv = [os.path.join(here, "fblock.py")] + a + ["--arm", "F1", "--readout", "ml"]
src = open(os.path.join(here, "fblock.py")).read()
G = {"__name__": "t2", "__file__": os.path.join(here, "fblock.py")}
exec(compile(src[: src.index("t_learn = time.time()")], "fblock.py", "exec"), G)
log, Ein, Eq1, d, TOP, BANDS = G["log"], G["Ein"], G["Eq1"], G["d"], G["TOP"], G["BANDS"]
enc, dev, wid, END, START, V1 = G["enc"], G["dev"], G["wid"], G["END"], G["START"], G["V1"]
Wml = G["W_ml"]
Wc, Wr, bz = Wml[:d], Wml[d:2 * d], Wml[-1]  # readout blocks: current embedding, read
t0 = time.time()


def bandv(dist):
    return np.where(dist <= BANDS[0], 0, np.where(dist <= BANDS[1], 1, np.where(dist <= BANDS[2], 2, 3)))


def scores(seq, M, bb):
    L = len(seq)
    cur = np.r_[START, seq[:-1]]
    S = (Eq1[cur] @ M) @ Eq1[seq].T
    tt, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    return S + bb[bandv(tt - 1 - jj)], cur


def route(Srow, t):
    """Selected (j, alpha) at position t: S2's rule (top TOP earlier nodes with s > 0)."""
    sel = sorted([(-Srow[j], j) for j in range(t - 1) if Srow[j] > 0])[:TOP]
    z = sum(-v for v, _ in sel) + 1.0
    return [(j, -v / z) for v, j in sel]


def states(seq, M, bb):
    seq = np.asarray(seq)
    S, cur = scores(seq, M, bb)
    r = np.zeros((len(seq), d))
    for t in range(2, len(seq)):
        for j, al in route(S[t], t):
            r[t] += al * Ein[seq[j]]
    return Ein[cur], r


def lsm(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def _mass(seq, M, bb):
    S, _ = scores(np.asarray(seq), M, bb)
    return [sum(al for _, al in route(S[t], t)) for t in range(2, len(seq))]


def evaluate(lo, hi, M, bb):
    tot, n, cov, mass = 0.0, 0, 0, 0.0
    for i in range(lo, hi):
        seq = np.array([wid[w] for w in dev[i]] + [END])
        ce, r = states(seq, M, bb)
        lp = lsm(ce @ Wc + r @ Wr + bz)
        tot -= lp[np.arange(len(seq)), seq].sum()
        n += len(seq)
        cov += int(np.sum(np.any(r != 0, axis=1)))
        mass += float(np.sum(_mass(seq, M, bb)))
    evaluate.mass = mass / n
    return tot / n / math.log(2), cov / n


def measure(M, bb, check=False):
    """(features, v) for every (t, j) on the fit sentences; v exact through the frozen readout."""
    X, Y, worst, KD = [], [], 0.0, []
    for s in enc[:FITS]:
        seq = np.array(list(s) + [END])
        L = len(seq)
        if L < 3:
            continue
        S, cur = scores(seq, M, bb)
        ce, r = Ein[cur], np.zeros((L, d))
        sels = [route(S[t], t) if t >= 2 else [] for t in range(L)]
        for t in range(2, L):
            for j, al in sels[t]:
                r[t] += al * Ein[seq[j]]
        z = ce @ Wc + r @ Wr + bz
        lp0 = lsm(z)[np.arange(L), seq]
        for t in range(2, L):
            sel = dict(sels[t])
            mean_al = np.mean(list(sel.values())) if sel else 0.25
            weakest = min(sel, key=lambda j: (sel[j], -j)) if len(sel) >= TOP else None
            dr = np.zeros((t - 1, d))
            sign = np.ones(t - 1)
            kind = np.zeros(t - 1, np.int8)  # 0 remove, 1 swap in, 2 add
            for j in range(t - 1):
                if j in sel:  # remove j
                    dr[j] = -sel[j] * Ein[seq[j]]
                    sign[j] = -1.0  # v = L(without) - L(with) = lp(with) - lp(without)
                    kind[j] = 0
                elif weakest is not None:  # swap j in for the weakest
                    dr[j] = sel[weakest] * (Ein[seq[j]] - Ein[seq[weakest]])
                    kind[j] = 1
                else:  # add j at the mean selected weight
                    dr[j] = mean_al * Ein[seq[j]]
                    kind[j] = 2
            lp1 = lsm(z[t][None, :] + dr @ Wr)[:, seq[t]]
            v = np.where(sign < 0, lp0[t] - lp1, lp1 - lp0[t])  # value of including j
            if check and t == L - 1:  # explicit re-run of the state for one candidate
                j = 0
                r2 = r[t] + dr[j]
                lpx = lsm((ce[t] @ Wc + r2 @ Wr + bz)[None, :])[0, seq[t]]
                worst = max(worst, abs(lpx - lp1[j]))
            js = np.arange(t - 1)
            X.append(np.hstack([(Eq1[cur[t]][None, :, None] * Eq1[seq[js]][:, None, :]).reshape(t - 1, -1), np.eye(4)[bandv(t - 1 - js)]]))
            Y.append(v)
            KD.append(kind)
    measure.kinds = np.concatenate(KD)
    return np.vstack(X), np.concatenate(Y), worst


def refit(X, y, M_ref, bb_ref):
    P = X.shape[1]
    XtX = X.T @ X
    w = np.linalg.solve(XtX + 1e-3 * np.trace(XtX) / P * np.eye(P), X.T @ y)
    M, bb = w[:-4].reshape(M_ref.shape), w[-4:]
    # rescale: the mean selected (top-TOP positive) score on the fit sentences matches the reference's
    def mean_sel(M_, bb_):
        vals = []
        for s in enc[:500]:
            seq = np.array(list(s) + [END])
            S, _ = scores(seq, M_, bb_)
            for t in range(2, len(seq)):
                row = S[t, : t - 1]
                vals += sorted(row[row > 0], reverse=True)[:TOP]
        return np.mean(vals) if vals else 1.0
    c = mean_sel(M_ref, bb_ref) / max(mean_sel(M, bb), 1e-12)
    return M * c, bb * c


M, bb = G["M"].copy(), G["bb"].copy()
M0, bb0 = M.copy(), bb.copy()
rng = np.random.default_rng(int(SHUF) if SHUF else 0)
b0d, c0 = evaluate(3000, 5000, M, bb)
m0 = evaluate.mass  # the decision partition's mass, captured before the select split overwrites it
b0s, _ = evaluate(1000, 3000, M, bb)
log(f"T2{' shuffled-credit control seed ' + SHUF if SHUF else ''}: cycle 0 (F1 as fitted): decision {b0d:.4f} bits, select {b0s:.4f}, read coverage {c0:.1%}, read mass per position {m0:.3f} (decision partition)")
if QUAL:
    _, _, worst = measure(M, bb, check=True)
    log(f"qualification: fast z + W_r dr against an explicit re-run of the state, worst log-probability difference {worst:.1e}; {'QUALIFIED' if worst < 1e-9 else 'FAILED'}")
    sys.exit(0 if worst < 1e-9 else 1)
for cyc in range(1, CYCLES + 1):
    X, y, _ = measure(M, bb)
    y_meas = y.copy()  # the measured utility (kept for reporting under the shuffled control too)
    if SHUF:
        y = rng.permutation(y)
    M, bb = refit(X, y, M0, bb0)
    bd, cv = evaluate(3000, 5000, M, bb)
    md = evaluate.mass
    bs, _ = evaluate(1000, 3000, M, bb)
    kinds = measure.kinds
    by_kind = "; ".join(f"{nm} n {int(np.sum(kinds == k))} mean {y_meas[kinds == k].mean():+.4f} positive {np.mean(y_meas[kinds == k] > 0):.1%}"
                        for k, nm in ((0, "remove"), (1, "swap in"), (2, "add")) if np.any(kinds == k))
    log(f"  measured credit by intervention (the measured utility{'; the refit used it shuffled' if SHUF else ''}): {by_kind}")
    log(f"cycle {cyc}: {len(y)} measured (node, earlier node) values, mean {y_meas.mean():+.4f}, positive {np.mean(y_meas > 0):.1%}; read mass per position {md:.3f} (decision); "
        f"decision {bd:.4f} ({b0d - bd:+.4f}), select {bs:.4f} ({b0s - bs:+.4f}), read coverage {cv:.1%}; {time.time() - t0:.0f}s")
log(f"T2 total decision gain {b0d - bd:+.4f} bits over {CYCLES} cycles")
if CONF:
    bc0, _ = evaluate(7000, 9000, M0, bb0)
    bc, _ = evaluate(7000, 9000, M, bb)
    log(f"CONFIRM (dev 7000-8999, read once): T0 {bc0:.4f}, this arm {bc:.4f} ({bc0 - bc:+.4f})")

if GEN_N:
    import json
    inv = {i: w for w, i in wid.items()}
    rng_g = np.random.default_rng(1)
    with open(f"{GEN_PATH}-topp1.0.txt", "w") as f, open(f"{GEN_PATH}-topp1.0.meta.jsonl", "w") as mf:
        f.write(f"# T2{' shuffled ' + SHUF if SHUF else ''} final checkpoint ({CYCLES} cycles); frozen readout; seed 1; top-p 1.0\n")
        for k in range(GEN_N):
            sent = []
            while len(sent) < 40:
                seq = np.array(sent + [END])  # states at the last position depend only on sent
                ce, r = states(seq, M, bb)
                p = np.exp(lsm((ce[-1] @ Wc + r[-1] @ Wr + bz)[None, :])[0])
                w_ = int(rng_g.choice(V1, p=p / p.sum()))
                if w_ == END:
                    break
                sent.append(w_)
            f.write(f"\n## story {k + 1}\n\n" + " ".join(inv[x] for x in sent) + "\n")
            mf.write(json.dumps({"story": k + 1, "sentence": 1, "tokens": len(sent), "stopped": "end" if len(sent) < 40 else "cap"}) + "\n")
    log(f"generated {GEN_N} sentences: {GEN_PATH}-topp1.0.txt")
