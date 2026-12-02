"""QLM-FBLOCK v0: an embedding-native block (docs/qlm-embed-001-plan.md, revision 2).

Words appear only at input (embeddings) and output (the readout). No n-grams, class models, HMM,
context keys or lexical conjunction counts; no neural networks, no backpropagation. Every stage is
closed-form statistical estimation, fitted on the outputs of the stages it consumes:

1. input: e(w), learned SVD embeddings (rows normalised); START a learned mean vector.
2. baseline map: z_hat = A [e_cur; 1] (ridge), the next token's embedding predicted from the current.
3. attention: s(t, j) = [q_cur; 1]^T M [k_j; 1] + band bias (top-DQ dimensions), M by least squares
   to the embedding-space target (e(y) - z_hat) . e(w_j); S2's addressing (top TOP earlier nodes
   with s > 0, alpha = s / (sum s + 1)); value: the read embedding r = sum alpha_j e(w_j).
4. transformation: a key-value memory: keys = k-means centroids over the input u; output
   f = sum_c w_c v_c over the SOFT nearest keys; v_c = the mean residual target of its positions.
5. state x = [e_cur; r; f] (residual-stream blocks kept separate; the readout's linear map acts
   as each block's output projection).
6. readout: shared-covariance Gaussian discriminant, P(y | x) ∝ exp(a (u_y . x + b_y) + c log pi_y),
   then the scalars (a, c) by Newton on development 0-999.

Arms: F0 [e_cur]; F1 [e_cur; r]; F2 [e_cur; f(e_cur)]; F3 [e_cur; r; f([e_cur; r])]; --random.

    <qlm venv python> -E -P -u v6/fblock.py DIR N --arm F3 --embed EMB.npz [--random] [--generate 1000 --gen-out P] [--qualify]
Prototype status: mechanism prototype; FBLOCK block: band addressing, damped routing, weighted read, k-means memory,
linear readout -> qlm-block (model and its stage modules); its fitting is not ported; parity: reference for engine
python/tests/test_block_parity.py.
"""
import json, math, os, sys, time

import numpy as np
from sklearn.cluster import MiniBatchKMeans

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


ARM = take("--arm", "F3")
EMB = take("--embed")
GEN = int(take("--generate", "0"))
GEN_OUT = take("--gen-out", "")
FIT_ATT = int(take("--fit-att", "20000"))
READOUT = take("--readout", "gauss")  # gauss | ml (maximum-likelihood linear softmax, convex, L-BFGS; warm start from gauss)
ML_SENTS = int(take("--ml-sents", "40000"))
GAUSS_SENTS = int(take("--gauss-sents", "0")) or None  # fit the Gaussian readout on the first N sentences only (matched comparison)
MEMSEM = int(take("--memory", "1"))  # memory semantics: 1 (every earlier result) or 2 (QLM-BLOCK-PARITY-001 v2 specification)
assert MEMSEM in (1, 2), MEMSEM
RANDOM = "--random" in args
QUALIFY = "--qualify" in args
args = [a for a in args if a not in ("--random", "--qualify")]
d_dir, n = args[0], int(args[1])
DQ, TOP, KMEM, SOFT, BANDS = 16, 4, 1024, 4, (1, 3, 7)
USE_ATT, USE_FFN = ARM in ("F1", "F3"), ARM in ("F2", "F3")

t0 = time.time()
core.setup(d_dir, n)
V, enc, wid, dev = core.V, core.enc, core.wid, core.dev
END, START, V1 = V, V + 1, V + 1
inv = {i: w for w, i in wid.items()}
E = np.load(EMB)["matrix"].astype(np.float64)[:V]
if RANDOM:
    E = np.random.default_rng(0).normal(0, 1, E.shape)
E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
d = E.shape[1]
first = np.array([s[0] for s in enc if s])
st = E[first].mean(0)
Ein = np.vstack([E, np.zeros((1, d)), st / np.linalg.norm(st)])  # words, END (target only), START
Eq = Ein[:, :DQ] / np.maximum(np.linalg.norm(Ein[:, :DQ], axis=1, keepdims=True), 1e-12)
Eq1 = np.hstack([Eq, np.ones((len(Eq), 1))])
log = lambda *a: print(*a, flush=True)
log(f"FBLOCK {ARM}{' (random embeddings)' if RANDOM else ''}: {n} sentences, V {V}, d {d}, embeddings {EMB}")


def band(dist):
    return np.where(dist <= BANDS[0], 0, np.where(dist <= BANDS[1], 1, np.where(dist <= BANDS[2], 2, 3)))


def cur_of(seq):
    return np.r_[START, seq[:-1]]  # the current node for predicting seq[t]


# --- 2. baseline map A -----------------------------------------------------------------------------
X1 = np.zeros((d + 1, d + 1))
XY = np.zeros((d + 1, d))
for s in enc:
    seq = np.array(list(s) + [END])
    c = np.hstack([Ein[cur_of(seq)], np.ones((len(seq), 1))])
    X1 += c.T @ c
    XY += c.T @ Ein[seq]
A = np.linalg.solve(X1 + 1e-3 * np.trace(X1) / (d + 1) * np.eye(d + 1), XY)
zhat = lambda cur: np.hstack([Ein[cur], np.ones((len(cur), 1))]) @ A

# --- 3. attention: M by least squares ------------------------------------------------------------
P = (DQ + 1) ** 2 + 4
M, bb = np.zeros((DQ + 1, DQ + 1)), np.zeros(4)
if USE_ATT:
    XtX, Xty, npairs = np.zeros((P, P)), np.zeros(P), 0
    for s in enc[:FIT_ATT]:
        seq = np.array(list(s) + [END])
        L = len(seq)
        if L < 3:
            continue
        t, j = np.tril_indices(L, -2)
        cur = cur_of(seq)
        res = Ein[seq] - zhat(cur)
        tgt = np.sum(res[t] * Ein[seq[j]], axis=1)
        X = np.hstack([(Eq1[cur[t]][:, :, None] * Eq1[seq[j]][:, None, :]).reshape(len(t), -1), np.eye(4)[band(t - 1 - j)]])
        XtX += X.T @ X
        Xty += X.T @ tgt
        npairs += len(t)
    w = np.linalg.solve(XtX + 1e-3 * np.trace(XtX) / P * np.eye(P), Xty)
    M, bb = w[:-4].reshape(DQ + 1, DQ + 1), w[-4:]
    log(f"attention fitted on {npairs} (node, earlier node) pairs from {min(FIT_ATT, len(enc))} sentences; band biases {np.round(bb, 4).tolist()}")


def reads_batch(seq):
    """r_t for every t of a sentence (depends only on seq[:t])."""
    L = len(seq)
    cur = cur_of(seq)
    r = np.zeros((L, d))
    if not USE_ATT or L < 3:
        return r
    S = (Eq1[cur] @ M) @ Eq1[seq].T  # S[t, j]
    tt, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    S = S + bb[band(tt - 1 - jj)]
    S[jj > tt - 2] = -np.inf  # only nodes earlier than the current one
    for t in range(2, L):
        row = S[t, : t - 1]
        order = sorted([(-row[j], j) for j in range(t - 1) if row[j] > 0])[:TOP]  # ties by node index
        if order:
            sc = np.array([-x[0] for x in order])
            js = [x[1] for x in order]
            r[t] = (sc / (sc.sum() + 1.0)) @ Ein[seq[js]]
    return r


# --- 4. transformation: key-value memory ---------------------------------------------------------
def ffn_input(cur_emb, r):
    return np.hstack([cur_emb, r]) if USE_ATT else cur_emb


keys, vals, tau, key_counts = None, None, 1.0, None
U_rows, R_rows = [], []


def direct_d2(u, K, chunk=256):
    """D(u, k) = sum_i (u_i - k_i)^2, computed directly (never by the expansion), n x K."""
    out = np.empty((len(u), len(K)))
    for a in range(0, len(u), chunk):
        diff = u[a:a + chunk, None, :] - K[None, :, :]
        out[a:a + chunk] = np.einsum("ijk,ijk->ij", diff, diff)
    return out


if USE_FFN and MEMSEM == 2:  # v2: capacity as a maximum, exact dedup, reassignment, removal, values from the reassignment
    for s in enc:
        seq = np.array(list(s) + [END])
        cur = cur_of(seq)
        U_rows.append(ffn_input(Ein[cur], reads_batch(seq)))
        R_rows.append(Ein[seq] - zhat(cur))
    Uall, Rall = np.vstack(U_rows), np.vstack(R_rows)  # float64: the same values execution sees
    del U_rows, R_rows
    samp = np.random.default_rng(0).choice(len(Uall), min(300000, len(Uall)), replace=False)
    Us = Uall[samp].astype(np.float32)  # clustering exactly as v1 (float32 sample); reassignment and execution in float64
    n_distinct = len(np.unique(Us, axis=0))
    K_req = min(KMEM, n_distinct)
    km = MiniBatchKMeans(K_req, random_state=0, batch_size=8192, n_init=3, max_iter=100).fit(Us)
    cand = km.cluster_centers_.astype(np.float64)
    _, first = np.unique(cand, axis=0, return_index=True)
    cand = cand[np.sort(first)]  # exact duplicates collapse to their first occurrence
    n_dup = K_req - len(cand)
    hard = np.concatenate([np.argmin(direct_d2(Uall[a:a + 4096], cand), 1) for a in range(0, len(Uall), 4096)])  # argmin: first minimum = key-index ties
    cnt = np.bincount(hard, minlength=len(cand))
    keepk = cnt > 0
    remap = np.cumsum(keepk) - 1
    keys = cand[keepk]
    hard = remap[hard]
    key_counts = cnt[keepk].astype(np.float64)
    mem_positions = len(hard)
    assert key_counts.sum() == mem_positions and np.all(key_counts >= 1), "every training position is assigned to exactly one supported key"
    vals = np.zeros((len(keys), d))
    np.add.at(vals, hard, Rall)
    vals /= (key_counts + 5.0)[:, None]
    d1 = direct_d2(Uall[samp[:20000]], keys).min(1)
    s2 = float(np.mean(((keys - keys.mean(0)) ** 2).sum(1)))
    if len(keys) == 1 or s2 == 0.0:
        tau = 1.0
    else:
        pos_d1 = d1[d1 > 0]
        tau = float(max(np.median(pos_d1), 1e-3 * s2)) if len(pos_d1) else 1e-3 * s2
    del Uall, Rall
    log(f"memory v2: requested {K_req} keys (max {KMEM}; {n_distinct} distinct sample inputs), {n_dup} exact duplicates removed, "
        f"{int((~keepk).sum())} unused removed, K_eff {len(keys)} over {len(hard)} positions; key spread {s2:.4g}; tau {tau:.4g}")
elif USE_FFN:
    for s in enc:
        seq = np.array(list(s) + [END])
        cur = cur_of(seq)
        U_rows.append(ffn_input(Ein[cur], reads_batch(seq)).astype(np.float32))
        R_rows.append((Ein[seq] - zhat(cur)).astype(np.float32))
    Uall, Rall = np.vstack(U_rows), np.vstack(R_rows)
    del U_rows, R_rows
    samp = np.random.default_rng(0).choice(len(Uall), min(300000, len(Uall)), replace=False)
    km = MiniBatchKMeans(KMEM, random_state=0, batch_size=8192, n_init=3, max_iter=100).fit(Uall[samp])
    keys = km.cluster_centers_.astype(np.float64)
    hard = km.predict(Uall)
    vals = np.zeros((KMEM, d))
    np.add.at(vals, hard, Rall)
    cnt = np.bincount(hard, minlength=KMEM)
    vals /= (cnt + 5.0)[:, None]  # shrunk toward 0 (no correction)
    dd = ((Uall[samp[:20000], None, :] - keys[None, :, :].astype(np.float32)) ** 2).sum(-1)
    nearest = np.sort(dd, 1)[:, 0]
    tau = float(np.median(nearest[nearest > 1e-12])) if np.any(nearest > 1e-12) else 1.0  # guard: never 0
    tau = max(tau, 1e-6)
    del Uall, Rall
    log(f"memory: {KMEM} keys over {len(hard)} positions, {np.count_nonzero(cnt)} used; tau {tau:.4f}")


def ffn(u):
    if not USE_FFN:
        return np.zeros((len(u), 0))
    if MEMSEM == 2:  # direct distances, stable key-index order, S = min(SOFT, K_eff)
        dd = direct_d2(u, keys)
        nn = np.argsort(dd, 1, kind="stable")[:, : min(SOFT, len(keys))]
        dn = np.take_along_axis(dd, nn, 1)
        w = np.exp(-(dn - dn[:, :1]) / tau)
        w /= w.sum(1, keepdims=True)
        return np.einsum("ik,ikd->id", w, vals[nn])
    dd = (u ** 2).sum(1)[:, None] - 2 * u @ keys.T + (keys ** 2).sum(1)[None, :]
    nn = np.argsort(dd, 1)[:, :SOFT]
    w = np.exp(-(np.take_along_axis(dd, nn, 1) - np.take_along_axis(dd, nn, 1)[:, :1]) / tau)
    w /= w.sum(1, keepdims=True)
    return np.einsum("ik,ikd->id", w, vals[nn])


def states_batch(seq):
    """The state x_t for every t of a sentence, x_t depending only on seq[:t]."""
    seq = np.asarray(seq)
    cur = cur_of(seq)
    ce = Ein[cur]
    parts = [ce]
    r = reads_batch(seq) if USE_ATT else None
    if USE_ATT:
        parts.append(r)
    if USE_FFN:
        parts.append(ffn(ffn_input(ce, r if USE_ATT else np.zeros((len(seq), d)))))
    return np.hstack(parts)


def state_incremental(prefix):
    """Independent path for qualification: the state at the end of a prefix, by plain loops."""
    t = len(prefix)
    ce = Ein[prefix[-1]] if t else Ein[START]
    parts = [ce]
    r = np.zeros(d)
    if USE_ATT and t >= 2:
        q = Eq1[prefix[-1]]
        sc = []
        for j in range(t - 1):
            dist = (t - 1) - j
            bnd = 0 if dist <= BANDS[0] else 1 if dist <= BANDS[1] else 2 if dist <= BANDS[2] else 3
            sc.append((float(q @ M @ Eq1[prefix[j]] + bb[bnd]), j))
        sel = sorted([(-v, j) for v, j in sc if v > 0])[:TOP]
        z = sum(-v for v, _ in sel) + 1.0
        for v, j in sel:
            r += (-v / z) * Ein[prefix[j]]
    if USE_ATT:
        parts.append(r)
    if USE_FFN:
        parts.append(ffn(ffn_input(ce[None, :], r[None, :]))[0])
    return np.concatenate(parts)


# --- 6. readout ----------------------------------------------------------------------------------
D = d * (1 + USE_ATT + USE_FFN)
S1, SXX, ny = np.zeros((V1, D)), np.zeros((D, D)), np.zeros(V1)
MLX, MLY = [], []
for si, s in enumerate(enc):
    seq = np.array(list(s) + [END])
    x = states_batch(seq)
    if READOUT == "ml" and si < ML_SENTS:
        MLX.append(x)
        MLY.append(seq)
    if GAUSS_SENTS is not None and si >= GAUSS_SENTS:
        continue
    np.add.at(S1, seq, x)
    SXX += x.T @ x
    ny += np.bincount(seq, minlength=V1)
N = ny.sum()
mu0 = S1.sum(0) / N
mu = (S1 + 1.0 * mu0) / (ny + 1.0)[:, None]  # class means shrunk toward the global mean
Sw = SXX - (S1.T @ (S1 / np.maximum(ny, 1)[:, None]))  # within-class scatter (observed means)
Sw = Sw / N
Sw += 1e-3 * np.trace(Sw) / D * np.eye(D)
Uro = np.linalg.solve(Sw, mu.T)  # D x V1
b0 = -0.5 * np.sum(mu.T * Uro, axis=0)
lpi = np.log((ny + 0.5) / (N + 0.5 * V1))
log(f"readout (gauss): D {D}, {int(N)} training positions{f' (first {GAUSS_SENTS} sentences)' if GAUSS_SENTS else ''}; {time.time() - t0:.0f}s")


def logits(x, ac):
    return ac[0] * (x @ Uro + b0) + ac[1] * lpi


def dev_positions(lo, hi):
    X, Y, T = [], [], []
    for i in range(lo, hi):
        seq = np.array([wid[w] for w in dev[i]] + [END])
        X.append(states_batch(seq))
        Y.append(seq)
        T.append(np.arange(len(seq)))
    return np.vstack(X), np.concatenate(Y), np.concatenate(T)


Xf, Yf, _ = dev_positions(0, 1000)


def ll_gh(ac_):
    g, H, ll = np.zeros(2), np.zeros((2, 2)), 0.0
    for lo in range(0, len(Yf), 2000):
        x, y = Xf[lo:lo + 2000], Yf[lo:lo + 2000]
        L1 = x @ Uro + b0
        Z = np.stack([L1, np.broadcast_to(lpi, L1.shape)], -1)  # n x V1 x 2
        s = Z @ ac_
        m = s.max(1, keepdims=True)
        p = np.exp(s - m)
        zs = p.sum(1, keepdims=True)
        p /= zs
        ll += float(np.sum(s[np.arange(len(y)), y] - (m[:, 0] + np.log(zs[:, 0]))))
        e = np.einsum("nv,nvk->nk", p, Z)
        g += (Z[np.arange(len(y)), y] - e).sum(0)
        H -= np.einsum("nv,nvk,nvl->kl", p, Z, Z) - e.T @ e
    return ll, g, H


ac = np.array([1.0, 1.0])
ll, g, H = ll_gh(ac)
log(f"readout before the scalar fit: {-ll / len(Yf) / math.log(2):.4f} bits on development 0-999")
conv = "iteration cap"
for it in range(50):
    if np.max(np.abs(g)) / len(Yf) < 1e-7:
        conv = "gradient"
        break
    step = np.linalg.solve(H - 1e-9 * np.eye(2), -g)
    al, accepted = 1.0, False
    while al >= 1e-6:  # backtracking: a step is accepted only if it does not lower the log-likelihood
        ll2, g2, H2 = ll_gh(ac + al * step)
        if ll2 >= ll - 1e-12:
            accepted = True
            break
        al /= 2
    if not accepted:
        conv = "stalled (no improving step)"
        break
    ac, ll, g, H = ac + al * step, ll2, g2, H2
log(f"readout scalar fit stopped on: {conv}; gradient per position {np.max(np.abs(g)) / len(Yf):.1e}")
log(f"readout scalars (a, c) = ({ac[0]:.4f}, {ac[1]:.4f}) after {it + 1} Newton steps; fit bits {-ll / len(Yf) / math.log(2):.4f}")


# a lexical bigram reference (interpolated absolute discounting, D 0.75), on the same split
_bc = {}
for s_ in enc:
    q_ = [START] + list(s_) + [END]
    for a_, y_ in zip(q_[:-1], q_[1:]):
        _bc.setdefault(a_, {}).setdefault(y_, 0)
        _bc[a_][y_] += 1
ny_all = np.bincount(np.concatenate([np.array(list(s_) + [END]) for s_ in enc]), minlength=V1).astype(np.float64)
_puni = (ny_all + 0.5) / (ny_all.sum() + 0.5 * V1)  # references always use every training sentence


def bigram_p(a_, y_):
    row = _bc.get(a_, {})
    tot = sum(row.values())
    if not tot:
        return _puni[y_]
    return max(row.get(y_, 0) - 0.75, 0) / tot + 0.75 * len(row) / tot * _puni[y_]


def probs_g(X):
    s_ = logits(X, ac)
    s_ = s_ - s_.max(1, keepdims=True)
    p_ = np.exp(s_)
    return p_ / p_.sum(1, keepdims=True)


W_ml = None
if READOUT == "ml":
    from scipy.optimize import minimize
    Xm, Ym = np.vstack(MLX), np.concatenate(MLY)
    del MLX, MLY
    lam = 0.0  # no weight penalty: the Gaussian solution's weights are large, so a penalty swamps the data term; early stopping on dev 0-999 instead
    W0 = np.vstack([ac[0] * Uro, (ac[0] * b0 + ac[1] * lpi)[None, :]]).astype(np.float64)  # (D + 1) x V1

    def nll(wflat):
        Wt = wflat.reshape(D + 1, V1)  # float64 throughout (L-BFGS's line search needs a consistent objective)
        tot_, G = 0.0, np.zeros((D + 1, V1), np.float64)
        for lo_ in range(0, len(Ym), 5000):  # 5,000 x 8,526 float64 logits: about 340 MB per chunk
            x_ = Xm[lo_:lo_ + 5000]
            y_ = Ym[lo_:lo_ + 5000]
            s_ = x_ @ Wt[:-1] + Wt[-1]
            s_ -= s_.max(1, keepdims=True)
            e_ = np.exp(s_)
            z_ = e_.sum(1, keepdims=True)
            tot_ -= float(np.sum(s_[np.arange(len(y_)), y_] - np.log(z_[:, 0])))
            e_ /= z_
            e_[np.arange(len(y_)), y_] -= 1.0
            G[:-1] += x_.T @ e_
            G[-1] += e_.sum(0)
        nn = len(Ym)
        w_ = wflat.reshape(D + 1, V1)
        return tot_ / nn + 0.5 * lam * float(np.sum(w_[:-1] ** 2)), (G / nn + lam * np.vstack([w_[:-1], np.zeros((1, V1))])).ravel()

    tm = time.time()
    # check: the warm start reproduces the Gaussian readout's logits exactly
    _chk = Xm[:2000]
    _gap = float(np.max(np.abs((_chk @ W0[:-1] + W0[-1]) - logits(_chk, ac))))
    log(f"ML readout warm start: max |logit difference| from the Gaussian readout {_gap:.1e}; "
        f"Gaussian readout on these training positions {float(-np.mean(np.log2(probs_g(_chk)[np.arange(2000), Ym[:2000]]))):.4f} bits")
    f0 = nll(W0.ravel())[0]

    def dev_bits(wflat):
        w_ = wflat.reshape(D + 1, V1)
        tot_ = 0.0
        for lo_ in range(0, len(Yf), 5000):
            s_ = Xf[lo_:lo_ + 5000] @ w_[:-1] + w_[-1]
            s_ -= s_.max(1, keepdims=True)
            tot_ -= float(np.sum(s_[np.arange(len(s_)), Yf[lo_:lo_ + 5000]] - np.log(np.exp(s_).sum(1))))
        return tot_ / len(Yf) / math.log(2)

    best = [dev_bits(W0.ravel()), W0.ravel().copy(), 0]
    hist, it_ = [f"0: dev {best[0]:.4f}"], [0]

    class Stop(Exception):
        pass

    def cb(wk):
        it_[0] += 1
        if it_[0] % 10 == 0:
            b_ = dev_bits(wk)
            hist.append(f"{it_[0]}: dev {b_:.4f}")
            if b_ < best[0] - 1e-5:
                best[:] = [b_, wk.copy(), it_[0]]
            elif it_[0] - best[2] >= 30:  # no held-out improvement for 30 iterations: stop
                raise Stop

    stop = "iteration cap"
    try:
        res = minimize(nll, W0.ravel(), jac=True, method="L-BFGS-B", callback=cb, options={"maxiter": 300, "maxcor": 20})
        stop = res.message
        b_ = dev_bits(res.x)  # the final optimiser state is a checkpoint too
        hist.append(f"final {it_[0]}: dev {b_:.4f}")
        if b_ < best[0]:
            best[:] = [b_, res.x.copy(), it_[0]]
    except Stop:
        stop = "early stopping (development 0-999)"
    W_ml = best[1].reshape(D + 1, V1)
    log(f"ML readout on {len(Ym)} training positions ({min(ML_SENTS, len(enc))} sentences): training bits {f0 / math.log(2):.4f} (gauss start) -> "
        f"{nll(best[1])[0] / math.log(2):.4f}; development 0-999 bits {hist[0].split()[-1]} -> {best[0]:.4f} (best at iteration {best[2]}); stopped: {stop}; "
        f"trajectory {'; '.join(hist)}; {time.time() - tm:.0f}s")
    del Xm, Ym


def probs(X):
    """The one function from states to next-token distributions: the select split is scored with it
    and generation samples from it."""
    s = (X @ W_ml[:-1] + W_ml[-1]) if W_ml is not None else logits(X, ac)
    s = s - s.max(1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(1, keepdims=True)


def dist(prefix):
    return probs(state_incremental(list(prefix))[None, :])[0]


if QUALIFY:
    worst, sums = 0.0, 0.0
    for i in range(1000, 1030):
        seq = [wid[w] for w in dev[i]] + [END]
        xb = states_batch(np.array(seq))
        for t in range(len(seq)):
            worst = max(worst, float(np.max(np.abs(xb[t] - state_incremental(seq[:t])))))
            sums = max(sums, abs(dist(seq[:t]).sum() - 1))
    ok = worst < 1e-9 and sums < 1e-9
    log(f"qualification: batch against incremental state, worst {worst:.1e}; worst |sum - 1| {sums:.1e}; {'QUALIFIED' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)

t_learn = time.time() - t0  # everything up to here is learning (embeddings excluded: E1)
Xs, Ys, Ts = dev_positions(1000, 3000)
tot, ent, by, rel = 0.0, 0.0, {}, np.zeros((10, 3))
for lo in range(0, len(Ys), 2000):
    p = probs(Xs[lo:lo + 2000])
    y, t = Ys[lo:lo + 2000], Ts[lo:lo + 2000]
    b = -np.log2(np.maximum(p[np.arange(len(y)), y], 1e-300))
    tot += b.sum()
    ent += float(-(p * np.log2(np.maximum(p, 1e-300))).sum())
    for k_, m_ in (("0-1", t < 2), ("2-4", (t >= 2) & (t <= 4)), ("5+", t > 4)):
        e_ = by.setdefault(k_, [0.0, 0])
        e_[0] += b[m_].sum()
        e_[1] += int(m_.sum())
    top = p.argmax(1)
    conf = p[np.arange(len(y)), top]
    for cb, cf, ok_ in zip(np.minimum((conf * 10).astype(int), 9), conf, top == y):
        rel[cb] += (1, cf, ok_)
nS = len(Ys)
uni_bits = float(-np.mean(np.log2(_puni[Ys])))
_cur_s = np.concatenate([np.r_[START, [wid[w] for w in dev[i]]] for i in range(1000, 3000)])
bigram_bits = float(-np.mean([math.log2(bigram_p(int(a_), int(y_))) for a_, y_ in zip(_cur_s, Ys)]))
log(f"lexical bigram reference (interpolated absolute discounting) on the select split: {bigram_bits:.4f} bits")
params = {"embeddings": Ein.size, "baseline map": A.size, "attention": (M.size + bb.size) if USE_ATT else 0,
          "memory": (keys.size + vals.size) if USE_FFN else 0, "readout": Uro.size + b0.size + lpi.size + 2}
log(f"unigram reference on the select split: {uni_bits:.4f} bits; parameters: " + ", ".join(f"{k} {v:,}" for k, v in params.items())
    + f"; total {sum(params.values()):,} ({sum(params.values()) * 4 / 1e6:.1f} MB as float32); learning time {t_learn:.0f}s")
ece = float(np.sum(np.abs(rel[:, 1] - rel[:, 2])) / nS)
log(f"select split, {nS} tokens: FBLOCK {ARM} (readout {READOUT}) {tot / nS:.4f} bits; " + "; ".join(f"{k}: {v[0] / v[1]:.4f}" for k, v in sorted(by.items()))
    + f"; entropy {ent / nS:.4f}; top-1 calibration error {ece:.4f}; {time.time() - t0:.0f}s")

if GEN:
    rng = np.random.default_rng(1)
    with open(f"{GEN_OUT}-topp1.0.txt", "w") as f, open(f"{GEN_OUT}-topp1.0.meta.jsonl", "w") as mf:
        f.write(f"# FBLOCK {ARM}{' random embeddings' if RANDOM else ''}; {EMB}; seed 1; top-p 1.0\n")
        for k in range(GEN):
            sent = []
            while len(sent) < 40:
                w_ = int(rng.choice(V1, p=dist(sent)))  # the same function as the qualification's
                if w_ == END:
                    break
                sent.append(w_)
            f.write(f"\n## story {k + 1}\n\n" + " ".join(inv[x] for x in sent) + "\n")
            mf.write(json.dumps({"story": k + 1, "sentence": 1, "tokens": len(sent), "stopped": "end" if len(sent) < 40 else "cap"}) + "\n")
    log(f"generated {GEN} sequences: {GEN_OUT}-topp1.0.txt")
log(f"total {time.time() - t0:.0f}s")
