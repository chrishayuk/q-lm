"""FBLOCK-TRACE-001 T2 diagnostic D5 (plan: "T2 diagnostic D5"): what predicts useful routing?

Arms score every earlier node at a position from information available before the prediction;
each is judged on held-out measured same-slot preferences (dev 3000-4999) and by the routing it
yields at T0's matched slots (ranked, and replace-only). Shared checkpoint, native engine; no
training run; no confirmation set read.

    <qlm venv python> -E -P -u v6/t2pred.py CKPT DIR N [--fit-sents 5000] [--k 5]
Prototype status: analysis or report; T2 diagnostic D5: what predicts useful routing; uses qlm-block::model.
"""
import argparse, hashlib, json, math, os, sys, time

import numpy as np
import qlm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "..", "v2"))
import ckpt  # noqa: E402
import core  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("dir")
ap.add_argument("n", type=int)
ap.add_argument("--fit-sents", type=int, default=5000)
ap.add_argument("--k", type=float, default=5.0)
ap.add_argument("--arms", default="")  # default: D5's arms; D5b: C,G,H (F3)
args = ap.parse_args()
log = lambda *a: print(*a, flush=True)
t00 = time.time()
LN2 = math.log(2)

man, AR, vocab = ckpt.load(args.ckpt)
core.setup(args.dir, args.n)
assert hashlib.sha256(open(os.path.join(args.dir, "vocab.txt"), "rb").read()).hexdigest() == man["data"]["vocab_sha256"]
m = qlm.BlockModel(args.ckpt)
cfg = man["config"]
V = len(vocab)
END, START, V2 = V, V + 1, V + 2
Ein, eq1, M0, bb0 = AR["ein"], AR["eq1"], AR["m"], AR["bb"]
d = Ein.shape[1]
B1, B2, B3 = cfg["bands"]
HAS_MEM = cfg["use_ffn"]
wid, enc, dev = core.wid, core.enc, core.dev
log(f"T2 D5 on {cfg['arm']} checkpoint {man['checkpoint_id'][:12]}; shrinkage k {args.k}")


def band(dist):
    return np.where(dist <= B1, 0, np.where(dist <= B2, 1, np.where(dist <= B3, 2, 3)))


FIT = [list(s) + [END] for s in enc[: args.fit_sents]]
DEC = [[wid[w] for w in dev[i]] + [END] for i in range(3000, 5000)]


def t0_pass(seqs):
    """The frozen T0 pass: states (for contextual features), routes, log-probabilities, and
    prefix sums of input embeddings (for the preceding-context summary)."""
    out = []
    for s in seqs:
        o = m.run(s)
        cur = np.r_[START, s[:-1]]
        cs = np.cumsum(Ein[cur], axis=0)  # cs[p] = sum of e(cur) for positions 0..p (tokens before p+1)
        mk = np.array([k[0] for k in o["memory_keys"]]) if "memory_keys" in o else None  # the nearest memory key per position
        out.append({"states": o["states"], "routes": o["routes"], "logp": o["logp"], "cs": cs, "mk": mk})
    return out


t = time.time()
P_FIT, P_DEC = t0_pass(FIT), t0_pass(DEC)
swf, swd = m.slot_sweep(FIT), m.slot_sweep(DEC)
log(f"T0 passes and same-slot sweeps: fit {len(swf['node'])} rows, held out {len(swd['node'])} rows; {time.time() - t:.0f}s")


def groups(sw):
    key = (sw["sent"] * 1000 + sw["pos"]) * 8 + sw["slot"]
    cut = np.flatnonzero(np.diff(key)) + 1
    return np.r_[0, cut], np.r_[cut, len(key)]


def centred(sw):
    """T2r1's targets: (sent, pos, node) rows, mean slot-centred value over slots with >= 2
    candidates, weight = that count."""
    lo, hi = groups(sw)
    c = np.zeros(len(sw["node"]))
    keep = np.zeros(len(c), bool)
    for a, b in zip(lo, hi):
        if b - a >= 2:
            c[a:b] = sw["logp"][a:b] - sw["logp"][a:b].mean()
            keep[a:b] = True
    key = (sw["sent"][keep].astype(np.int64) * 1000 + sw["pos"][keep]) * 1000 + sw["node"][keep]
    uk, inv = np.unique(key, return_inverse=True)
    tot, cnt = np.bincount(inv, c[keep]), np.bincount(inv).astype(float)
    s, rem = np.divmod(uk, 1000 * 1000)
    p, j = np.divmod(rem, 1000)
    return s, p, j, tot / cnt, cnt


# --- information sets ----------------------------------------------------------------------------
def toks(seqs, s, p, j):
    seqs_ = seqs
    cur = np.array([START if pp == 0 else seqs_[ss][pp - 1] for ss, pp in zip(s, p)])
    prev = np.array([START if pp < 2 else seqs_[ss][pp - 2] for ss, pp in zip(s, p)])
    cand = np.array([seqs_[ss][jj] for ss, jj in zip(s, j)])
    return cur, prev, cand


def query(arm, PASS, s, p, cur):
    e = Ein[cur]
    one = np.ones((len(s), 1))
    if arm == "A2":
        return np.hstack([e, one])
    if arm == "D":
        summ = np.array([PASS[ss]["cs"][pp] / (pp + 1) for ss, pp in zip(s, p)])
        return np.hstack([e, summ, one])
    if arm == "E":
        return np.hstack([e, np.array([PASS[ss]["states"][pp, d:2 * d] for ss, pp in zip(s, p)]), one])
    if arm == "F":
        return np.hstack([e, np.array([PASS[ss]["states"][pp, 2 * d:3 * d] for ss, pp in zip(s, p)]), one])
    raise ValueError(arm)


def bil_feats(arm, PASS, seqs, s, p, j):
    cur, _, cand = toks(seqs, s, p, j)
    q = query(arm, PASS, s, p, cur)
    k = np.hstack([Ein[cand], np.ones((len(s), 1))])
    return np.hstack([(q[:, :, None] * k[:, None, :]).reshape(len(s), -1), np.eye(4)[band(p - 1 - j)]])


def m_scores(Mx, bx, seqs, s, p, j):
    cur, _, cand = toks(seqs, s, p, j)
    return np.einsum("ia,ab,ib->i", eq1[cur], Mx, eq1[cand]) + bx[band(p - 1 - j)]


def chunks(n, c=20000):
    return [(a, min(n, a + c)) for a in range(0, n, c)]


def fit_bilinear(arm, s, p, j, y, w):
    XtX, Xty = None, None
    for a, b in chunks(len(y)):
        X = bil_feats(arm, P_FIT, FIT, s[a:b], p[a:b], j[a:b])
        if XtX is None:
            XtX, Xty = np.zeros((X.shape[1],) * 2), np.zeros(X.shape[1])
        XtX += (X * w[a:b, None]).T @ X
        Xty += X.T @ (w[a:b] * y[a:b])
    P = len(Xty)
    return np.linalg.solve(XtX + 1e-3 * np.trace(XtX) / P * np.eye(P), Xty)


def bil_scores(arm, coef, PASS, seqs, s, p, j):
    return np.concatenate([bil_feats(arm, PASS, seqs, s[a:b], p[a:b], j[a:b]) @ coef for a, b in chunks(len(s))]) if len(s) else np.zeros(0)


def table_keys(seqs, s, p, j, PASS=None):
    cur, prev, cand = toks(seqs, s, p, j)
    bd = band(p - 1 - j).astype(np.int64)
    kB = (cur.astype(np.int64) * V2 + cand) * 4 + bd
    out = {"band": bd, "cb": cand.astype(np.int64) * 4 + bd, "B": kB, "C": ((prev.astype(np.int64) * V2 + cur) * V2 + cand) * 4 + bd}
    if PASS is not None and PASS[0]["mk"] is not None:
        K = 4096
        mkt = np.array([PASS[ss]["mk"][pp] for ss, pp in zip(s, p)], dtype=np.int64)
        mkc = np.array([PASS[ss]["mk"][jj + 1] for ss, jj in zip(s, j)], dtype=np.int64)
        out["G"] = (mkt * V2 + cand) * 4 + bd
        out["Hc"] = mkc * 4 + bd
        out["H"] = (mkt * K + mkc) * 4 + bd
    return out


class Table:
    """Shrunk means with backoff: est = (sum + k * backoff) / (count + k)."""

    def __init__(self, keys, y, w):
        self.uk, inv = np.unique(keys, return_inverse=True)
        self.S, self.N = np.bincount(inv, w * y), np.bincount(inv, w)

    def lookup(self, keys):
        i = np.searchsorted(self.uk, keys)
        i = np.minimum(i, len(self.uk) - 1)
        hit = self.uk[i] == keys
        return np.where(hit, self.S[i], 0.0), np.where(hit, self.N[i], 0.0), hit


def table_scores(kind, fitk, y, w, qk, kshr):
    """kind B: band -> (cand, band) -> B; kind C: ... -> B -> C. Returns scores, full-key coverage."""
    chain = {"B": ["band", "cb", "B"], "C": ["band", "cb", "B", "C"], "G": ["band", "cb", "B", "G"], "H": ["band", "Hc", "H"]}[kind]
    est = np.zeros(len(qk["band"]))
    hit = None
    for lvl in chain:
        S, N, hit = Table(fitk[lvl], y, w).lookup(qk[lvl])
        est = (S + kshr * est) / (N + kshr)
    return est, hit


# --- fit-set targets and held-out evaluation -----------------------------------------------------
fs, fp, fj, fy, fw = centred(swf)
hs, hp, hj, hy, hw = centred(swd)
lo, hi = groups(swd)
rs, rp, rj = swd["sent"], swd["pos"], swd["node"]  # sweep rows (held out)
m0_rows = m_scores(M0, bb0, DEC, rs, rp, rj)
fitk = table_keys(FIT, fs, fp, fj, P_FIT)

# M_p (T2r1's cycle-1 refit) from the same targets
coefA1 = None
X0 = None


def fit_mp():
    P = eq1.shape[1] ** 2 + 4
    XtX, Xty = np.zeros((P, P)), np.zeros(P)
    for a, b in chunks(len(fy)):
        cur, _, cand = toks(FIT, fs[a:b], fp[a:b], fj[a:b])
        q, k = eq1[cur], eq1[cand]
        X = np.hstack([(q[:, :, None] * k[:, None, :]).reshape(b - a, -1), np.eye(4)[band(fp[a:b] - 1 - fj[a:b])]])
        XtX += (X * fw[a:b, None]).T @ X
        Xty += X.T @ (fw[a:b] * fy[a:b])
    sol = np.linalg.solve(XtX + 1e-3 * np.trace(XtX) / P * np.eye(P), Xty)
    return sol[:-4].reshape(M0.shape), sol[-4:]


Mp, bbp = fit_mp()


def ranking(score_rows):
    top1, chance, rho, regret, n = 0, 0.0, 0.0, 0.0, 0
    for a, b in zip(lo, hi):
        if b - a < 2:
            continue
        u, sc, s0 = swd["logp"][a:b], score_rows[a:b], m0_rows[a:b]
        n += 1
        ib = int(np.argmax(u))
        ir = int(np.lexsort((-np.arange(b - a), s0, sc))[-1])  # max score, ties by M0, then earlier node
        top1 += ib == ir
        chance += 1.0 / (b - a)
        regret += u[ib] - u[ir]
        ru, rsc = np.argsort(np.argsort(u)), np.argsort(np.argsort(sc))
        if np.std(rsc) > 0:
            rho += np.corrcoef(ru, rsc)[0, 1]
    return {"top1": top1 / n, "top1_over_chance": (top1 / n) / (chance / n), "spearman": rho / n, "regret_nats": regret / n}


def r2(yh, y, w):
    yb = np.sum(w * y) / np.sum(w)
    return float(1 - np.sum(w * (y - yh) ** 2) / np.sum(w * (y - yb) ** 2))


# every (sentence, position, earlier node) pair of the held-out sentences, for routing
ps_, pp_, pj_ = [], [], []
for si, s in enumerate(DEC):
    for t_ in range(2, len(s)):
        if P_DEC[si]["routes"][t_]:
            ps_ += [si] * (t_ - 1)
            pp_ += [t_] * (t_ - 1)
            pj_ += list(range(t_ - 1))
ps_, pp_, pj_ = np.array(ps_), np.array(pp_), np.array(pj_)
m0_pairs = m_scores(M0, bb0, DEC, ps_, pp_, pj_)
e0 = m.evaluate(DEC)
slots0 = sum(len(r) for x in P_DEC for r in x["routes"])


def routing(pair_scores):
    """Routes at T0's matched slots from an arm's scores: ranked (reordering allowed) and replace-only."""
    ranked = [[list(r) for r in x["routes"]] for x in P_DEC]
    repl = [[list(r) for r in x["routes"]] for x in P_DEC]
    key = ps_ * 1000 + pp_
    cut = np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(key)]
    ch_r = ch_p = 0
    for a, b in zip(cut[:-1], cut[1:]):
        si, t_ = int(ps_[a]), int(pp_[a])
        r0 = P_DEC[si]["routes"][t_]
        k = len(r0)
        order = np.lexsort((-pj_[a:b], m0_pairs[a:b], pair_scores[a:b]))[::-1]
        top = [int(pj_[a + i]) for i in order[:k]]
        ranked[si][t_] = [(j, w_) for j, (_, w_) in zip(top, r0)]
        ch_r += sum(1 for j, (j0, _) in zip(top, r0) if j != j0)
        occ = [j0 for j0, _ in r0]
        new = [j for j in top if j not in occ]
        rr = []
        for j0, w_ in r0:
            if j0 in top:
                rr.append((j0, w_))
            else:
                rr.append((new.pop(0), w_))
                ch_p += 1
        repl[si][t_] = rr
    er = m.evaluate(DEC, [("explicit", x) for x in ranked])
    ep = m.evaluate(DEC, [("explicit", x) for x in repl])
    return {"ranked_bits": er["bits"], "ranked_gain": e0["bits"] - er["bits"], "ranked_slots_changed": ch_r / slots0,
            "replace_only_bits": ep["bits"], "replace_only_gain": e0["bits"] - ep["bits"], "replace_only_slots_changed": ch_p / slots0,
            "mass_check": abs(er["mass"] - e0["mass"]) + abs(ep["mass"] - e0["mass"])}


res = {"arm": cfg["arm"], "checkpoint_id": man["checkpoint_id"], "t0_bits": e0["bits"], "fit_targets": int(len(fy)), "held_out_slots": int(sum(1 for a, b in zip(lo, hi) if b - a >= 2)),
       "chance_top1": float(np.mean([1.0 / (b - a) for a, b in zip(lo, hi) if b - a >= 2])), "arms": {}}
log(f"T0 {e0['bits']:.4f} bits; {len(fy)} fit targets; held-out slots {res['held_out_slots']}, chance top-1 {res['chance_top1']:.3f}")

arms = args.arms.split(",") if args.arms else ["A0", "A1", "A2", "B", "C", "D", "E"] + (["F"] if HAS_MEM else [])
for arm in arms:
    t = time.time()
    info = {}
    if arm == "A0":
        rows, pairs, hold = m0_rows, m0_pairs, m_scores(M0, bb0, DEC, hs, hp, hj)
    elif arm == "A1":
        rows, pairs, hold = m_scores(Mp, bbp, DEC, rs, rp, rj), m_scores(Mp, bbp, DEC, ps_, pp_, pj_), m_scores(Mp, bbp, DEC, hs, hp, hj)
    elif arm in ("B", "C", "G", "H"):
        rows, hit_r = table_scores(arm, fitk, fy, fw, table_keys(DEC, rs, rp, rj, P_DEC), args.k)
        pairs, _ = table_scores(arm, fitk, fy, fw, table_keys(DEC, ps_, pp_, pj_, P_DEC), args.k)
        hold, _ = table_scores(arm, fitk, fy, fw, table_keys(DEC, hs, hp, hj, P_DEC), args.k)
        info["coverage_full_key"] = float(hit_r.mean())
    else:
        coef = fit_bilinear(arm, fs, fp, fj, fy, fw)
        rows = bil_scores(arm, coef, P_DEC, DEC, rs, rp, rj)
        pairs = bil_scores(arm, coef, P_DEC, DEC, ps_, pp_, pj_)
        hold = bil_scores(arm, coef, P_DEC, DEC, hs, hp, hj)
        info["r2_in_sample"] = r2(bil_scores(arm, coef, P_FIT, FIT, fs, fp, fj), fy, fw)
        info["parameters"] = int(len(coef))
    info.update(ranking(rows))
    if arm not in ("A0",):
        info["r2_held_out"] = r2(hold, hy, hw)
    info.update(routing(pairs))
    res["arms"][arm] = info
    log(f"{arm}: " + json.dumps(info) + f"; {time.time() - t:.0f}s")

# noise ceiling: split-half reliability of (current, candidate, band) means
even = fs % 2 == 0
kB = fitk["B"]
te, to = Table(kB[even], fy[even], fw[even]), Table(kB[~even], fy[~even], fw[~even])
common = np.intersect1d(te.uk[te.N >= 5], to.uk[to.N >= 5])
ie, io = np.searchsorted(te.uk, common), np.searchsorted(to.uk, common)
me, mo = te.S[ie] / te.N[ie], to.S[io] / to.N[io]
res["noise_ceiling_B"] = {"keys": int(len(common)), "split_half_corr": float(np.corrcoef(me, mo)[0, 1]) if len(common) > 2 else None}
# the same for single comparisons: reliability of a key's value across its occurrences (mean within-key variance share)
log("noise ceiling (B keys, split-half, >= 5 weight per half): " + json.dumps(res["noise_ceiling_B"]))
res["seconds"] = time.time() - t00
log("RESULT " + json.dumps(res))
