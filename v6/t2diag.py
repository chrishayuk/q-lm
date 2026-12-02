"""FBLOCK-TRACE-001 T2 diagnostics D1-D4 (plan: "T2 diagnostics D1-D4"), on a shared checkpoint,
executed by the native engine (qlm.BlockModel). No training run; no confirmation set is read.

  D1 oracle routing headroom at matched slots (single-slot, coordinated greedy), dev 3000-4999
  D2 ranking accuracy of M0 and M_p against measured same-slot values (top-1, Spearman, regret, R²)
  D3 interaction: joint effect of M_p's multi-slot changes against the sum of single-slot effects
  D4 update size: scale-normalised interpolation M0 -> M_p (and -> a shuffled-credit refit)

M_p is T2r1's cycle-1 refit, recomputed from the same targets (centred same-slot values on
training sentences 0-4999, weighted least squares, the same ridge); its decision bits must equal
T2r1's cycle 1.

    <qlm venv python> -E -P -u v6/t2diag.py CKPT DIR N [--fit-sents 5000] [--expect-t0 B] [--expect-p B] [--expect-shuf B] [--only D1,D2,D3,D4]
Prototype status: analysis or report; T2 diagnostics D1-D4 on the engine; uses qlm-block::model.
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
ap.add_argument("--expect-t0", type=float)
ap.add_argument("--expect-p", type=float)
ap.add_argument("--expect-shuf", type=float)
ap.add_argument("--only", default="D1,D2,D3,D4")
args = ap.parse_args()
ONLY = set(args.only.split(","))
log = lambda *a: print(*a, flush=True)
t00 = time.time()
LN2 = math.log(2)

man, A, vocab = ckpt.load(args.ckpt)
core.setup(args.dir, args.n)
assert hashlib.sha256(open(os.path.join(args.dir, "vocab.txt"), "rb").read()).hexdigest() == man["data"]["vocab_sha256"], "vocabulary differs from the checkpoint's"
assert man["data"]["train_sentences"] == args.n
m = qlm.BlockModel(args.ckpt)
cfg = man["config"]
V, END, START = len(vocab), len(vocab), len(vocab) + 1
eq1, M0, bb0 = A["eq1"], A["m"], A["bb"]
q1 = eq1.shape[1]
B1, B2, B3 = cfg["bands"]
wid = core.wid
enc = core.enc
dev = core.dev
log(f"T2 diagnostics on {cfg['arm']} checkpoint {man['checkpoint_id'][:12]} ({args.n} sentences); engine qlm {qlm.__version__}")


def band(dist):
    return np.where(dist <= B1, 0, np.where(dist <= B2, 1, np.where(dist <= B3, 2, 3)))


def dev_seqs(lo, hi):
    return [[wid[w] for w in dev[i]] + [END] for i in range(lo, hi)]


def feats(cur_tok, node_tok, dist):
    q, k = eq1[cur_tok], eq1[node_tok]
    return np.hstack([(q[:, :, None] * k[:, None, :]).reshape(len(q), -1), np.eye(4)[band(dist)]])


def groups(sw):
    """Boundaries of (sent, pos, slot) runs in a sweep."""
    key = (sw["sent"] * 1000 + sw["pos"]) * 8 + sw["slot"]
    cut = np.flatnonzero(np.diff(key)) + 1
    return np.r_[0, cut], np.r_[cut, len(key)]


def pair_tokens(sw, seqs, rows=None):
    s, p, j = sw["sent"], sw["pos"], sw["node"]
    if rows is not None:
        s, p, j = s[rows], p[rows], j[rows]
    cur = np.array([START if pp == 0 else seqs[ss][pp - 1] for ss, pp in zip(s, p)])
    tok = np.array([seqs[ss][jj] for ss, jj in zip(s, j)])
    return cur, tok, p - 1 - j


def centred_targets(sw, seqs):
    """T2r1's targets: per (sent, pos, node), the mean over slots (with >= 2 candidates) of the
    slot-centred log-probability; weight = that count. Rows in (sent, pos, node) order."""
    lo, hi = groups(sw)
    c = np.zeros(len(sw["node"]))
    keep = np.zeros(len(c), bool)
    for a, b in zip(lo, hi):
        if b - a >= 2:
            c[a:b] = sw["logp"][a:b] - sw["logp"][a:b].mean()
            keep[a:b] = True
    s, p, j = sw["sent"][keep], sw["pos"][keep], sw["node"][keep]
    key = (s.astype(np.int64) * 1000 + p) * 1000 + j
    uk, inv = np.unique(key, return_inverse=True)
    tot = np.bincount(inv, c[keep])
    cnt = np.bincount(inv)
    us, rem = np.divmod(uk, 1000 * 1000)
    up, uj = np.divmod(rem, 1000)
    cur = np.array([START if pp == 0 else seqs[ss][pp - 1] for ss, pp in zip(us, up)])
    tok = np.array([seqs[ss][jj] for ss, jj in zip(us, uj)])
    return cur, tok, up - 1 - uj, tot / cnt, cnt.astype(float)


def refit(cur, tok, dist, y, w, chunk=50000):
    P = q1 * q1 + 4
    XtX, Xty = np.zeros((P, P)), np.zeros(P)
    for a in range(0, len(y), chunk):
        X = feats(cur[a:a + chunk], tok[a:a + chunk], dist[a:a + chunk])
        XtX += (X * w[a:a + chunk, None]).T @ X
        Xty += X.T @ (w[a:a + chunk] * y[a:a + chunk])
    sol = np.linalg.solve(XtX + 1e-3 * np.trace(XtX) / P * np.eye(P), Xty)
    return sol[:-4].reshape(q1, q1), sol[-4:]


def scores_of(Mx, bx, cur, tok, dist, chunk=100000):
    wv = np.r_[Mx.ravel(), bx]
    return np.concatenate([feats(cur[a:a + chunk], tok[a:a + chunk], dist[a:a + chunk]) @ wv for a in range(0, len(cur), chunk)])


def r2(Mx, bx, cur, tok, dist, y, w):
    yh = scores_of(Mx, bx, cur, tok, dist)
    yb = np.sum(w * y) / np.sum(w)
    return 1 - np.sum(w * (y - yh) ** 2) / np.sum(w * (y - yb) ** 2)


res = {"arm": cfg["arm"], "checkpoint_id": man["checkpoint_id"]}
DEC = dev_seqs(3000, 5000)
SEL = dev_seqs(1000, 3000)
n_dec = sum(len(s) for s in DEC)
e0 = m.evaluate(DEC)
log(f"T0 (threshold routes): decision {e0['bits']:.4f} bits" + (f" (T2r1 cycle 0: {args.expect_t0:.4f})" if args.expect_t0 else ""))
res["t0_decision"] = e0["bits"]
if args.expect_t0 is not None:
    assert abs(e0["bits"] - args.expect_t0) < 5e-5, "the checkpoint does not reproduce T2r1's T0"

# --- M_p: T2r1's cycle-1 refit, from the engine's same-slot sweep on the fit sentences ---
FIT = [list(s) + [END] for s in enc[: args.fit_sents]]
t = time.time()
swf = m.slot_sweep(FIT)
cur_f, tok_f, dist_f, y_f, w_f = centred_targets(swf, FIT)
Mp, bbp = refit(cur_f, tok_f, dist_f, y_f, w_f)
ys = np.random.default_rng(1).permutation(y_f)
Ms, bbs = refit(cur_f, tok_f, dist_f, ys, w_f)
ep = m.evaluate(DEC, ("matched", Mp, bbp))
es = m.evaluate(DEC, ("matched", Ms, bbs))
log(f"M_p (T2r1 cycle-1 refit, {len(y_f)} targets from {int(w_f.sum())} same-slot comparisons): decision {ep['bits']:.4f}"
    + (f" (T2r1 cycle 1: {args.expect_p:.4f})" if args.expect_p else "") + f"; shuffled seed 1: {es['bits']:.4f}"
    + (f" (T2r1: {args.expect_shuf:.4f})" if args.expect_shuf else "") + f"; {time.time() - t:.0f}s")
res.update(mp_decision=ep["bits"], shuffled_decision=es["bits"])
if args.expect_p is not None:
    assert abs(ep["bits"] - args.expect_p) < 5e-5, "M_p does not reproduce T2r1's cycle 1"

# --- D1: oracle routing headroom ---
if "D1" in ONLY:
    t = time.time()
    swd = m.slot_sweep(DEC)
    lo, hi = groups(swd)
    pos_key = swd["sent"].astype(np.int64) * 1000 + swd["pos"]
    uk, inv = np.unique(pos_key, return_inverse=True)
    best = np.full(len(uk), -np.inf)
    np.maximum.at(best, inv, swd["logp"])
    base = np.zeros(len(uk))
    base[inv] = swd["base"]
    g1 = np.maximum(best - base, 0.0)
    single_bits = e0["bits"] - g1.sum() / n_dec / LN2
    # coordinated: greedy best-improvement steps per position, all sentences in parallel per step
    routes = [m.run(s)["routes"] for s in DEC]
    cur_lp = [m.run(s)["logp"] for s in DEC]
    steps = 0
    for it in range(8):
        sw = m.slot_sweep(DEC, [("explicit", r) for r in routes])
        changed = 0
        pk = sw["sent"].astype(np.int64) * 1000 + sw["pos"]
        order = np.lexsort((-sw["logp"], pk))
        first = order[np.r_[True, np.diff(pk[order]) != 0]]
        for i in first:
            si, p = int(sw["sent"][i]), int(sw["pos"][i])
            if sw["logp"][i] > cur_lp[si][p] + 1e-12:
                r = [list(x) for x in routes[si][p]]
                r[int(sw["slot"][i])] = [int(sw["node"][i]), r[int(sw["slot"][i])][1]]
                routes[si][p] = [tuple(x) for x in r]
                cur_lp[si][p] = sw["logp"][i]
                changed += 1
        steps += changed
        log(f"  D1 coordinated step {it + 1}: {changed} positions improved")
        if not changed:
            break
    ec = m.evaluate(DEC, [("explicit", r) for r in routes])
    covered = len(uk)
    res["D1"] = {"t0_bits": e0["bits"], "oracle_single_bits": single_bits, "oracle_coordinated_bits": ec["bits"],
                 "single_headroom": e0["bits"] - single_bits, "coordinated_headroom": e0["bits"] - ec["bits"],
                 "covered_positions": covered, "positions": n_dec, "covered_improving_single": float(np.mean(g1 > 1e-12)),
                 "coordinated_steps": steps, "mp_capture": (e0["bits"] - ep["bits"]) / (e0["bits"] - ec["bits"]),
                 "mass_check": [ec["mass"], e0["mass"]], "reads_check": [ec["reads"], e0["reads"]]}
    log("D1 " + json.dumps(res["D1"]) + f"; {time.time() - t:.0f}s")

# --- D2: ranking accuracy against measured same-slot values (dev 3000-4999) ---
if "D2" in ONLY:
    t = time.time()
    swd = m.slot_sweep(DEC)
    lo, hi = groups(swd)
    cur_d, tok_d, dist_d = pair_tokens(swd, DEC)
    out = {}
    for name, (Mx, bx) in (("M0", (M0, bb0)), ("M_p", (Mp, bbp)), ("shuffled", (Ms, bbs))):
        sc = scores_of(Mx, bx, cur_d, tok_d, dist_d)
        top1, chance, rho, regret, n = 0, 0.0, 0.0, 0.0, 0
        for a, b in zip(lo, hi):
            if b - a < 2:
                continue
            u, s_ = swd["logp"][a:b], sc[a:b]
            n += 1
            ib, ir = int(np.argmax(u)), int(np.argmax(s_))
            top1 += ib == ir
            chance += 1.0 / (b - a)
            regret += u[ib] - u[ir]
            ru, rs = np.argsort(np.argsort(u)), np.argsort(np.argsort(s_))
            if np.std(ru) > 0 and np.std(rs) > 0:
                rho += np.corrcoef(ru, rs)[0, 1]
        out[name] = {"slots": n, "top1": top1 / n, "chance": chance / n, "top1_over_chance": (top1 / n) / (chance / n), "spearman": rho / n, "regret_nats": regret / n}
    cur_h, tok_h, dist_h, y_h, w_h = centred_targets(swd, DEC)
    out["M_p"]["r2_in_sample"] = float(r2(Mp, bbp, cur_f, tok_f, dist_f, y_f, w_f))
    out["M_p"]["r2_held_out"] = float(r2(Mp, bbp, cur_h, tok_h, dist_h, y_h, w_h))
    res["D2"] = out
    log("D2 " + json.dumps(out) + f"; {time.time() - t:.0f}s")

# --- D3: interaction of M_p's multi-slot changes (dev 3000-4999) ---
if "D3" in ONLY:
    t = time.time()
    swd = m.slot_sweep(DEC)
    single = {(int(a), int(b), int(c), int(d)): float(e) for a, b, c, d, e in zip(swd["sent"], swd["pos"], swd["slot"], swd["node"], swd["logp"])}
    rows = {1: [], 2: []}
    excluded = 0
    reorder, mixed = [], []  # positions not decomposable into single substitutions: their joint effects
    for si, s in enumerate(DEC):
        o0 = m.run(s)
        op = m.run(s, ("matched", Mp, bbp))
        for p, (r0, rp) in enumerate(zip(o0["routes"], op["routes"])):
            ch = [(k, jp) for k, ((j0, _), (jp, _)) in enumerate(zip(r0, rp)) if j0 != jp]
            if not ch:
                continue
            singles = [single.get((si, p, k, jp)) for k, jp in ch]
            base = o0["logp"][p]
            if any(x is None for x in singles):
                excluded += 1
                same_nodes = sorted(j for j, _ in r0) == sorted(j for j, _ in rp)
                (reorder if same_nodes else mixed).append(op["logp"][p] - base)
                continue
            rows[1 if len(ch) == 1 else 2].append((op["logp"][p] - base, sum(x - base for x in singles)))
    out = {"excluded_positions": excluded,
           "reorder_only": {"positions": len(reorder), "mean_joint": float(np.mean(reorder)) if reorder else None},
           "mixed_with_reorder": {"positions": len(mixed), "mean_joint": float(np.mean(mixed)) if mixed else None}}
    for k, nm in ((1, "one_slot"), (2, "multi_slot")):
        if not rows[k]:
            continue
        a = np.array(rows[k])
        jnt, sm = a[:, 0], a[:, 1]
        pos = sm > 0
        out[nm] = {"positions": len(a), "mean_joint": float(jnt.mean()), "mean_sum_singles": float(sm.mean()), "mean_joint_minus_sum": float((jnt - sm).mean()),
                   "corr": float(np.corrcoef(jnt, sm)[0, 1]) if len(a) > 2 else None, "sign_disagree": float(np.mean(np.sign(jnt) != np.sign(sm))),
                   "positive_sum_positions": int(pos.sum()), "mean_joint_where_sum_positive": float(jnt[pos].mean()) if pos.any() else None,
                   "mean_sum_where_sum_positive": float(sm[pos].mean()) if pos.any() else None, "worst_abs_joint_minus_sum": float(np.max(np.abs(jnt - sm)))}
    res["D3"] = out
    log("D3 " + json.dumps(out) + f"; {time.time() - t:.0f}s")

# --- D4: update size (scale-normalised interpolation) ---
if "D4" in ONLY:
    t = time.time()
    s0 = np.std(scores_of(M0, bb0, cur_f, tok_f, dist_f))
    sp = np.std(scores_of(Mp, bbp, cur_f, tok_f, dist_f))
    ss = np.std(scores_of(Ms, bbs, cur_f, tok_f, dist_f))
    routes0 = [m.run(s)["routes"] for s in DEC]
    slots0 = sum(len(r) for rr in routes0 for r in rr)
    out = []
    for eta in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        row = {"eta": eta}
        for nm, (Mx, bx, sx) in (("measured", (Mp, bbp, sp)), ("shuffled", (Ms, bbs, ss))):
            Me = (1 - eta) * M0 / s0 + eta * Mx / sx
            be = (1 - eta) * bb0 / s0 + eta * bx / sx
            pol = ("matched", Me, be)
            ed, es_ = m.evaluate(DEC, pol), m.evaluate(SEL, pol)
            ch = sum(1 for s, rr0 in zip(DEC, routes0) for r, r0 in zip(m.run(s, pol)["routes"], rr0) for (j, _), (j0, _) in zip(r, r0) if j != j0)
            row[nm] = {"decision": ed["bits"], "decision_gain": e0["bits"] - ed["bits"], "select": es_["bits"], "slots_changed": ch / slots0}
        out.append(row)
        log(f"  D4 eta {eta:.2f}: measured decision {row['measured']['decision']:.4f} ({row['measured']['decision_gain']:+.4f}), select {row['measured']['select']:.4f}, "
            f"slots changed {row['measured']['slots_changed']:.1%}; shuffled {row['shuffled']['decision']:.4f} ({row['shuffled']['decision_gain']:+.4f}), changed {row['shuffled']['slots_changed']:.1%}")
    res["D4"] = {"scales": {"M0": s0, "M_p": sp, "shuffled": ss}, "rows": out}
    log(f"D4 done; {time.time() - t:.0f}s")

res["seconds"] = time.time() - t00
log("RESULT " + json.dumps(res))
