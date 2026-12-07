"""Diagnostic (ARCH-010): on LAMBADA dev copyable items, how well does each feature rank the target among the passage's
in-vocabulary content words? Features: the engine's lp, count, distance back (tokens) of the last mention, rarity."""
import json, os, sys
import numpy as np
sys.path.insert(0, "v6")
from engine_candidate import CandidateBackend
import lamdev as LD
be = CandidateBackend(sys.argv[1]); M = be.model
z = np.load("runs/explore/bnd005-dv3-ro100k.npz"); B = z["W"][-1]; SAL = B.max() - B
stop = set("the a an and to of in was he she it they his her i you that is on for with at as but had have be said not".split())
R = []
for t in LD.rows:
    ctx, tgt = t.rsplit(" ", 1)
    ids = be.encode(ctx); tid = be.encode(tgt)
    if len(tid) != 1 or tid[0] == be.unk or tgt not in ctx.split():
        continue
    s = be.session(4096)
    for x in ids:
        s.push_unscored(x)
    lp = np.asarray(s.next_log_probs())
    cand = {}
    for p, x in enumerate(ids):
        if x == be.unk or x == be.END or M.word(x) in stop or not M.word(x).isalpha():
            continue
        c = cand.setdefault(x, [0, 0]); c[0] += 1; c[1] = len(ids) - p
    if tid[0] not in cand:
        continue
    xs = list(cand)
    F = np.array([[lp[x], np.log1p(cand[x][0]), -np.log(cand[x][1]), SAL[x]] for x in xs])
    m = np.exp(lp[xs]).sum(); best_non = np.max(np.delete(lp, xs)); R.append((F, xs.index(tid[0]), len(xs), np.log(m), best_non, lp[xs]))
print("items", len(R), "mean candidates", np.mean([r[2] for r in R]))
for k, n in enumerate(["engine lp", "log count", "-log dist", "rarity"]):
    top1 = np.mean([np.argmax(F[:, k]) == y for F, y, *_ in R])
    print(f"  {n:10s} top1 among candidates {top1:.3f}")
# logistic (conditional logit) over candidates, 2-fold CV within LAMBADA dev (diagnostic only)
from scipy.optimize import minimize
def nll(w, D):
    t = 0
    for F, y, *_ in D:
        v = F @ w; m = v.max(); t -= v[y] - m - np.log(np.exp(v - m).sum())
    return t / len(D)
h = len(R) // 2
for a, b_ in ((R[:h], R[h:]), (R[h:], R[:h])):
    w = minimize(nll, np.zeros(4), args=(a,), method="L-BFGS-B").x
    print("  clogit w", np.round(w, 2), "held-out top1", np.mean([np.argmax(F @ w) == y for F, y, *_ in b_]))
# zero-sum potential: keep the engine's mass on S (in-context content words); re-weight within S by the clogit
pS, topnon, win = [], [], []
w = minimize(nll, np.zeros(4), args=(R[:h],), method="L-BFGS-B").x
for (F, y, n, lm, bn, l), use in zip(R, [False] * h + [True] * (len(R) - h)):
    if not use: continue
    v = F @ w; q = np.exp(v - v.max()); q /= q.sum()
    newl = lm + np.log(q)
    pS.append(np.exp(lm)); win.append(np.argmax(newl) == y and newl[y] > bn); topnon.append(np.exp(bn))
print("held-out half: mean p(S) %.3f, mean best non-S p %.3f, greedy-correct after zero-sum %.3f (base %.3f)" % (
    np.mean(pS), np.mean(topnon), np.mean(win), np.mean([ (r[5][r[1]] > r[4]) and np.argmax(r[5]) == r[1] for r in R[h:]])))
