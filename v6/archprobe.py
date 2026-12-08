"""ARCH-PROBE (2026-12-08, diagnostic only): is argument-role information in the token states that a later sentence's
read would see? Sentences: ARCH-S's argument templates' contexts (A: "{x} gave {y} a {o} ." and B with the names
swapped; identical word bags). For every NAME token, label = agent (the name before the verb) or not. A ridge-logistic
probe is trained on three templates' verbs and tested on the held-out fourth (leave-one-template-out), with names also
split (train on 3 pairs, test on the other 3), so neither the verb nor the name identity can carry the label.
Representations (single sentence, no story):
  emb      e(w) (no context: chance by construction)
  x0       the first pass's state X0 at the source row the story read uses (hist.Hist's row = the token's index)
  s1       the first block's output there (first pass + INT; the material ARCH-D's second read reads)
  s1next   the same at the NEXT row (the row whose current word is the token, if rows predict the next word)
    python3 v6/archprobe.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.argv = ["archprobe"]
import gen003 as G3  # noqa: E402
import block2 as K2  # noqa: E402
import core  # noqa: E402
import archs as S  # noqa: E402

D = G3.D
st1 = dict(np.load("runs/explore/bnd005-dv3-ro100k.npz"))
NORM = np.load("runs/explore/blk001-norm.npz"); MU, SD = NORM["mu"], NORM["sd"]
TH = G3.theta("H2xL+R")


def states(sent):
    seq = [core.wid[w] for w in sent.split()] + [G3.V]
    F = G3.frame(G3.pairs_safe([seq]), [seq], G3.pF)
    X = G3.X_of(F, TH)
    X2 = X.copy(); X2[:, :K2.DO] += K2.forward("INT", st1["INT"], (X - MU) / SD, None)
    return seq, F["X0"], X2


rows = []
for cat, ti, (a, b, ca, cb) in S.items():
    if cat != "arg":
        continue
    for which, sent in (("A", a), ("B", b)):
        seq, X0, X2 = states(sent)
        ws = sent.split()
        verb_at = 1  # every arg template: NAME VERB ...
        names = [(i, w) for i, w in enumerate(ws) if any(w in p for p in S.NAMES)]
        for i, w in names[:2]:
            nxt = min(i + 1, len(seq) - 1)
            rows.append({"t": ti, "name": w, "agent": int(i < verb_at), "emb": G3.EMB[seq[i]],
                         "x0": X0[i], "s1": (X2[i] - MU) / SD, "s1next": (X2[nxt] - MU) / SD})
print(f"{len(rows)} name tokens from {len(set(r['t'] for r in rows))} templates", flush=True)


def probe(key, lam=1.0):
    acc = []
    pairs = [set(p) for p in S.NAMES]
    for hold in sorted(set(r["t"] for r in rows)):
        for split in (0, 1):
            trn_names = set().union(*pairs[split * 3:split * 3 + 3])
            tr = [r for r in rows if r["t"] != hold and r["name"] in trn_names]
            te = [r for r in rows if r["t"] == hold and r["name"] not in trn_names]
            X = np.array([r[key] for r in tr]); y = np.array([r["agent"] for r in tr]) * 2 - 1.0
            mu, sd = X.mean(0), X.std(0) + 1e-6
            Xs = (X - mu) / sd
            w = np.linalg.solve(Xs.T @ Xs + lam * len(X) * np.eye(X.shape[1]), Xs.T @ y)
            Xt = (np.array([r[key] for r in te]) - mu) / sd
            acc.append(((Xt @ w > 0) == (np.array([r["agent"] for r in te]) == 1)).mean())
    return float(np.mean(acc)), float(np.min(acc))


for key in ("emb", "x0", "s1", "s1next"):
    m, lo = probe(key)
    print(f"{key:7s} held-out-template accuracy {m:.3f} (worst template {lo:.3f})", flush=True)
