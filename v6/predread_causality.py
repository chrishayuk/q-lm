"""PRED-READ causality and alignment qualification (2026-12-08, required before reading PRED-READ v2's results).

For the dev "fit" split (the arms' early-stopping set), the stories of the first N sentences:
 1. ALIGNMENT: the frame's token states S1 (rows a+1 .. b-1 of sentence i; row t predicts token t, its current word is
    token t-1) equal the states the incremental generation model computes when it has been given ONLY the story's earlier
    sentences (pushed) and this sentence (GenModel2: archd's numpy model, the one generation uses).
 2. CAUSALITY WITHIN A SENTENCE: a state row computed from the sentence's prefix equals the same row computed from the
    whole sentence (no later word reaches an earlier row).
 3. FEATURES: predread.raw_features' predicted target for sentence i equals the operator applied to states recomputed
    from sentences i-2 and i-1 alone; its partial state at row a+r equals the mean of the recomputed rows of words
    0..r-1; current and document targets likewise use earlier sentences only; the first sentences of a story have no
    target (has = 0).
    python3 v6/predread_causality.py [N_SENTENCES]   -> exits non-zero on any violation"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
sys.argv = ["predread", "pred"]
import predread as PR  # noqa: E402  (changes directory to the repository root)
G5, AD, G3 = PR.G5, PR.AD, PR.G3
TOL = 1e-8

st1 = AD.load_base(G5.BASE); win = int(st1["win"]); _, _, norm2, _, _ = AD.load(G5.STATE)
fr = AD.dev_frame(st1, win, norm2, False, "fit"); seqs = G3.SRC["fit"]
sid = [int(x) for x in open("data/ts/dev.txt.story")][:len(seqs)]
tr = np.load(f"{PR.OUT}/states-train.npz")
W = G5.ridge(np.stack([G5.feats(a, b) for a, b in zip(tr["Mp"], tr["Mc"])]), tr["Mn"])
G, has, P, K, S = PR.raw_features(fr, seqs, sid, W)
off = np.r_[0, np.cumsum([len(s) for s in seqs])]
gm = AD.GenModel2(G5.STATE)


def rows_of(ids):
    _, X2 = gm._block1(list(ids) + [G3.V])
    return (X2 - gm.mu2) / gm.sd2


worst = {"align": 0.0, "prefix": 0.0, "pred": 0.0, "partial": 0.0, "cur": 0.0, "doc": 0.0}; bad = []
ms, start = [], 0
for i in range(N):
    if i == 0 or sid[i] != sid[i - 1]:
        gm.reset(); ms = []
    ids = [int(t) for t in seqs[i][:-1]]            # the sentence's words (the last token is END)
    a, b = off[i], off[i + 1]
    full = rows_of(ids)
    worst["align"] = max(worst["align"], float(np.abs(full[1:len(ids) + 1] - S[a + 1:b]).max()) if ids else 0.0)
    for r in range(1, len(ids)):
        pre = rows_of(ids[:r])
        worst["prefix"] = max(worst["prefix"], float(np.abs(pre[:r + 1] - full[:r + 1]).max()))
    for r in range(1, b - a):
        exp = full[1:r + 1].mean(0)
        worst["partial"] = max(worst["partial"], float(np.abs(P[a + r] - exp).max()))
    if np.abs(P[a]).max() != 0:
        bad.append(f"sentence {i}: partial state nonzero before the first word")
    k = len(ms)
    for name, need in (("cur", 1), ("doc", 1), ("pred", 2)):
        if k < need:
            if has[name][a:b].any():
                bad.append(f"sentence {i}: {name} target present with only {k} earlier sentences")
            continue
        exp = {"cur": ms[-1], "doc": np.mean(ms, 0), "pred": (G5.feats(ms[-2], ms[-1]) @ W) if k >= 2 else None}[name]
        worst[name] = max(worst[name], float(np.abs(G[name][a:b] - exp).max()))
    ms.append(full[1:len(ids) + 1].mean(0) if ids else np.zeros(S.shape[1]))
    gm.push(ids)

for k, v in worst.items():
    print(f"{k:8s} max |diff| {v:.3e}" + ("" if v < TOL else "  VIOLATION"))
for x in bad:
    print("VIOLATION", x)
ok = all(v < TOL for v in worst.values()) and not bad
print(f"{N} sentences: causality and alignment {'QUALIFIED' if ok else 'FAILED'}")
sys.exit(0 if ok else 1)
