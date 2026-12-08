"""Engine requirement 6 spike (2026-12-08, labelled research spike): the exact arithmetic of ARCH-D's vector read, and a
parity fixture for a port. The arm is D1, the simplest one that carries the whole ARCH-D effect: STATIC addressing (the
first read's form) over the window's token nodes, and a read that returns each node's DENSE vector.

Per document (as archd.GenModel2):
  node vector   x_j = (X2[row(j)] - mu2) / sd2   192 f64; X2 = the frozen first block's output (first pass + story read +
                INT); row(j) = the row whose CURRENT word is w_j (row j+1 of its sentence frame), written when the sentence
                is pushed, i.e. with the story read over the sentences before it
  window        the content tokens of the last WIN = 3 sentences, distance d_j = 0 for the previous sentence
  score         s_tj = (q_t Q2) . (e(w_j) K2) + beta2[d_j]        q_t = first-pass query features (128) at position t
  weights       b_t = softmax_j(s_t)
  read          r_t = sum_j b_tj x_j                                (192: the node vectors, not lexical rows)
  output        X2[t, D:2D] += r_t V2                               (V2: 192 x 96), then the frozen readout
    python3 v6/archd_fixture.py [STATE]   -> runs/archd/fixture-d1.npz (and a check that it reproduces GenModel2)"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.argv = sys.argv[:1] + sys.argv[1:]
import archd as AD  # noqa: E402  (imports gen003: changes directory to the repository root)
import gmscore as GM  # noqa: E402
import pre01 as P  # noqa: E402

state = sys.argv[1] if len(sys.argv) > 1 else "runs/explore/archd-d1.npz"
gm = AD.GenModel2(state); th = gm.th2
assert "Q2" in th and "V2" in th and "Kc" not in th, "fixture is for the static-addressing arm (D1)"
st = P._stories()[5]  # a development story (dev 0-999 region; no item set or confirmation data)
for s in st[:3]:
    gm.push(GM.ids(s))
cand = GM.ids(st[3])
F, X2 = gm._block1(cand + [AD.G3.V])
h = gm.h2[::-1]
toks = np.concatenate([x[0] for x in h]); xs = np.concatenate([x[1] for x in h])
dist = np.concatenate([np.full(len(x[0]), d) for d, x in enumerate(h)])
q = F["X0"][:, AD.D:]
S = (q @ th["Q2"]) @ (AD.G3.EMB[toks] @ th["K2"]).T + th["beta2"][dist]
B = np.exp(S - S.max(1, keepdims=True)); B /= B.sum(1, keepdims=True)
R = B @ xs
out = R @ th["V2"]
# check: the fixture's arithmetic reproduces GenModel2's logits exactly
X3 = X2.copy(); X3[:, AD.D:2 * AD.D] += out
Z = X3 @ gm.st["W"][:-1] + gm.st["W"][-1]
Zg = gm.logits(cand, all_positions=True)
err = float(np.abs(Z[:len(Zg)] - Zg).max())  # GenModel2 scores the prefix without END
np.savez("runs/archd/fixture-d1.npz", node_vectors=xs, node_tokens=toks, node_distance=dist, query=q, Q2=th["Q2"],
         K2=th["K2"], beta2=th["beta2"], emb_rows=AD.G3.EMB[toks], scores=S, weights=B, read=R, V2=th["V2"], output=out,
         block1=X2, mu2=gm.mu2, sd2=gm.sd2)
print(f"fixture: {len(toks)} nodes, {len(q)} query positions; max |logits - GenModel2| = {err:.1e}")
assert err < 1e-9
