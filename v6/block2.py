"""EXPLORATORY (2026-12-06, QLM-BLK-001): a second contextual block on top of the first block's states.

Input: the first block's full state s_t (the 192 columns the readout reads: [e(cur) | r | H1 | K4], with the previous-
sentence read already in r), standardised by fixed column statistics. Output o_t (128 columns) is ADDED to the state's
[e(cur) | r] columns, so the frozen readout decodes it (no readout change; the readout can be refit afterwards).
Two independently learned parts, either or both:
  ATT  a second attention over the sentence's earlier states (the candidates of the first block's reads, at their own
       positions): b_tj = softmax_j((s_t Qa) . (s_j Ka)) -- contextual queries AND keys -- and contextual values
       v_j = s_j Va (192 x 128): o_t += sum_j b_tj v_j.
  INT  explicit second-order interactions of the state's named quantities (a factorised bilinear form, no activation):
       o_t += ((s_t P) * (s_t R)) O,  P, R 192 x m, O m x 128.
Learned by local credit through the frozen readout (the chain rule across one frozen stage), as every value and
addressing fit in this line. No neural layer: no activation, no hidden stack; one bilinear addressing and one explicit
product of linear projections of named quantities.
Prototype status: mechanism prototype (numpy reference); engine port pending."""
import os

import numpy as np
import scipy.sparse as sp

DS, DO = 192, 128  # state width read; output width (the [e(cur) | r] columns)
M = int(os.environ.get("BLK_M", "32"))  # INT rank


def shapes(arm, r=8, m=None):
    m = M if m is None else m
    out = []
    if "ATT" in arm:
        out += [("Qa", (DS, r)), ("Ka", (DS, r)), ("Va", (DS, DO))]
    if "INT" in arm:
        out += [("P", (DS, m)), ("R", (DS, m)), ("O", (m, DO))]
    return out


def unpack(arm, x, r=8, m=None):
    th, at = {}, 0
    for k, s in shapes(arm, r, m):
        n = s[0] * s[1]
        th[k] = x[at:at + n].reshape(s)
        at += n
    assert at == len(x), (at, len(x))
    return th


def init(arm, seed=0, r=8, m=None):
    rng = np.random.default_rng(seed)
    parts = []
    for k, s in shapes(arm, r, m):
        if k in ("Qa", "Ka", "P", "R"):
            parts.append(0.1 * rng.standard_normal(s).ravel() / np.sqrt(s[1]))
        else:  # Va, O start at zero: the block starts as the identity (o = 0)
            parts.append(np.zeros(s[0] * s[1]))
    return np.concatenate(parts)


class Pairs:
    """Attention structure: query row pos[i] reads candidate state row kn[i] (all earlier positions of the sentence)."""

    def __init__(self, pos, kn, n):
        self.pos, self.kn, self.n = np.asarray(pos, np.int64), np.asarray(kn, np.int64), n
        self.starts = np.flatnonzero(np.r_[True, self.pos[1:] != self.pos[:-1]]) if len(pos) else np.zeros(0, np.int64)
        self.segpos = self.pos[self.starts]

    def softmax(self, sc):
        mx = np.zeros(self.n)
        mx[self.segpos] = np.maximum.reduceat(sc, self.starts)
        ex = np.exp(sc - mx[self.pos])
        z = np.bincount(self.pos, ex, minlength=self.n)
        return ex / z[self.pos]

    def mat(self, w):
        return sp.csr_matrix((w, (self.pos, self.kn)), shape=(self.n, self.n))


def forward(arm, x, s, pr, keep=False):
    th = unpack(arm, x)
    o = np.zeros((len(s), DO))
    c = {}
    if "ATT" in arm:
        q, k = s @ th["Qa"], s @ th["Ka"]
        sc = (q[pr.pos] * k[pr.kn]).sum(1) if len(pr.pos) else np.zeros(0)
        b = pr.softmax(sc) if len(pr.pos) else sc
        v = s @ th["Va"]
        B = pr.mat(b)
        o += B @ v
        c.update(q=q, k=k, b=b, v=v, B=B)
    if "INT" in arm:
        a1, a2 = s @ th["P"], s @ th["R"]
        z = a1 * a2
        o += z @ th["O"]
        c.update(a1=a1, a2=a2, z=z)
    return (o, c, th) if keep else o


def backward(arm, s, pr, c, th, G, chunk=400000):
    """G = dL/do (n x 128). Returns the flat gradient in shapes() order."""
    out = {}
    if "ATT" in arm:
        out["Va"] = s.T @ (c["B"].T @ G)
        a = np.empty(len(pr.pos))
        for i in range(0, len(pr.pos), chunk):
            j = slice(i, i + chunk)
            a[j] = (G[pr.pos[j]] * c["v"][pr.kn[j]]).sum(1)
        b = c["b"]
        abar = np.bincount(pr.pos, b * a, minlength=pr.n)
        ds = b * (a - abar[pr.pos])
        D = pr.mat(ds)
        out["Qa"] = s.T @ (D @ c["k"])
        out["Ka"] = s.T @ (D.T @ c["q"])
    if "INT" in arm:
        dz = G @ th["O"].T
        out["O"] = c["z"].T @ G
        out["P"] = s.T @ (dz * c["a2"])
        out["R"] = s.T @ (dz * c["a1"])
    return np.concatenate([out[k].ravel() for k, _ in shapes(arm)])
