"""QLM-BLOCK-001 S1: contextual roles, an HMM learned by Baum-Welch (EM by counting).

Each token's role is the forward posterior over K hidden states given the sentence so far:
a soft, contextual, multi-valued feature, unlike a static class. States are initialised from
v2's first class model (its C classes, plus one end state), so the matched static control
(S1-static) is that class model itself, at the same capacity.

The predictive distribution, P(y | prefix) = (alpha_t A) E[:, y], is a full distribution over
the vocabulary and END, usable as a component by composite.py and generate.py.

    python3 -I -u v5/hmm.py DIR N ITERS OUT.npz
Prototype status: mechanism prototype; HMM contextual roles: Baum-Welch EM by counting, forward posteriors ->
qlm-train::hmm (qlm.Hmm); the forward filter also in qlm-block::role; parity: reference for engine
python/tests/test_hmm_parity.py and tools/engine_parity.py.
"""
import math, os, sys, time

import numpy as np


class HMM:
    """pi: K, A: K x K, E: K x (V + 1). END is token V."""

    story = False
    bindings = 0

    def __init__(self, pi, A, E, wid):
        self.pi, self.A, self.E, self.wid = pi, A, E, wid
        self.V1 = E.shape[1]
        self.bindings = int((A > 1e-9).sum() + (E > 1e-9).sum())

    @classmethod
    def load(cls, path, wid):
        z = np.load(path)
        return cls(z["pi"], z["A"], z["E"], wid)

    def forward(self, ids):
        """Normalised forward posteriors over states after each token, and each token's probability."""
        a = self.pi
        out, probs = [], []
        for y in ids:
            pred = a @ self.E  # P(next token) before seeing y is (a) @ E with a the predictive state
            probs.append(float(pred[y]))
            post = a * self.E[:, y]
            post /= post.sum()
            out.append(post)
            a = post @ self.A
        return out, probs

    def full_dist(self, sent_ids):
        """P(next | sentence prefix) over all tokens (a story=False component's full distribution)."""
        a = self.pi
        for y in sent_ids:
            post = a * self.E[:, y]
            a = (post / post.sum()) @ self.A
        return a @ self.E

    def probs(self, s):
        ids = [self.wid[w] for w in s] + [self.V1 - 1]
        return self.forward(ids)[1]

    def roles(self, s):
        """Each token's role posterior (after reading it): the contextual feature for S2 and S3."""
        ids = [self.wid[w] for w in s] + [self.V1 - 1]
        return self.forward(ids)[0]


def train(enc, V, hard, C, iters, dev_ids=None, log=print):
    """Baum-Welch on sentences (lists of word ids), END appended; K = C + 1 (the end state)."""
    K, V1, END = C + 1, V + 1, V
    counts = np.bincount([w for s in enc for w in s], minlength=V1).astype(float)
    E = np.full((K, V1), 1e-6)
    for w in range(V):
        if counts[w] > 0 and hard[w] < C:
            E[hard[w], w] += counts[w]
    E[C, END] += len(enc)
    E /= E.sum(1, keepdims=True)
    A = np.full((K, K), 1e-3)
    pi = np.full(K, 1e-3)
    for s in enc:
        st = [hard[w] if hard[w] < C else C for w in s] + [C]
        pi[st[0]] += 1
        for x, y in zip(st, st[1:]):
            A[x, y] += 1
    A /= A.sum(1, keepdims=True)
    pi /= pi.sum()
    for it in range(iters):
        t0 = time.time()
        An, En, pin, ll = np.zeros((K, K)), np.zeros((K, V1)), np.zeros(K), 0.0
        for s in enc:
            ids = s + [END]
            T = len(ids)
            al = np.empty((T, K))
            c = np.empty(T)
            a = pi * E[:, ids[0]]
            c[0] = a.sum()
            al[0] = a / c[0]
            for t in range(1, T):
                a = (al[t - 1] @ A) * E[:, ids[t]]
                c[t] = a.sum()
                al[t] = a / c[t]
            ll += np.log(c).sum()
            be = np.ones(K)
            g = al[T - 1] * be
            En[:, ids[T - 1]] += g / g.sum()
            for t in range(T - 2, -1, -1):
                eb = E[:, ids[t + 1]] * be
                An += np.outer(al[t], eb) * A / c[t + 1]
                be = (A @ eb) / c[t + 1]
                g = al[t] * be
                En[:, ids[t]] += g / g.sum()
            pin += g / g.sum()
        A = (An + 1e-3) / (An + 1e-3).sum(1, keepdims=True)
        E = (En + 1e-6) / (En + 1e-6).sum(1, keepdims=True)
        pi = (pin + 1e-3) / (pin + 1e-3).sum()
        msg = f"  iteration {it + 1}: train {-ll / sum(len(s) + 1 for s in enc) / math.log(2):.4f} bits"
        if dev_ids:
            h = HMM(pi, A, E, None)
            dl = sum(-math.log2(max(p, 1e-300)) for ids in dev_ids for p in h.forward(ids)[1])
            msg += f", dev 0-999 {dl / sum(map(len, dev_ids)):.4f} bits"
        log(msg + f" ({time.time() - t0:.0f}s)")
    return pi, A, E


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "v2"))
    import core

    d, n, iters, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    core.setup(d, n)
    hard, C, _ = core.learn(np.arange(core.V), 256, 1)  # v2's first class model
    dev_ids = [[core.wid[w] for w in s] + [core.END] for s in core.dev[:1000]]
    print(f"{d} n={n}: HMM with {C} class-initialised states + 1 end state, {iters} Baum-Welch iterations")
    pi, A, E = train(core.enc, core.V, hard, C, iters, dev_ids)
    np.savez(out, pi=pi, A=A, E=E)
    print(f"saved {out}")
