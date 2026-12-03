"""QLM-BLOCK-001 S2.0 (docs/qlm-block-001-s2-plan.md, revision 1): content-based attention inside
the sentence, with relevance learned by downstream value.

At each position the query is the current word a (the last word read; START at the sentence
start). The keys are the earlier words of the same sentence. The block:
- **addresses** the top TOP earlier nodes by relevance R(a, k);
- **reads** a feature b of each (by arm: the word, or its class);
- **decodes:** P(y) = sum_j alpha_j P(y | a, b_j) + (1 - sum_j alpha_j) P(y | a), with
  alpha_j = R_j / (sum R + 1). P(y | a, b) backs off to P(y | a), which backs off to the
  unigram.

**Relevance, cross-fitted:** decoder counts from half A of the training sentences; for each
(a, k), the mean gain in bits on half B of reading k's feature over decoding from a alone. Pairs
with at least MIN_N occurrences and positive mean gain are kept. The final decoder counts use
all training sentences.

**Controls:**
- dist: reads the node DIST words before the current one;
- random: reads up to TOP earlier nodes at random (seeded by the prefix, so scoring and
  sampling agree), with R = 1 each;
- dist4: the TOP nearest earlier nodes, R = 1 each (matched read budget);
- randmass: TOP random earlier nodes, each at the identity arm's mean learned relevance
  (matched budget and attention mass).

A sentence-level component (story=False) for composite.py, with full_dist for generate.py.
Prototype status: mechanism prototype; S2 content attention: cross-fitted counted relevance R(a, k), damped reads,
back-off read decoder -> not ported (v5/s2joint.py runs its addressing as a qlm-wgraph lift operation); parity: none.
"""
import collections, math, random

import numpy as np

TOP, MIN_N, BETA, DIST = 4, 5, 1.0, 3
START = -1


class S2:
    story = False

    def __init__(self, enc, V, mode, cls=None, p_uni=None, wid=None, log=print, address="word", keep_gains=False):
        self.V1, self.END, self.mode, self.wid = V + 1, V, mode, wid
        self.cls = cls
        self.p_uni = p_uni
        read = (lambda w: w) if mode in ("identity", "dist", "random", "dist4", "randmass") else (lambda w: int(cls[w]) if w < len(cls) else -1)
        self.read = read
        # address = "word": relevance over (current word, key word); "class": over (current class, key class)
        # (S2-multi op 2). The read is the key node's feature either way.
        self.address_kind = address
        cl = lambda w: int(cls[w]) if (cls is not None and 0 <= w < len(cls)) else -1
        self.qkey = (lambda a, k: (a, k)) if address == "word" else (lambda a, k: (cl(a) if a >= 0 else a, cl(k)))
        half = len(enc) // 2
        A, B = enc[:half], enc[half:]
        # 1. decoder counts on A (for the cross-fitted relevance)
        C1a, N1a, C2a, N2a = self._count(A)
        # 2. relevance from B
        G, M = collections.Counter(), collections.Counter()
        if mode in ("identity", "class", "randmass"):
            for s in B:
                seq = s + [self.END]
                for t, y in enumerate(seq):
                    a = seq[t - 1] if t >= 1 else START
                    pa = self._pa(C1a, N1a, a, y)
                    for j in range(0, t - 1):
                        k = seq[j]
                        b = read(k)
                        pab = (C2a[(a, b)].get(y, 0) + BETA * pa) / (N2a[(a, b)] + BETA)
                        G[self.qkey(a, k)] += math.log2(pab / pa)
                        M[self.qkey(a, k)] += 1
        self.R = {key: G[key] / m for key, m in M.items() if m >= MIN_N and G[key] > 0}
        if keep_gains:  # the raw cross-fitted table, for learned (e.g. bilinear) relevance (QLM-EMBED-001 E2a)
            self.G_raw, self.M_raw = G, M
        self.mean_r = sum(self.R.values()) / max(len(self.R), 1)  # randmass: the identity arm's mean relevance
        # 3. final decoder counts on all
        self.C1, self.N1, self.C2, self.N2 = self._count(enc)
        self.bindings = len(self.R) + sum(len(c) for c in self.C2.values())
        log(f"S2.0 ({mode}): {len(self.R)} relevance pairs kept (of {len(M)} counted on half B), "
            f"{len(self.C2)} decoder conjunction keys")

    def _count(self, sents):
        C1, N1 = collections.defaultdict(collections.Counter), collections.Counter()
        C2, N2 = collections.defaultdict(collections.Counter), collections.Counter()
        for s in sents:
            seq = s + [self.END]
            for t, y in enumerate(seq):
                a = seq[t - 1] if t >= 1 else START
                C1[a][y] += 1
                N1[a] += 1
                for j in range(0, t - 1):
                    b = self.read(seq[j])
                    C2[(a, b)][y] += 1
                    N2[(a, b)] += 1
        return C1, N1, C2, N2

    def _pa(self, C1, N1, a, y):
        return (C1[a].get(y, 0) + BETA * self.p_uni(y)) / (N1[a] + BETA)

    def _reads(self, prefix):
        """(alpha_j, b_j) for the addressed earlier nodes of a sentence prefix (word ids)."""
        t = len(prefix)
        a = prefix[-1] if prefix else START
        earlier = prefix[:-1]
        if not earlier:
            return a, []
        if self.mode == "dist":
            j = t - 1 - DIST
            sel = [(1.0, earlier[j])] if j >= 0 else []
        elif self.mode == "random":
            rng = random.Random(hash(tuple(prefix)) & 0xFFFFFFFF)
            ks = rng.sample(earlier, min(TOP, len(earlier)))
            sel = [(1.0, k) for k in ks]
        elif self.mode == "dist4":  # matched read budget: the TOP nearest earlier nodes
            sel = [(1.0, k) for k in earlier[-TOP:]]
        elif self.mode == "randmass":  # matched read budget and mass: random nodes, each at the learned arm's mean relevance
            rng = random.Random(hash(tuple(prefix)) & 0xFFFFFFFF)
            ks = rng.sample(earlier, min(TOP, len(earlier)))
            sel = [(self.mean_r, k) for k in ks]
        else:
            sc = [(self.R.get((a, k), 0.0), j, k) for j, k in enumerate(earlier)]
            sc = sorted([x for x in sc if x[0] > 0], key=lambda x: (-x[0], x[1]))[:TOP]  # ties by node index (the engine's rule)
            sel = [(r, k) for r, _, k in sc]
        z = sum(r for r, _ in sel) + 1.0
        return a, [(r / z, self.read(k)) for r, k in sel]

    def prob(self, prefix, y):
        a, reads = self._reads(prefix)
        pa = self._pa(self.C1, self.N1, a, y)
        p = (1 - sum(al for al, _ in reads)) * pa
        for al, b in reads:
            p += al * (self.C2[(a, b)].get(y, 0) + BETA * pa) / (self.N2[(a, b)] + BETA)
        return p

    def probs(self, s):
        ids = [self.wid[w] for w in s] + [self.END]
        return [max(self.prob(ids[:t], y), 1e-12) for t, y in enumerate(ids)]

    def full_dist(self, sent):
        """P(next | sentence prefix) over all tokens (generate.py's hook)."""
        a, reads = self._reads(list(sent))
        U = np.array([self.p_uni(y) for y in range(self.V1)])
        pa = U * BETA
        for y, c in self.C1[a].items():
            pa[y] += c
        pa /= self.N1[a] + BETA
        out = (1 - sum(al for al, _ in reads)) * pa
        for al, b in reads:
            v = BETA * pa.copy()
            for y, c in self.C2[(a, b)].items():
                v[y] += c
            out += al * v / (self.N2[(a, b)] + BETA)
        return out
