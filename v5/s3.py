"""S3.0: rewrite rules that construct conjunction features on the current node (plan revision 3).

A rule reads two feature types of the node state after S2 and writes their pair as a new
feature. The node state at the current node a (the last word of the prefix):
- a, class(a), role(a) (the HMM role: the argmax of the forward posterior after reading a);
- the reads of S2-multi (b with weight alpha), each with class(b), role(b) and the distance band
  of b's most recent occurrence (the engine's write keeps no provenance: an approximation).

Each rule's feature is decoded as S2's read feature is, backed off to P(y | a):

    f(y) = sum_i w_i [log((c_i(y) + BETA P(y | a)) / (n_i + BETA)) - log P(y | a)]

Counts come from every training sentence over every earlier position (as S2 counts P(y | a, b)),
stored as sorted (key, next token) codes with counts.

`descriptor` gives the native decoder's structured form (a constant background plus sparse
overrides); `dense` is an independent dense reference for parity.
Prototype status: mechanism prototype; S3 rewrite rules: counted conjunction features on the current node, backed
off -> not ported; parity: none (its own dense reference against its descriptor form).
"""
import numpy as np

BETA = 1.0
BANDS = (1, 3, 7)  # distance 1 | 2-3 | 4-7 | 8+


def band(d):
    return 0 if d <= BANDS[0] else 1 if d <= BANDS[1] else 2 if d <= BANDS[2] else 3


def _bands(d):
    return np.where(d <= BANDS[0], 0, np.where(d <= BANDS[1], 1, np.where(d <= BANDS[2], 2, 3)))


# kind: "cur" (current node only, weight 1), "read" (one per read, weight alpha), "pair" (per
# ordered pair of reads, weight alpha1 alpha2). Parts are for the S3-additive control.
RULES = {
    "role.word": ("cur", ["role"]),
    "role.read": ("read", ["role", "read"]),
    "class.read": ("read", ["class", "read"]),
    "word.readclass": ("read", ["readclass"]),
    "word.readrole": ("read", ["readrole"]),
    "role.readrole": ("read", ["role", "readrole"]),
    "word.read.band": ("read", ["read.band"]),
    "readclass.readclass": ("pair", ["readclass"]),
    # unary parts (the S3-additive control)
    "role": ("cur", []),
    "class": ("cur", []),
    "read": ("read", []),
    "readclass": ("read", []),
    "readrole": ("read", []),
    "read.band": ("read", []),
}
CANDIDATES = [r for r in RULES if RULES[r][1]]


SMOOTH = "const"  # "const": BETA for every key (S2's form); "wb": Witten-Bell, beta = the key's distinct successors


def _beta(ys):
    return float(len(ys)) if SMOOTH == "wb" else BETA


class S3:
    def __init__(self, enc, V, hard, hmm, rules, C1, N1, U, log=print):
        self.V1, self.END, self.START = V + 1, V, V + 1
        self.rules = list(rules)
        self.hmm = hmm
        self.W = V + 2  # word codes, START included
        h = np.asarray(hard, dtype=np.int64)[:V]
        self.Cs = int(h.max()) + 3
        self.cl = np.concatenate([h, [self.Cs - 2, self.Cs - 1]])  # END, START
        self.K = hmm.A.shape[0]
        self.R = self.K + 1  # START role
        self.C1, self.N1, self.U = C1, N1, U
        self._tril, self._trip = {}, {}
        codes = {r: [] for r in self.rules}
        tab = {r: (np.zeros(0, np.int64), np.zeros(0, np.int64)) for r in self.rules}
        for i, s in enumerate(enc):
            seq = np.array(list(s) + [self.END], dtype=np.int64)
            roles = self.roles(seq)
            for r in self.rules:
                codes[r].append(self._events(r, seq, roles))
            if i % 5000 == 4999 or i == len(enc) - 1:
                for r in self.rules:
                    tab[r] = _merge(tab[r], codes[r])
                    codes[r] = []
                if i % 25000 == 24999:
                    log(f"S3 counts: {i + 1} sentences; " + ", ".join(f"{r} {len(tab[r][0])}" for r in self.rules))
        self.tab = {}
        for r in self.rules:
            c, n = tab[r]
            keys = c // self.V1
            flag = np.r_[True, keys[1:] != keys[:-1]] if len(keys) else np.zeros(0, bool)
            st = np.flatnonzero(flag)
            uk = keys[st]
            en = np.r_[st[1:], len(keys)]
            nk = np.add.reduceat(n, st) if len(st) else np.zeros(0, np.int64)
            self.tab[r] = (c % self.V1, n, uk, st, en, nk)
        self.entries = sum(len(t[0]) for t in self.tab.values())
        log(f"S3 counts done: {len(enc)} sentences, {self.entries} (key, next token) entries over {len(self.rules)} rules")

    # --- the node state -------------------------------------------------------------------------
    def roles(self, seq):
        """Role (argmax of the forward posterior after reading the token) for each token of seq."""
        h = self.hmm
        a, out = h.pi, np.empty(len(seq), np.int64)
        for t, y in enumerate(seq):
            post = a * h.E[:, y]
            post /= post.sum()
            out[t] = int(np.argmax(post))
            a = post @ h.A
        return out

    def _key(self, r, a, ca, ra, b=None, cb=None, rb=None, bd=None, cb2=None):
        W, Cs, R = self.W, self.Cs, self.R
        return {"role.word": lambda: ra * W + a, "role.read": lambda: ra * W + b, "class.read": lambda: ca * W + b,
                "word.readclass": lambda: a * Cs + cb, "word.readrole": lambda: a * R + rb, "role.readrole": lambda: ra * R + rb,
                "word.read.band": lambda: (a * W + b) * 4 + bd, "readclass.readclass": lambda: cb * Cs + cb2,
                "role": lambda: ra + 0 * a, "class": lambda: ca + 0 * a, "read": lambda: b, "readclass": lambda: cb,
                "readrole": lambda: rb, "read.band": lambda: b * 4 + bd}[r]()

    def _events(self, r, seq, roles):
        L = len(seq)
        prevw = np.r_[self.START, seq[:-1]]  # the current node's word, for predicting seq[t]
        prevr = np.r_[self.K, roles[:-1]]
        kind = RULES[r][0]
        if kind == "cur":
            a = prevw
            return self._key(r, a, self.cl[a], prevr) * self.V1 + seq
        if kind == "read":
            if L not in self._tril:
                self._tril[L] = np.tril_indices(L, -2)  # (t, j) with j <= t - 2: earlier than the current node
            t, j = self._tril[L]
            a = prevw[t]
            b = seq[j]
            return self._key(r, a, self.cl[a], prevr[t], b, self.cl[b], roles[j], _bands(t - 1 - j)) * self.V1 + seq[t]
        if L not in self._trip:
            tt, j1, j2 = [], [], []
            for t in range(3, L):
                x, z = np.triu_indices(t - 1, 1)
                tt.append(np.full(len(x), t))
                j1.append(x)
                j2.append(z)
            self._trip[L] = tuple(np.concatenate(v) if v else np.zeros(0, np.int64) for v in (tt, j1, j2))
        t, j1, j2 = self._trip[L]
        a = prevw[t]
        return self._key(r, a, self.cl[a], prevr[t], cb=self.cl[seq[j1]], cb2=self.cl[seq[j2]]) * self.V1 + seq[t]

    def state(self, prefix, reads, roles=None):
        """The node state at the end of a prefix: (a, class(a), role(a)) and the reads with
        (alpha, b, class(b), role(b), band). reads: [(alpha, b)] merged over heads."""
        prefix = np.asarray(prefix, dtype=np.int64)
        if roles is None:
            roles = self.roles(prefix) if len(prefix) else np.zeros(0, np.int64)
        a = int(prefix[-1]) if len(prefix) else self.START
        ra = int(roles[-1]) if len(prefix) else self.K
        rs = []
        cur = len(prefix) - 1
        for al, b in reads:
            hits = np.flatnonzero(prefix[:cur] == b)
            if len(hits):
                j = int(hits[-1])
                rs.append((al, int(b), int(self.cl[b]), int(roles[j]), band(cur - j), j))
        rs.sort(key=lambda x: x[5])  # by position: pairs keep which came first
        return a, int(self.cl[a]), ra, rs

    def instances(self, r, st):
        a, ca, ra, rs = st
        kind = RULES[r][0]
        if kind == "cur":
            return [(1.0, int(self._key(r, a, ca, ra)))]
        if kind == "read":
            return [(al, int(self._key(r, a, ca, ra, b, cb, rb, bd))) for al, b, cb, rb, bd, _ in rs]
        return [(x[0] * z[0], int(self._key(r, a, ca, ra, cb=x[2], cb2=z[2]))) for i, x in enumerate(rs) for z in rs[i + 1:]]

    def lookup(self, r, key):
        ys, n, uk, st, en, nk = self.tab[r]
        i = np.searchsorted(uk, key)
        if i < len(uk) and uk[i] == key:
            return ys[st[i]:en[i]], n[st[i]:en[i]], int(nk[i])
        return None

    def _pa(self, a):
        c1, n1 = self.C1[a], self.N1[a]
        return c1, n1

    def descriptor(self, r, st):
        """The rule's feature as (cst, -1, -1, None, None, support, values): structured, exact."""
        a = st[0]
        c1, n1 = self._pa(a if a != self.START else -1)
        pa = lambda y: (c1.get(int(y), 0) + BETA * self.U[y]) / (n1 + BETA)
        cst, parts = 0.0, []
        for w, key in self.instances(r, st):
            hit = self.lookup(r, key)
            if hit is None:
                continue
            ys, cs, nk = hit
            bt = _beta(ys)
            cst += w * np.log(bt / (nk + bt))
            parts.append((w, ys, cs, nk, bt))
        supp = np.unique(np.concatenate([p[1] for p in parts])) if parts else np.zeros(0, np.int64)
        if not len(supp):
            return (float(cst), -1, -1, None, None, supp, np.zeros(0))
        pav = np.array([pa(y) for y in supp])
        vals = np.full(len(supp), cst)
        for w, ys, cs, nk, bt in parts:
            idx = np.searchsorted(supp, ys)
            vals[idx] += w * (np.log((cs + bt * pav[idx]) / (nk + bt)) - np.log(pav[idx]) - np.log(bt / (nk + bt)))
        return (float(cst), -1, -1, None, None, supp.astype(np.int64), vals)

    def dense(self, r, st):
        """Independent dense reference of the same feature (every token, from the formula)."""
        a = st[0]
        c1, n1 = self._pa(a if a != self.START else -1)
        cvec = np.zeros(self.V1)
        for y, c in c1.items():
            cvec[y] = c
        pa = (cvec + BETA * self.U) / (n1 + BETA)
        f = np.zeros(self.V1)
        for w, key in self.instances(r, st):
            hit = self.lookup(r, key)
            if hit is None:
                continue
            ys, cs, nk = hit
            c = np.zeros(self.V1)
            c[ys] = cs
            bt = _beta(ys)
            f += w * (np.log((c + bt * pa) / (nk + bt)) - np.log(pa))
        return f


def _merge(prev, new):
    if not new:
        return prev
    c = np.concatenate([prev[0]] + new)
    w = np.concatenate([prev[1]] + [np.ones(len(x), np.int64) for x in new])
    if not len(c):
        return prev
    o = np.argsort(c, kind="stable")
    c, w = c[o], w[o]
    st = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    return c[st], np.add.reduceat(w, st)
