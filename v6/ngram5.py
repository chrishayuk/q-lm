"""ARCH-018: the exact-context memory at order 5 (interpolated Kneser-Ney, D 0.75), same training text and token ids as
v6/ngram.py. Rows are (context packed into an int64: up to 4 tokens x 14 bits, next token), sorted.
    python3 v6/ngram5.py build SPEC OUT.npz [EXTRA.txt]
EXTRA.txt (ARCH-033): an additional pre-training text appended to the training text (one sentence per line, as train.txt)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
B = 14; D = 0.75; N = 5


def pack(t, i0, k, n):
    c = np.zeros(n, np.int64)
    for j in range(k):
        c = (c << B) | t[i0 + j:i0 + j + n]
    return c


def uniq(ctx, w):
    o = np.lexsort((w, ctx)); ctx, w = ctx[o], w[o]
    new = np.r_[True, (np.diff(ctx) != 0) | (np.diff(w) != 0)]
    idx = np.flatnonzero(new); cnt = np.diff(np.r_[idx, len(ctx)])
    return ctx[idx], w[idx], cnt


def build(spec, out, extra=None):
    import lamdev as LD
    be = LD.load(spec); toks = []
    srcs = [os.path.join(os.path.dirname(HERE), "data/ts/train.txt")] + ([extra] if extra else [])
    for src in srcs:
        for l in open(src):
            toks.extend(be.encode(l.strip().lower())); toks.append(be.END)
    t = np.array(toks, np.int64); V = be.END + 1; arr = {"V": np.array(V)}
    rows = {}
    for k in range(1, N + 1):
        n = len(t) - k + 1
        rows[k] = uniq(pack(t, 0, k - 1, n), t[k - 1:k - 1 + n])
    for k in range(1, N + 1):
        ctx, w, c = rows[k]
        if k < N:  # continuation counts: distinct left extensions of (ctx, w)
            c5, w5, _ = rows[k + 1]
            cc, ww, cnt = uniq(c5 & ((1 << (B * (k - 1))) - 1) if k > 1 else np.zeros_like(c5), w5)
            o = np.lexsort((w, ctx)); assert np.all(o == np.arange(len(o)))
            pos = np.searchsorted(ctx * (1 << B) + w, cc * (1 << B) + ww) if k < 4 else None
            if pos is None:  # (ctx << 14 | w) overflows at k = 4 (3-token ctx = 42 bits -> 56 bits fine); k=4 ok
                pos = np.searchsorted(ctx * (1 << B) + w, cc * (1 << B) + ww)
            c = np.zeros(len(ctx), np.int64); c[pos] = cnt
        arr[f"c{k}"] = ctx; arr[f"w{k}"] = w; arr[f"n{k}"] = c
    np.savez(out, **arr)


class NGram5:
    def __init__(self, path):
        z = np.load(path); self.V = int(z["V"])
        self.r = {k: (z[f"c{k}"], z[f"w{k}"], z[f"n{k}"].astype(float)) for k in range(1, N + 1)}
        p1 = np.zeros(self.V); np.add.at(p1, self.r[1][1], self.r[1][2]); p1 += 0.01; self.p1 = p1 / p1.sum()

    def dist(self, ctx):
        p = self.p1.copy()
        for L in range(1, N):
            if len(ctx) < L:
                break
            pre = 0
            for x in ctx[-L:]:
                pre = (pre << B) | int(x)
            C, W, Nn = self.r[L + 1]
            a, b = np.searchsorted(C, [pre, pre + 1])
            if b == a:
                continue
            tot = Nn[a:b].sum()
            if tot <= 0:
                continue
            q = (D * (b - a) / tot) * p
            q[W[a:b]] += np.maximum(Nn[a:b] - D, 0) / tot
            p = q
        return p


if __name__ == "__main__" and sys.argv[1] == "build":
    build(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
