"""ARCH-020: exact-context memory at order N (default 6), interpolated Kneser-Ney (D 0.75), same text and token ids.
Contexts of up to 4 tokens are packed exactly (14 bits each); longer ones by a 63-bit polynomial hash (collision rate
negligible at ~5M distinct contexts). Continuation counts by position: the (k+1)-gram at i has as its suffix the k-gram
at i+1. Rows (ctx key, next token, count) sorted.
    python3 v6/ngramh.py build SPEC OUT.npz [N]"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
B = 14; D = 0.75; P = np.int64(1000003); MOD = np.int64((1 << 62) - 57)


def ctxkey(seq):  # seq: list/array of token ids (python ints) -> int key
    if len(seq) <= 4:
        k = 0
        for x in seq:
            k = (k << B) | int(x)
        return k
    h = 0
    for x in seq:
        h = (h * 1000003 + int(x) + 1) % ((1 << 62) - 57)
    return h | (1 << 62)


def keys_np(t, k, n):  # context keys for k-grams at positions 0..n-1 (context = first k-1 tokens)
    L = k - 1
    if L <= 4:
        c = np.zeros(n, np.int64)
        for j in range(L):
            c = (c << B) | t[j:j + n]
        return c
    h = np.zeros(n, dtype=object)
    for j in range(L):
        h = (h * 1000003 + t[j:j + n].astype(object) + 1) % ((1 << 62) - 57)
    return (h.astype(np.int64) | np.int64(1 << 62))


def build(spec, out, N):
    import lamdev as LD
    be = LD.load(spec); toks = []
    for l in open(os.path.join(os.path.dirname(HERE), "data/ts/train.txt")):
        toks.extend(be.encode(l.strip().lower())); toks.append(be.END)
    t = np.array(toks, np.int64); arr = {"V": np.array(be.END + 1), "N": np.array(N)}
    inv = {}; U = {}
    for k in range(1, N + 1):
        n = len(t) - k + 1
        c = keys_np(t, k, n); w = t[k - 1:k - 1 + n]
        o = np.lexsort((w, c)); cs, ws = c[o], w[o]
        new = np.r_[True, (np.diff(cs) != 0) | (np.diff(ws) != 0)]
        gid = np.cumsum(new) - 1; iv = np.empty(n, np.int64); iv[o] = gid
        idx = np.flatnonzero(new); cnt = np.diff(np.r_[idx, n])
        U[k] = (cs[idx], ws[idx], cnt); inv[k] = iv
        print("order", k, "rows", len(idx), flush=True)
    for k in range(1, N + 1):
        cs, ws, cnt = U[k]
        if k < N:  # continuation: distinct u = t[i] over (k+1)-grams at i, grouped by the k-gram at i+1
            n1 = len(t) - k
            g = inv[k][1:1 + n1]; u = t[:n1]
            pair = np.unique(g * np.int64(1 << B) + u)
            cnt = np.bincount(pair >> B, minlength=len(cs))
        arr[f"c{k}"], arr[f"w{k}"], arr[f"n{k}"] = cs, ws, cnt
    np.savez(out, **arr)


class NGramH:
    def __init__(self, path):
        z = np.load(path); self.V = int(z["V"]); self.N = int(z["N"])
        self.r = {k: (z[f"c{k}"], z[f"w{k}"], z[f"n{k}"].astype(float)) for k in range(1, self.N + 1)}
        p1 = np.zeros(self.V); np.add.at(p1, self.r[1][1], self.r[1][2]); p1 += 0.01; self.p1 = p1 / p1.sum()

    def dist(self, ctx):
        p = self.p1.copy()
        for L in range(1, self.N):
            if len(ctx) < L:
                break
            key = ctxkey(ctx[-L:]); C, W, Nn = self.r[L + 1]
            a, b = np.searchsorted(C, [key, key + 1])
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
    build(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 6)
