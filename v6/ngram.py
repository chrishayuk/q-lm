"""EXPLORATORY (2026-12-07, QLM-ARCH-014): exact-count local memory. An interpolated Kneser-Ney 4-gram (one discount
D = 0.75) over QLM's OWN training text (data/ts/train.txt, the corpus the model's statistics come from; no new data),
on the engine's token ids (END between sentences). It is corpus statistics in a graph of exact contexts. Mixed
with an engine candidate by a gate fitted on TinyStories dev (see NgramMixBackend).
    python3 v6/ngram.py build SPEC.json OUT.npz"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
B = 14  # bits per token id (vocab 8527 < 16384)
MASK = (1 << B) - 1
D = 0.75


def build(spec, out):
    import lamdev as LD
    be = LD.load(spec)
    toks = []
    for l in open(os.path.join(os.path.dirname(HERE), "data/ts/train.txt")):
        toks.extend(be.encode(l.strip().lower())); toks.append(be.END)
    t = np.array(toks, np.int64); V = be.END + 1
    print("tokens", len(t), flush=True)
    arr = {"V": np.array(V)}
    keys = {}
    for k in (1, 2, 3, 4):
        key = np.zeros(len(t) - k + 1, np.int64)
        for i in range(k):
            key = (key << B) | t[i:len(t) - k + 1 + i]
        u, c = np.unique(key, return_counts=True)
        keys[k] = (u, c)
    # orders 1..3 use continuation counts (number of distinct left extensions); order 4 raw counts
    for k in (1, 2, 3, 4):
        u, c = keys[k]
        if k < 4:
            ext = keys[k + 1][0] & ((1 << (B * k)) - 1)  # drop the first token of each (k+1)-gram
            cu, cc = np.unique(ext, return_counts=True)
            c = np.zeros(len(u), np.int64); c[np.searchsorted(u, cu)] = cc
        arr[f"k{k}"] = u; arr[f"c{k}"] = c
    np.savez(out, **arr)


class NGram:
    def __init__(self, path):
        z = np.load(path); self.V = int(z["V"])
        self.k = {k: z[f"k{k}"] for k in (1, 2, 3, 4)}; self.c = {k: z[f"c{k}"].astype(float) for k in (1, 2, 3, 4)}
        p1 = np.zeros(self.V); p1[self.k[1]] = self.c[1]; p1 += 0.01; self.p1 = p1 / p1.sum()

    def ctx_counts(self, ctx):
        """(raw count of the 3-token context in 4-grams, of the 2-token context) for gating."""
        out = []
        for L in (3, 2):
            if len(ctx) < L:
                out.append(0.0); continue
            pre = 0
            for x in ctx[-L:]:
                pre = (pre << B) | int(x)
            a, b = np.searchsorted(self.k[L + 1], [pre << B, (pre + 1) << B])
            out.append(float(self.c[L + 1][a:b].sum()) if L + 1 == 4 else float(b - a))
        return out

    def dist(self, ctx):
        p = self.p1.copy()
        for L in (1, 2, 3):
            if len(ctx) < L:
                break
            pre = 0
            for x in ctx[-L:]:
                pre = (pre << B) | int(x)
            u, c = self.k[L + 1], self.c[L + 1]
            a, b = np.searchsorted(u, [pre << B, (pre + 1) << B])
            if b == a:
                continue
            w = u[a:b] & MASK; cc = c[a:b]; tot = cc.sum()
            q = (D * (b - a) / tot) * p
            q[w] += np.maximum(cc - D, 0) / tot
            p = q
        return p


if __name__ == "__main__" and sys.argv[1] == "build":
    build(sys.argv[2], sys.argv[3])


class NgramMixBackend:
    """Research backend: p = (1 - lam) p_base + lam p_ng, lam = sigmoid(a + b log(1 + n3) + c log(1 + n2)).
    Spec JSON: {"base_spec": SPEC (engine candidate, or any spec lamdev.load accepts), "ngram": NPZ, "a", "b", "c"}."""
    lossy_text = True

    def __init__(self, spec_path):
        import lamdev as LD
        root = os.path.dirname(HERE); cwd = os.getcwd(); os.chdir(root)
        try:
            self.spec = json.load(open(spec_path if os.path.isabs(spec_path) else os.path.join(cwd, spec_path)))
            self.inner = LD.load(self.spec["base_spec"])
            if self.spec.get("order", 4) >= 6:
                from ngramh import NGramH
                self.ng = NGramH(self.spec["ngram"]); self.ng4 = NGram("runs/explore/arch014-kn4.npz")
            elif self.spec.get("order", 4) == 5:
                from ngram5 import NGram5
                self.ng = NGram5(self.spec["ngram"]); self.ng4 = NGram("runs/explore/arch014-kn4.npz")
            else:
                self.ng = self.ng4 = NGram(self.spec["ngram"])
        finally:
            os.chdir(cwd)
        for k in ("END", "unk", "n_vocab", "empty_context_prefix", "encode", "decode", "words"):
            setattr(self, k, getattr(self.inner, k))
        self.model = self.inner.model if hasattr(self.inner, "model") else self.inner.inner.model
        self.g = (float(self.spec["a"]), float(self.spec["b"]), float(self.spec["c"]))
        self.g2 = tuple(float(self.spec.get(k, 0.0)) for k in "def")
        self.checkpoint_id = f"kn4mix(a={self.g[0]:.3g},b={self.g[1]:.3g},c={self.g[2]:.3g})+{self.inner.checkpoint_id}"
        self.path = spec_path
        if self.spec.get("keep_copy"):
            from onlinecopy import frequent_ids
            self.content = np.ones(self.n_vocab, bool)
            self.content[frequent_ids(self, int(self.spec["keep_copy"]))] = False
            self.content[[self.unk, self.END]] = False
            self.checkpoint_id = f"keepcopy({int(self.spec['keep_copy'])})+" + self.checkpoint_id

    def session(self, max_tokens):
        return _MixSession(self, self.inner.session(max_tokens))


class _MixSession:
    def __init__(self, be, inner):
        self.be, self.inner, self.ctx = be, inner, [be.END]
        self.seen = np.zeros(be.n_vocab, bool) if be.spec.get("keep_copy") else None

    def _keep_copy(self, lq, out):
        """ARCH-024: the memory reshapes the distribution, but the class of content words already seen in this
        document keeps QLM's own mass (the count memory has no document context and drains the copy class)."""
        if self.seen is None or not self.seen.any():
            return out
        mq = float(np.exp(lq[self.seen]).sum()); mo = float(np.exp(out[self.seen]).sum())
        mq, mo = min(max(mq, 1e-12), 1 - 1e-9), min(max(mo, 1e-12), 1 - 1e-9)
        beta = float(self.be.spec.get("keep_copy_beta", 1.0))  # 1: QLM's class mass; 0: the mixture's
        mq = min(mq ** beta * mo ** (1 - beta), 1 - 1e-9)
        out = out.copy(); out[self.seen] += np.log(mq / mo); out[~self.seen] += np.log((1 - mq) / (1 - mo))
        return out

    def next_log_probs(self):
        lq = np.asarray(self.inner.next_log_probs())
        pn = self.be.ng.dist(self.ctx)[: len(lq)]
        n3, n2 = self.be.ng4.ctx_counts(self.ctx); a, b, c = self.be.g
        z = a + b * np.log1p(n3) + c * np.log1p(n2)
        d, e, f = self.be.g2
        if d or e or f:
            t = int(self.ctx[-1]); lo, hi = np.searchsorted(self.be.ng4.k[2], [t << B, (t + 1) << B])
            pq = np.exp(lq); z += d * np.log1p(hi - lo) + e * lq.max() + f * float(-(pq * lq).sum())
        lam = 1 / (1 + np.exp(-z))
        if self.be.spec.get("loglin"):  # geometric mixture: QLM's contextual ratios survive
            w = float(self.be.spec["w"])
            if n2 == 0:  # the count memory has never seen this 2-token context: no exact evidence
                w *= float(self.be.spec.get("w_unseen", 1.0))
            kq = 1.0 if self.be.spec.get("poe") else float(self.be.spec.get("kq_override", 1 - w))  # product of experts keeps QLM (and its cache) at full strength
            out = kq * lq + w * np.log(np.maximum(pn, 1e-30)); m = out.max()
            return self._keep_copy(lq, out - (m + np.log(np.exp(out - m).sum())))
        return np.logaddexp(np.log1p(-lam) + lq, np.log(lam) + np.log(np.maximum(pn, 1e-30)))

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)]); self.push_unscored(tok); return lp

    def push_unscored(self, tok):
        self.inner.push_unscored(int(tok)); self.ctx.append(int(tok))
        if self.seen is not None and self.be.content[int(tok)]:
            self.seen[int(tok)] = True
        if len(self.ctx) > 6:
            self.ctx = self.ctx[-6:]
