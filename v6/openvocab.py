"""ARCH-031 (open vocabulary): a spelling wrapper over any research backend, so that no word encodes to <unk>.

Encoding. A word the base encodes as <unk> becomes [SPELL, c1, ..., ck, EOW] over new ids >= the base's n_vocab: SPELL,
EOW and one id per character of a fixed set (a-z, 0-9; any other character maps to one fallback id, decoded as "?").
Word boundaries are the base's own (the base's words()), so every in-vocabulary token is unchanged.

Prediction (a normalised distribution over the extended vocabulary at every step).
- Word mode: the base distribution, with <unk>'s mass moved to SPELL (<unk> itself gets -inf). The base session sees
  <unk> once for each spelled word (pushed when its EOW arrives), so the base model is unchanged.
- Spelling mode: a word-level mixture P(w) = lam * Copy(w) + (1 - lam) * Ngram(w), read out one character at a time as
  the exact conditional P(c | prefix) = P(prefix c ...) / P(prefix ...).
  Copy: an associative memory of the spellings of the out-of-vocabulary words already seen in this session. Each
  occurrence is stored with a key: the base model's predictive distribution p_q at the position where the word was
  read (what the context expected there). The query is the base's predictive distribution p_now where the new word
  starts. Weight of a spelling = sum over its occurrences of 2^(-age / half) * exp(beta * BC(p_now, p_q)), BC the
  Bhattacharyya coefficient sum_v sqrt(p_now(v) p_q(v)) (a normalised bilinear read over sqrt-probabilities; age in
  base tokens). lam = 0 while the memory is empty.
  Ngram: an interpolated Witten-Bell character n-gram (order `order`, with EOW as a symbol), estimated on word
  spellings from data/ts/train.txt (corpus statistics only). That text already has its out-of-vocabulary words replaced
  by <unk> (one type), so the n-gram is estimated on the rare tail of its word types as the proxy for unseen words:
  each type outside the `skip` most frequent counted once (type-weighted, as unseen words are new types).
  Words longer than `max_len` characters end (only EOW is possible).
Spec: {"spell": true, "base_spec", "lam", "half", "beta", "order", "max_len", "skip"}.
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789"
FALLBACK = "?"
SYMS = CHARS + FALLBACK  # symbol k of the character alphabet; EOW is symbol len(SYMS)
NSYM = len(SYMS) + 1
EOW_SYM = len(SYMS)
CIDX = {c: i for i, c in enumerate(CHARS)}


def sym(c):
    return CIDX.get(c, len(CHARS))


def char_ngram(be, order):
    """Witten-Bell tables over OOV word tokens of the training text: {context string: count vector over symbols}."""
    path = os.path.join(ROOT, f"runs/explore/arch031-charngram-o{order}-skip{be.skip}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return dict(zip(z["ctx"].tolist(), z["cnt"]))
    freq = collections.Counter()
    for line in open(os.path.join(ROOT, "data/ts/train.txt")):
        freq.update(w for w in line.lower().split() if w != "<unk>" and w.isalnum())
    words = {w: 1 for w, _ in freq.most_common()[be.skip:]}
    tab = collections.defaultdict(lambda: np.zeros(NSYM))
    for w, n in words.items():
        s = [sym(c) for c in w] + [EOW_SYM]
        h = "^" + "".join(SYMS[k] for k in s[:-1])
        for i, k in enumerate(s):
            full = h[: i + 1]
            for j in range(order):  # contexts of length 0..order-1
                if j > len(full):
                    break
                tab[full[len(full) - j:] if j else ""][k] += n
    ctx = list(tab)
    np.savez(path, ctx=np.array(ctx, dtype=object), cnt=np.array([tab[c] for c in ctx]),
             n_types=len(words), n_tokens=sum(words.values()))
    return dict(zip(ctx, [tab[c] for c in ctx]))


class OVBackend:
    lossy_text = True

    def __init__(self, spec_path):
        sys.path.insert(0, HERE)
        import lamdev as LD
        self.spec = json.load(open(spec_path))
        cwd = os.getcwd(); os.chdir(ROOT)
        try:
            self.inner = LD.load(self.spec["base_spec"])
        finally:
            os.chdir(cwd)
        for k in ("END", "unk", "empty_context_prefix"):
            setattr(self, k, getattr(self.inner, k))
        self.model = getattr(self.inner, "model", None) or getattr(getattr(self.inner, "inner", None), "model", None)
        self.inner_words = self.inner.words
        self.base_index = self.model.index if self.model is not None else None
        self.V = self.inner.n_vocab
        self.SPELL, self.EOW = self.V, self.V + 1
        self.C0 = self.V + 2  # id of symbol 0; symbol k has id C0 + k (k < len(SYMS))
        self.n_vocab = self.C0 + len(SYMS)
        self.lam = float(self.spec.get("lam", 0.9))
        self.half = float(self.spec.get("half", 1e9))
        self.beta = float(self.spec.get("beta", 0.0))
        self.order = int(self.spec.get("order", 5))
        self.max_len = int(self.spec.get("max_len", 24))
        self.skip = int(self.spec.get("skip", 1000))
        self.ng = char_ngram(self, self.order)
        self._cache = {}
        self.checkpoint_id = (f"openvocab(lam={self.lam:g},half={self.half:g},beta={self.beta:g},o={self.order})"
                              f"+{self.inner.checkpoint_id}")
        self.path = spec_path

    def base_id(self, w):
        if self.base_index is not None:
            return self.base_index.get(w, self.unk)
        ids = self.inner.encode(w)
        return ids[0] if len(ids) == 1 else self.unk

    def words(self, text):
        return self.inner_words(text)

    def spell(self, w):
        return [self.SPELL] + [self.C0 + sym(c) for c in w] + [self.EOW]

    def encode(self, text):
        out = []
        for w in self.inner_words(text):
            if w is None:
                out.append(self.END)
                continue
            i = self.base_id(w)
            out.extend([i] if i != self.unk else self.spell(w))
        return out

    def decode(self, ids):
        base, spelled, cur = [], [], None
        for t in ids:
            t = int(t)
            if t == self.SPELL:
                cur = []
            elif cur is not None and t == self.EOW:
                base.append(self.unk); spelled.append("".join(cur)); cur = None
            elif cur is not None and self.C0 <= t < self.n_vocab:
                cur.append(SYMS[t - self.C0])
            elif t < self.V:
                if t == self.unk:
                    spelled.append(None)
                base.append(t)
        if cur:  # an unfinished spelled word
            base.append(self.unk); spelled.append("".join(cur))
        text = self.inner.decode(base)
        parts = text.split("<unk>")
        if len(parts) != len(spelled) + 1:
            return text
        out = [parts[0]]
        for s, p in zip(spelled, parts[1:]):
            out.append("<unk>" if s is None else s); out.append(p)
        return "".join(out)

    def ngram_cond(self, prefix):
        """Witten-Bell P(symbol | "^" + prefix) over NSYM symbols."""
        h = ("^" + prefix)[-(self.order - 1):] if self.order > 1 else ""
        r = self._cache.get(h)
        if r is not None:
            return r
        p = np.full(NSYM, 1.0 / NSYM)
        for j in range(0, len(h) + 1):
            c = self.ng.get(h[len(h) - j:] if j else "")
            if c is None:
                break
            n, t = c.sum(), (c > 0).sum()
            p = (c + t * p) / (n + t)
        if len(self._cache) < 200000:
            self._cache[h] = p
        return p

    def session(self, max_tokens):
        return _OS(self, self.inner.session(max_tokens))


class _OS:
    def __init__(self, be, inner):
        self.be, self.inner = be, inner
        self.mem = {}  # spelling -> list of (base position, key: sqrt of the base predictive distribution there)
        self.last = None  # the base log-probabilities at the current base position (if computed)
        self.query = None  # the key where the current spelled word started
        self.pos = 0  # base tokens pushed
        self.cur = None  # characters of the word being spelled (None in word mode)
        self.log_n = 0.0  # log Ngram(prefix ...) of the current prefix

    def _copy(self):
        if not self.mem:
            return {}
        be = self.be
        out = {}
        for w, ps in self.mem.items():
            x = 0.0
            for q, k in ps:
                a = 2.0 ** (-(self.pos - q) / be.half)
                if be.beta:
                    a *= np.exp(be.beta * float(k @ self.query))
                x += a
            out[w] = x
        return out

    def next_log_probs(self):
        be = self.be
        out = np.full(be.n_vocab, -np.inf)
        if self.cur is None:
            lp = np.asarray(self.inner.next_log_probs())
            self.last = lp
            out[: be.V] = lp
            out[be.SPELL] = lp[be.unk]
            out[be.unk] = -np.inf
            return out
        prefix = "".join(self.cur)
        sl = np.zeros(NSYM)
        if len(prefix) >= be.max_len:
            sl[:] = -np.inf; sl[EOW_SYM] = 0.0
        else:
            ng = be.ngram_cond(prefix)
            if not prefix:
                ng = ng.copy(); ng[EOW_SYM] = 0.0; ng /= ng.sum()
            cw = self._copy()
            tot = sum(cw.values())
            num_c = np.zeros(NSYM)
            for w, x in cw.items():
                if w.startswith(prefix):
                    num_c[EOW_SYM if len(w) == len(prefix) else sym(w[len(prefix)])] += x
            lam = be.lam if tot > 0 else 0.0
            pc = num_c / tot if tot > 0 else num_c
            # word-level mixture: P(prefix s ...) = lam*Copy(prefix s) + (1-lam)*Ngram(prefix) * ng(s)
            with np.errstate(divide="ignore"):
                a = np.log(lam * pc) if lam > 0 else np.full(NSYM, -np.inf)
                b = np.log1p(-lam) + self.log_n + np.log(ng) if lam < 1 else np.full(NSYM, -np.inf)
            joint = np.logaddexp(a, b)
            if not prefix:
                joint[EOW_SYM] = -np.inf
            m = joint.max()
            sl = joint - (m + np.log(np.exp(joint - m).sum()))
        out[be.C0: be.C0 + len(SYMS)] = sl[:EOW_SYM]
        out[be.EOW] = sl[EOW_SYM]
        return out

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)]); self.push_unscored(tok); return lp

    def push_unscored(self, tok):
        be, t = self.be, int(tok)
        if self.cur is not None:
            if t == be.EOW and self.cur:
                w = "".join(self.cur)
                self.mem.setdefault(w, []).append((self.pos, self.query))
                self.inner.push_unscored(be.unk); self.pos += 1; self.last = None
                self.cur = None
            elif be.C0 <= t < be.n_vocab:  # max_len bounds generation only; a given longer word is pushed (crash fix 14:22)
                prefix = "".join(self.cur)
                ng = be.ngram_cond(prefix)
                if not prefix:
                    ng = ng.copy(); ng[EOW_SYM] = 0.0; ng /= ng.sum()
                self.log_n += float(np.log(ng[t - be.C0]))
                self.cur.append(SYMS[t - be.C0])
            else:
                raise ValueError(f"token {t} is not a character or EOW inside a spelled word")
            return
        if t == be.SPELL:
            self.cur, self.log_n = [], 0.0
            lp = self.last if self.last is not None else np.asarray(self.inner.next_log_probs())
            self.query = np.sqrt(np.exp(lp)).astype(np.float32)
            return
        if t >= be.V:
            raise ValueError(f"token {t} outside a spelled word")
        self.inner.push_unscored(t); self.pos += 1; self.last = None


# ---------------------------------------------------------------------------------------------------------------
# Evaluation (ARCH-031): python3 v6/openvocab.py lambada|tune|ts|round SPEC.json
def _spell_greedy(s, word):
    """Is `word` (already past SPELL) produced greedily, char by char and then EOW? Does not touch the base session."""
    import copy
    c = copy.copy(s); c.cur = []; c.log_n = 0.0
    for ch in word:
        lp = c.next_log_probs()
        t = c.be.C0 + sym(ch)
        if int(np.argmax(lp)) != t:
            return False
        c.push_unscored(t)
    return int(np.argmax(c.next_log_probs())) == c.be.EOW


def lambada(be, rows, grid=None):
    """Greedy whole-target accuracy under the bench's semantics, open against closed (the same base below)."""
    res = []
    for t in rows:
        ctx, tgt = t.rsplit(" ", 1)
        cids = be.encode(ctx)
        tw = [w for w in be.inner_words(tgt) if w is not None]
        closed = be.inner.encode(tgt)
        s = be.session(4096)
        for x in cids:
            s.push_unscored(x)
        ok_closed = be.unk not in closed
        g_closed = ok_closed
        sc = be.inner.session(4096)
        for x in be.inner.encode(ctx):
            sc.push_unscored(x)
        for x in closed:
            lp = np.asarray(sc.next_log_probs())
            g_closed = g_closed and int(np.argmax(lp)) == x
            sc.push_unscored(x)
        oov = [w for w in tw if be.base_id(w) == be.unk]
        # open greedy: walk the target's words; in-vocab words as tokens, OOV words SPELL + chars + EOW
        outs = {}
        settings = grid or [(be.lam, be.half, be.beta)]
        alive, spell_steps, tlp = True, [], 0.0
        for w in tw:
            lp = s.next_log_probs()
            i = be.base_id(w)
            if i != be.unk:
                alive = alive and int(np.argmax(lp)) == i
                s.push_unscored(i)
            else:
                alive = alive and int(np.argmax(lp)) == be.SPELL
                s.push_unscored(be.SPELL)
                tlp += float(lp[be.SPELL])
                spell_steps.append(s.__dict__.copy() | {"w": w, "mem": {k: list(v) for k, v in s.mem.items()}})
                for x in be.spell(w)[1:]:
                    tlp += s.push(x)
                continue
            tlp += float(lp[i])
        for lam, half, beta in settings:
            be.lam, be.half, be.beta = lam, half, beta
            ok = alive
            for st in spell_steps:
                if not ok:
                    break
                c = _OS.__new__(_OS); c.__dict__.update({k: v for k, v in st.items() if k != "w"})
                c.mem = {k: list(v) for k, v in st["mem"].items()}
                ok = _spell_greedy(c, st["w"])
            outs[(lam, half, beta)] = ok
        inctx = tgt.lower() in [w for w in be.inner_words(ctx) if w is not None]
        res.append({"oov": bool(oov), "inctx": inctx, "closed_expr": ok_closed, "closed": g_closed, "open": outs, "lp": tlp})
    return res


def _summary(res, key):
    n = len(res)
    oo = [r for r in res if r["oov"]]
    ooc = [r for r in oo if r["inctx"]]
    acc = lambda rs, k: sum(r["open"][k] for r in rs) / max(len(rs), 1)  # noqa: E731
    return (f"n {n} | closed: expressible {sum(r['closed_expr'] for r in res) / n:.3f} acc {sum(r['closed'] for r in res) / n:.4f}"
            f" | open {key}: expressible 1.000 acc {acc(res, key):.4f} | OOV targets {len(oo)} acc {acc(oo, key):.4f}"
            f" | OOV & in passage {len(ooc)} acc {acc(ooc, key):.4f}"
            f" | open target lp: all {np.mean([r['lp'] for r in res]):.3f} OOV {np.mean([r['lp'] for r in oo]):.3f}")


def main():
    import time
    mode, spec = sys.argv[1], sys.argv[2]
    os.chdir(ROOT)
    sys.path.insert(0, HERE)
    import lamdev as LD
    be = OVBackend(spec)
    allrows = [json.loads(line)["text"] for line in open(os.path.expanduser("~/chris-source/qlm-bench-artifacts/lambada-dev.jsonl"))]
    perm = np.random.default_rng(9).permutation(len(allrows))
    if mode == "tune":  # rows disjoint from lamdev's 800
        rows = [allrows[i] for i in perm[800:800 + int(os.environ.get("OV_TUNE_N", "800"))]]
        grid = [(lam, half, beta) for lam in (0.5, 0.9, 0.99) for half in (100.0, 1e9) for beta in (0.0, 5.0, 10.0, 20.0, 40.0)]
        if os.environ.get("OV_GRID"):  # e.g. "0.9,1e9,40;0.9,1e9,80"
            grid = [tuple(float(x) for x in g.split(",")) for g in os.environ["OV_GRID"].split(";")]
        res = lambada(be, rows, grid)
        for k in grid:
            print(_summary(res, k))
    elif mode == "lambada":
        t0 = time.time()
        rows = LD.rows if not os.environ.get("OV_TUNE_N") else [allrows[i] for i in perm[800:800 + int(os.environ["OV_TUNE_N"])]]
        res = lambada(be, rows)
        print(be.checkpoint_id); print(_summary(res, (be.lam, be.half, be.beta)), f"| {time.time() - t0:.0f}s")
    elif mode == "round":
        for t in ("Tom has 37 apples and 1250 coins.", "In 1999, Ezra paid 3 dollars for 12 eggs and 450 grams of flour.",
                  "Zorblat met Ezra at 7. Zorblat smiled."):
            print(repr(t), "->", repr(be.decode(be.encode(t))))
    elif mode == "ts":
        lines = open("data/ts/dev.txt").read().splitlines(); sid = [int(x) for x in open("data/ts/dev.txt.story")]
        st = {}
        for i, (s_, line) in enumerate(zip(sid, lines)):
            st.setdefault(s_, []).append((i, line))
        held = [" ".join(line for _, line in v) for v in st.values() if v[0][0] >= 3000][:100]
        tot = {"open": 0.0, "closed": 0.0, "words": 0, "oov": 0, "oov_open": 0.0, "oov_closed": 0.0, "t_open": 0.0, "t_closed": 0.0, "n_open": 0}
        for d in held:
            text = d + " ."
            cl = be.inner.encode(text)
            t0 = time.time(); s = be.inner.session(len(cl) + 8)
            for x in cl:
                lp = float(np.asarray(s.next_log_probs())[x]); tot["closed"] += lp; s.push_unscored(x)
                if x == be.unk:
                    tot["oov_closed"] += lp
            tot["t_closed"] += time.time() - t0
            op = be.encode(text)
            t0 = time.time(); s = be.session(len(cl) + 8); inw, acc = False, 0.0
            for x in op:
                lp = float(s.next_log_probs()[x]); tot["open"] += lp; s.push_unscored(x)
                if x == be.SPELL:
                    inw, acc = True, 0.0
                if inw:
                    acc += lp
                if x == be.EOW:
                    tot["oov_open"] += acc; tot["oov"] += 1; inw = False
            tot["t_open"] += time.time() - t0
            tot["words"] += len(cl); tot["n_open"] += len(op)
        L2 = np.log(2)
        print(f"{be.checkpoint_id}: held-out TS ({len(held)} stories, {tot['words']} base tokens, {tot['oov']} OOV words)")
        print(f"  bits/base-token closed {-tot['closed'] / L2 / tot['words']:.4f} open {-tot['open'] / L2 / tot['words']:.4f}")
        print(f"  per OOV word: closed <unk> {-tot['oov_closed'] / L2 / max(tot['oov'], 1):.2f} bits, open spelled {-tot['oov_open'] / L2 / max(tot['oov'], 1):.2f} bits")
        print(f"  throughput base tokens/s closed {tot['words'] / tot['t_closed']:.0f} open {tot['words'] / tot['t_open']:.0f} (open emits {tot['n_open']} ids)")


if __name__ == "__main__":
    main()
