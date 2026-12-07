"""ARCH-040: the operation read: computed quantities expressed through the ordinary language interface.

A wrapper over any open-vocabulary backend (v6/openvocab.py). The session tracks the words read. At every word start it
asks a learned gate how likely the next word is a computed quantity here, lam(ctx), estimated by counting (like the
state read's lam): key = (last two words, question type: the first two words of the current question); hits = the next
word is a number. Counts come from a stream of independent documents: the quantitative corpus (v6/numcorpus.py, which
has numeric answers), the QA corpus (v6/qacorpus.py, non-numeric answers) and TinyStories lines (numbers in narrative).
If lam > `min_lam`, the operation read (v6/numop.py: quantity state of the current question frame, derivations executed
by the supplied ALU, a learned log-linear selector) gives P(value), and each value's word (its digits, as the base word
if in the vocabulary, else spelled SPELL d1 .. dk EOW) is mixed with the backend's own prediction:
    P(next) = (1 - lam) P_backend(next) + lam P_num(next)
as an exact mixture of two sequence models: inside a spelled word, the numeric component keeps its posterior weight and
predicts the next digit from the values consistent with the prefix.
The current question frame: the text after the last "question :" or "q :" label (so few-shot examples' quantities and
earlier documents are not operands).
Spec: {"numread": true, "base_spec": <openvocab spec>, "model": numop .npz, "stats": gate counts .pkl, "lam_a", "lam_b",
"min_lam", "beam", "depth"}.
    python3 v6/numread.py stats SPEC OUT.pkl NUMCORPUS.jsonl QA.txt N_STORY_LINES"""
import collections
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numop  # noqa: E402


def is_num(w):
    return bool(w) and w.replace(".", "", 1).isdigit()


def fmt(v):
    if abs(v) > 1e9 or abs(v - round(v)) > 1e-6:
        return None  # integers only (non-integer results are not expressed)
    return ("-" if v < -0.5 else "") + str(abs(int(round(v))))  # a negative value is two words: "-" and its magnitude


class NumReadBackend:
    def __init__(self, spec_path):
        import lamdev as LD
        self.spec = json.load(open(spec_path))
        cwd = os.getcwd(); os.chdir(ROOT)
        try:
            self.inner = LD.load(self.spec["base_spec"])
            self.theta, self.W = numop.load_model(self.spec["model"])
            self.stats = pickle.load(open(self.spec["stats"], "rb")) if self.spec.get("stats") else None
            if self.stats is not None:
                nc, hc = collections.Counter(), collections.Counter()
                for k, v in self.stats["n"].items():
                    nc[k[:2]] += v; hc[k[:2]] += self.stats["hit"].get(k, 0)
                self.stats["nc"], self.stats["hc"] = nc, hc
        finally:
            os.chdir(cwd)
        for k in ("END", "unk", "empty_context_prefix", "n_vocab", "SPELL", "EOW", "C0", "lossy_text", "model"):
            if hasattr(self.inner, k):
                setattr(self, k, getattr(self.inner, k))
        self.inv = {i: w for w, i in self.inner.base_index.items()}
        self.lam_a, self.lam_b = float(self.spec.get("lam_a", 0.1)), float(self.spec.get("lam_b", 4.0))
        self.min_lam = float(self.spec.get("min_lam", 0.05))
        pn = float(self.spec.get("post_n", 0))  # answer lines seen ending right after the answer (corpus counts)
        self.post_mu = (pn + self.lam_a) / (pn + self.lam_a + self.lam_b) if pn else 0.0
        self.beam, self.depth = int(self.spec.get("beam", 20)), int(self.spec.get("depth", 2))
        self.fixed_lam = self.spec.get("fixed_lam")  # oracle diagnostics only
        self.bool = None
        if self.spec.get("bool_stats"):  # ARCH-044: the Boolean read (v6/boolread.py)
            cwd = os.getcwd(); os.chdir(ROOT)
            try:
                self.bool = pickle.load(open(self.spec["bool_stats"], "rb"))
            finally:
                os.chdir(cwd)
            nc, hc = collections.Counter(), collections.Counter()
            for k, v in self.bool["n"].items():
                nc[k[:2]] += v; hc[k[:2]] += self.bool["hit"].get(k, 0)
            self.bool["nc"], self.bool["hc"] = nc, hc
        self.checkpoint_id = f"numread({os.path.basename(self.spec['model'])})+{self.inner.checkpoint_id}"
        self.path = spec_path

    def words(self, text):
        return self.inner.words(text)

    def encode(self, text):
        return self.inner.encode(text)

    def decode(self, ids):
        return self.inner.decode(ids)

    def session(self, max_tokens):
        return _NS(self, self.inner.session(max_tokens))

    def lam_bool(self, key):
        b = self.bool
        nc, hc = b["nc"].get(key[:2], 0), b["hc"].get(key[:2], 0)
        lc = (hc + self.lam_a) / (nc + self.lam_a + self.lam_b)
        n, h = b["n"].get(key, 0), b["hit"].get(key, 0)
        return (h + 2.0 * lc) / (n + 2.0)

    def lam(self, key):
        if self.fixed_lam is not None:
            return float(self.fixed_lam)
        # hierarchical estimate: the (last two words, question type) count, smoothed towards the last-two-words count
        nc, hc = self.stats["nc"].get(key[:2], 0), self.stats["hc"].get(key[:2], 0)
        lc = (hc + self.lam_a) / (nc + self.lam_a + self.lam_b)
        n, h = self.stats["n"].get(key, 0), self.stats["hit"].get(key, 0)
        return (h + 2.0 * lc) / (n + 2.0)


def qtype(words):
    """The first two words of the latest question sentence (the last sentence ending in "?"), or None."""
    for i in range(len(words) - 1, -1, -1):
        if words[i] == "?":
            j = i - 1
            while j >= 0 and words[j] not in (".", "?", "!", ":", "\n"):
                j -= 1
            return tuple(words[j + 1: j + 3])
    return None


def frame(words):
    """The current question frame: from the last "question :" / "q :" label to the latest "?" (as the selector was
    trained: the problem text ending with its question). Fix 16:40: the frame used to run on past the "?" (the answer
    label), which the selector read as one more sentence."""
    for i in range(len(words) - 2, -1, -1):
        if words[i] in ("question", "q") and words[i + 1] == ":":
            fr = words[i + 2:]
            break
    else:
        fr = words[-200:]
    last_q = max((j for j, w in enumerate(fr) if w == "?"), default=None)
    return fr[: last_q + 1] if last_q is not None else fr


class _NS:
    def __init__(self, be, inner):
        self.be, self.inner = be, inner
        self.words = []  # words read (spelled words assembled), "\n" for END
        self.spell = None  # characters of the word being spelled
        self.num = None  # inside a spelled word: [weight of the numeric component, {spelling: prob}]
        self.support = (set(), set())  # (token ids, value strings) the reads offered at the current word start
        self.answered = False  # the last word was a read's answer: the answer line is likely to end
        self.cont = None  # after a sign word the read offered: (posterior weight, {magnitude: prob})
        self._cache = None

    def key(self):
        w = self.words
        return (w[-2] if len(w) > 1 else None, w[-1] if w else None, qtype(w))

    def pnum(self):
        """{value string: probability} of the operation read over the current question frame (cached per position)."""
        if self._cache is not None and self._cache[0] == len(self.words):
            return self._cache[1]
        fr = [w for w in frame(self.words) if w != "\n"]
        d = numop.Doc(" ".join(fr))
        dist, _, _ = d.dist(self.be.theta, self.be.W, self.be.beam, self.be.depth) if d.recs else ({}, None, None)
        out = {}
        for v, p in dist.items():
            s = fmt(v)
            if s is not None:
                out[s] = out.get(s, 0.0) + p
        z = sum(out.values())
        out = {s: p / z for s, p in out.items()} if z > 0 else {}
        self._cache = (len(self.words), out)
        return out

    def _read(self):
        """(weight, {value string: prob}) of the operation read at this word start."""
        if self.cont is not None:
            return self.cont
        lam = self.be.lam(self.key())
        return (lam, self.pnum()) if lam >= self.be.min_lam else (lam, {})

    def next_log_probs(self):
        be = self.be
        lp = np.asarray(self.inner.next_log_probs(), dtype=np.float64)
        if self.spell is None:
            self.support = (set(), set())
        if self.spell is None and self.answered and be.post_mu > 0:  # the answer line ends after a read's answer
            q = np.zeros(len(lp)); q[be.END] = 1.0
            with np.errstate(divide="ignore"):
                lp = np.log((1 - be.post_mu) * np.exp(lp) + be.post_mu * q)
        if self.spell is None and be.bool is not None:
            k = self.key()
            lb = be.lam_bool((k[0], k[1], k[2][:1] if k[2] else None))
            if lb >= be.min_lam:
                import boolread as BR
                st = BR.status(self.inner.inner, BR.question_ids(self.words, be.inner.base_index))
                tab = be.bool["tab"].get(st) if st is not None else None  # no entity with state: no operands
            if lb >= be.min_lam and tab:
                import boolread as BR  # noqa: F811
                ans = sorted({a for c in be.bool["tab"].values() for a in c})
                cnt = np.array([tab.get(a, 0) + 0.5 for a in ans]); cnt /= cnt.sum()
                q = np.zeros(len(lp))
                for a, p in zip(ans, cnt):
                    if a in be.inner.base_index:
                        q[be.inner.base_index[a]] += p
                        self.support[0].add(be.inner.base_index[a])
                with np.errstate(divide="ignore"):
                    lp = np.log((1 - lb) * np.exp(lp) + lb * q)
        if self.spell is None:
            lam, pn = self._read()
            if lam < be.min_lam or not pn:
                return lp
            q = np.zeros(len(lp))
            for s, p in pn.items():
                i = be.inner.base_index.get("-" if s.startswith("-") else s)
                q[i if i is not None else be.SPELL] += p
                if i is not None:
                    self.support[0].add(i)
                else:
                    self.support[1].add(s)
            with np.errstate(divide="ignore"):
                return np.log((1 - lam) * np.exp(lp) + lam * q)
        if self.num is None:
            return lp
        w, Q = self.num
        pre = "".join(self.spell)
        qn = np.zeros(len(lp))
        tot = 0.0
        for s, p in Q.items():
            if s.startswith(pre):
                tot += p
                qn[be.EOW if len(s) == len(pre) else be.C0 + numop_sym(s[len(pre)])] += p
        if tot <= 0:
            return lp
        with np.errstate(divide="ignore"):
            return np.log((1 - w) * np.exp(lp) + w * qn / tot)

    def push(self, tok):
        lp = float(self.next_log_probs()[int(tok)]); self.push_unscored(tok); return lp

    def push_unscored(self, tok):
        be, t = self.be, int(tok)
        if self.spell is None and t == be.SPELL:
            lam, pn = self._read()
            self.cont = None
            if lam >= be.min_lam and pn:
                spelled = {s: p for s, p in pn.items() if not s.startswith("-") and be.inner.base_index.get(s) is None}
                m = sum(spelled.values())
                if m > 0:
                    p_ov = float(np.exp(np.asarray(self.inner.next_log_probs())[be.SPELL]))
                    mix = (1 - lam) * p_ov + lam * m
                    self.num = [lam * m / mix, {s: p / m for s, p in spelled.items()}]
            self.spell = []
        elif self.spell is not None:
            if self.num is not None:
                w, Q = self.num
                pre = "".join(self.spell)
                lp = np.asarray(self.inner.next_log_probs(), dtype=np.float64)
                p_ov = float(np.exp(lp[t]))
                tot = sum(p for s, p in Q.items() if s.startswith(pre))
                if t == be.EOW:
                    pn = sum(p for s, p in Q.items() if s == pre) / tot if tot else 0.0
                    Q2 = {}
                else:
                    c = numop_char(t, be)
                    Q2 = {s: p for s, p in Q.items() if s.startswith(pre + c)}
                    pn = sum(Q2.values()) / tot if tot else 0.0
                mix = (1 - w) * p_ov + w * pn
                self.num = [w * pn / mix, Q] if mix > 0 and pn > 0 else None
            if t == be.EOW:
                self.answered = "".join(self.spell) in self.support[1]
                self.words.append("".join(self.spell)); self.spell = None; self.num = None
            else:
                self.spell.append(numop_char(t, be))
        else:
            minus = be.inner.base_index.get("-")
            cont = None
            if t == minus and t in self.support[0]:  # the read's sign word: its magnitude follows
                lam, pn = self._read()
                neg = {v[1:]: p for v, p in pn.items() if v.startswith("-")}
                m = sum(neg.values())
                p_ov = float(np.exp(np.asarray(self.inner.next_log_probs())[t]))
                mix = (1 - lam) * p_ov + lam * m
                if m > 0 and mix > 0:
                    cont = (lam * m / mix, {v: p / m for v, p in neg.items()})
            self.cont = cont
            self.answered = t in self.support[0] and t != minus
            self.words.append("\n" if t == be.END else self.be.inv.get(t, "<unk>"))
        self.inner.push_unscored(t)


def numop_sym(c):
    from openvocab import sym
    return sym(c)


def numop_char(t, be):
    from openvocab import SYMS
    return SYMS[t - be.C0]


def build_stats(spec, out, numcorpus, qa, n_story):
    """Gate counts: key -> occurrences, and how often the next word is a number."""
    import lamdev as LD
    inner = LD.load(json.load(open(spec))["base_spec"])
    n, hit = collections.Counter(), collections.Counter()

    Z = (np.zeros(numop.NB), np.zeros((len(numop.BLOCK), 64)))

    def derivable(ws, nxt):
        """Is the next number derivable from the quantity state of the current frame (would computing have helped)?"""
        fr = [w for w in frame(ws) if w != "\n"]
        d = numop.Doc(" ".join(fr))
        if not d.recs:
            return False
        dist, _, _ = d.dist(Z[0], Z[1], 1000, 2)
        return any(abs(v - float(nxt)) < 1e-6 for v in dist)

    def count(lines):
        ws = []
        for line in lines:
            ws += [w if w is not None else "\n" for w in inner.words(line)] + ["\n"]
        for i in range(len(ws) - 1):
            k = (ws[i - 1] if i > 0 else None, ws[i], qtype(ws[: i + 1]))
            n[k] += 1
            hit[k] += is_num(ws[i + 1]) and derivable(ws[: i + 1], ws[i + 1])

    for d in map(json.loads, open(numcorpus)):
        count([f"{d['q_label']} : {d['text']}", f"{d['a_label']} : {d['answer']}"])
    doc = []
    for line in open(qa):
        doc.append(line.strip())
        if line.startswith(("answer :", "a :")) or (len(doc) > 1 and doc[-2].endswith("?")):
            count(doc); doc = []
    lines = open(os.path.join(ROOT, "data/ts/train.txt")).read().splitlines()[:n_story]  # the pre-training text, in proportion
    for i in range(0, len(lines), 50):
        count(lines[i: i + 50])
    pickle.dump({"n": dict(n), "hit": dict(hit)}, open(out, "wb"))
    for k in [k for k in n if k[1] == ":" and k[0] in ("answer", "a")][:12]:
        print(k, n[k], hit[k])


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        build_stats(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]))
