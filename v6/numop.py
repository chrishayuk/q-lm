"""ARCH-039: operations over quantity state, selected by a learned log-linear model over latent derivations.

Language -> state. Reading a document records every quantity mention as a state record: its value (digits, with
decimals and thousands commas, or a numeral word read through a small supplied numeral lexicon), the sentence it is in,
the words of that sentence (the event that states or changes it), and its unit (the next content word).

State -> computation. At a read point the candidates are derivations over the records: a record itself (depth 0); a
binary operation over an ordered pair (depth 1: + - * /, executed exactly: the ALU is a SUPPLIED primitive); and, for
successive computation, an operation between a depth-1 result and a further record (depth 2, a beam of the `beam` best
depth-1 results, budgeted).

Selection is LEARNED. Score(d) = theta . phi(d) over explicit feature conjunctions: the operation with each word (and
the corpus-embedding class of each word, for generalisation to unseen words) of the question and of each operand's
sentence, operand order and roles (in the question, unit matching the question's "how many <unit>"), and depth.
P(d) = softmax(score); P(value) = sum of P(d) over derivations giving it. theta is fitted by maximising the marginal
likelihood of the final answer only (the derivation is latent: no operation labels), with L2, on the independent
corpus v6/numcorpus.py. This is a log-linear model with latent variables and local gradient ascent.

    python3 v6/numop.py train CORPUS.jsonl OUT.npz
    python3 v6/numop.py eval MODEL.npz CORPUS.jsonl|gsm8k-train|svamp-train"""
import itertools
import zlib
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NB = 1 << 20  # hashed feature space
DEPTH_FEATS = os.environ.get("DEPTH_FEATS") == "1"  # ARCH-047 (experimental; off in the frozen candidates)
OPS = ("+", "-", "*", "/")
NUMERAL = {w: float(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}
NUMERAL.update({"thirty": 30., "forty": 40., "fifty": 50., "sixty": 60., "seventy": 70., "eighty": 80., "ninety": 90.,
                "hundred": 100., "dozen": 12., "twice": 2., "double": 2., "doubles": 2., "doubled": 2., "triple": 3.,
                "half": 0.5})
TOK = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?|[a-z]+|[^\sa-z\d]")
FUNC = set("the a an of to and in on at for with is was are were has have had does do did be it he she they them his "
           "her their its this that there then so but as by from each every".split())
_VOCAB, _CLS = None, None


def _classes():
    global _VOCAB, _CLS
    if _VOCAB is None:
        _VOCAB = json.load(open(os.path.join(ROOT, "runs/explore/arch039-vocab.json")))
        _CLS = np.load(os.path.join(ROOT, "runs/explore/arch031-classes-k64.npy"))
    return _VOCAB, _CLS


_EMB = None


def wemb(words):
    """Normalised mean SVD-64 corpus embedding of the content words (zeros if none are in the vocabulary)."""
    global _EMB
    v, _ = _classes()
    if _EMB is None:
        X = np.load(os.path.join(ROOT, "data/ts/embed-100000-svd-64.npz"))["matrix"].astype(np.float64)
        _EMB = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    ids = [v[w] for w in words if w.isalpha() and w not in FUNC and w in v and v[w] < len(_EMB)]
    if not ids:
        return np.zeros(64)
    m = _EMB[ids].mean(0)
    return m / max(np.linalg.norm(m), 1e-9)


BLOCK = {(op, r): i for i, (op, r) in enumerate(itertools.product(OPS, ("a", "b", "q")))}
ND = len(BLOCK) * 64


def wclass(w):
    v, c = _classes()
    i = v.get(w)
    return int(c[i]) if i is not None and i < len(c) else -1


def numval(t):
    if t[0] == "$" or t[0].isdigit():
        try:
            return float(t.lstrip("$").replace(",", ""))
        except ValueError:
            return None
    return NUMERAL.get(t)


def parse(text):
    """Quantity records and the question of a document: (records, sentences, question sentence index)."""
    toks = TOK.findall(text.lower())
    sents, cur = [], []
    for t in toks:
        cur.append(t)
        if t in (".", "?", "!"):
            sents.append(cur); cur = []
    if cur:
        sents.append(cur)
    qi = max([i for i, s in enumerate(sents) if s and s[-1] == "?"] or [len(sents) - 1])
    recs = []
    for si, s in enumerate(sents):
        for j, t in enumerate(s):
            v = numval(t)
            if v is None or (t in ("half", "double", "twice", "triple") and si == qi):
                continue
            if j + 1 < len(s) and s[j + 1] in ("%", "percent"):
                v = v / 100.0  # the meaning of "percent" (numeral reading, supplied)
            unit = next((u for u in s[j + 1: j + 4] if u.isalpha() and u not in FUNC and numval(u) is None), "")
            recs.append({"v": v, "s": si, "j": j, "unit": unit, "word": t.isalpha()})
    return recs, sents, qi


def qunit(sents, qi):
    q = sents[qi] if sents else []
    for j in range(len(q) - 2):
        if q[j] == "how" and q[j + 1] in ("many", "much"):
            return next((u for u in q[j + 2: j + 5] if u.isalpha() and u not in FUNC), "")
    return ""


def _h(*k):
    return zlib.crc32(repr(k).encode()) % NB  # stable across processes


def _ctx_feats(tag, words):
    out = []
    for w in set(words):
        if w.isalpha() and w not in FUNC:
            out.append(_h(tag, w)); out.append(_h(tag + "c", wclass(w)))
    return out


def vfeats(v, level, n_unused, story=True):
    """Word-free plausibility of a (partial) result: integer, sign (with or without a story context), and how many
    stated quantities stay unused."""
    return [_h("int", level, abs(v - round(v)) < 1e-9), _h("neg", level, v < 0, story), _h("unused", level, min(n_unused, 4))]


def apply(op, a, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    return a / b if b else None


class Doc:
    def __init__(self, text):
        self.recs, self.sents, self.qi = parse(text)
        self.qu = qunit(self.sents, self.qi)
        self.subj = [next((w for w in sn if w.isalpha() and w not in FUNC and numval(w) is None), "") for sn in self.sents]
        q = self.sents[self.qi] if self.sents else []
        self.qent = ""
        for j, w in enumerate(q[:-1]):
            if w in ("does", "do", "did", "will", "is", "was", "can") and q[j + 1].isalpha() and q[j + 1] not in FUNC:
                self.qent = q[j + 1]
                break
        q = self.sents[self.qi] if self.sents else []
        self.qwords = q
        self._opf = {}
        self._sv = {}
        self._df = {}
        # the operation is signalled by the event, not by the counted things: units are not operation cues
        uc = {}
        for r in self.recs:
            uc[r["unit"]] = uc.get(r["unit"], 0) + 1
        self.units = {u for u, k in uc.items() if k >= 2} | {self.qu}  # the shared counted things

    def op_feats(self, op, role, si):
        """Features of an operation with an operand from sentence si in a role (a or b), and of the question."""
        k = (op, role, si)
        if k not in self._opf:
            f = _ctx_feats(f"o{op}{role}", [w for w in self.sents[si] if w not in self.units]) if si >= 0 else []
            if role == "a":
                f += _ctx_feats(f"q{op}", [w for w in self.qwords if w not in self.units]) + [_h("op", op)]
            self._opf[k] = f
        return self._opf[k]

    def depth_feats(self, level):
        """How many steps the question asks for, read from its words (ARCH-047); empty unless DEPTH_FEATS is set."""
        if not DEPTH_FEATS:
            return []
        if level not in self._df:
            self._df[level] = _ctx_feats(f"qd{level}", [w for w in self.qwords if w not in self.units])
        return self._df[level]

    def svec(self, si):
        if si not in self._sv:
            ws = self.qwords if si == "q" else self.sents[si]
            self._sv[si] = wemb([w for w in ws if w not in self.units])
        return self._sv[si]

    def rec_feats(self, op, role, r):
        n = len(self.sents)
        ent = self.subj[r["s"]] if r["s"] < len(self.subj) else ""
        return [_h("ent", op, role, ent == self.qent and ent != ""), _h("inq", op, role, r["s"] == self.qi), _h("unit", op, role, r["unit"] == self.qu and self.qu != ""),
                _h("word", op, role, r["word"]), _h("last", op, role, r["s"] == n - 2)]

    def candidates(self):
        """Depth 0 and 1 candidates [(value, feature ids, dense keys)]; d1 also keeps (operands used, last sentence)."""
        R = self.recs
        out = []
        for r in R:
            f = [_h("d0"), _h("d0inq", r["s"] == self.qi), _h("d0ent", self.subj[r["s"]] == self.qent), _h("d0unit", r["unit"] == self.qu and self.qu != ""),
                 _h("d0word", r["word"])] + _ctx_feats("d0q", self.qwords) + vfeats(r["v"], 0, len(R) - 1, len(self.sents) > 1)
            out.append((r["v"], f, []))
        d1 = []
        for i, k in itertools.permutations(range(len(R)), 2):
            a, b = R[i], R[k]
            for op in OPS:
                v = apply(op, a["v"], b["v"])
                if v is None:
                    continue
                f = ([_h("d1"), _h("ord", op, i < k), _h("same", op, a["s"] == b["s"]),
                      _h("sament", op, self.subj[a["s"]] == self.subj[b["s"]])] + self.op_feats(op, "a", a["s"])
                     + self.op_feats(op, "b", b["s"]) + self.rec_feats(op, "a", a) + self.rec_feats(op, "b", b)
                     + vfeats(v, 1, len(R) - 2, len(self.sents) > 1))
                f = f + self.depth_feats(1)
                dk = [(BLOCK[op, "a"], a["s"]), (BLOCK[op, "b"], b["s"]), (BLOCK[op, "q"], "q")]
                d1.append((v, f, dk, {i, k}, max(a["s"], b["s"])))
        out += [(v, f, dk) for v, f, dk, _, _ in d1]
        return out, d1

    def score(self, theta, W, f, dk):
        return theta[f].sum() + sum(W[b] @ self.svec(si) for b, si in dk)

    def extend(self, prev, theta, W, beam, level):
        """Next-level candidates: the `beam` best results of the previous level combined with one more record
        (successive computation: a result becomes an operand). Items: (value, features, dense keys, used, last sentence)."""
        R = self.recs
        if not prev:
            return []
        sc = np.array([self.score(theta, W, f, dk) for _, f, dk, _, _ in prev])
        out = []
        for ix in np.argsort(-sc, kind="stable")[:beam]:
            v1, f1, dk1, used, s1 = prev[ix]
            for k, c in enumerate(R):
                if k in used:
                    continue
                for op in OPS:
                    for first in (True, False):
                        v = apply(op, v1, c["v"]) if first else apply(op, c["v"], v1)
                        if v is None or not math.isfinite(v) or abs(v) > 1e9:
                            continue
                        role = "b" if first else "a"
                        f = (f1 + [_h("d%d" % level), _h("ord2", op, first, k > max(used))] + self.op_feats(op, role, c["s"])
                             + self.rec_feats(op, role, c) + [_h("chain", op, s1 <= c["s"])]
                             + vfeats(v, level, len(R) - len(used) - 1, len(self.sents) > 1)) + self.depth_feats(level)
                        out.append((v, f, dk1 + [(BLOCK[op, role], c["s"])], used | {k}, max(s1, c["s"])))
        return out

    def dist(self, theta, W, beam=20, depth=2):
        """{value: probability} over all derivations (values rounded to 6 decimals), the candidates and their P."""
        c0, d1 = self.candidates()
        cands, prev = list(c0), d1
        for level in range(2, depth + 1):
            prev = self.extend(prev, theta, W, beam, level)
            cands += [(v, f, dk) for v, f, dk, _, _ in prev]
        if not cands:
            return {}, cands, None
        s = np.array([self.score(theta, W, f, dk) for _, f, dk in cands])
        p = np.exp(s - s.max()); p /= p.sum()
        out = {}
        for (v, _, _), q in zip(cands, p):
            if math.isfinite(v):
                out[round(v, 6)] = out.get(round(v, 6), 0.0) + q
        return out, cands, p


def train(path, out, epochs=6, lr=0.5, lr_d=0.2, l2=1e-4, beam=20, dense=True, depth=2):
    docs = [json.loads(x) for x in open(path)]
    theta, W = np.zeros(NB), np.zeros((len(BLOCK), 64))
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        ll, hit = 0.0, 0
        for i in rng.permutation(len(docs)):
            d = Doc(docs[i]["text"]); ans = float(docs[i]["answer"])
            dist, cands, p = d.dist(theta, W, beam, depth)
            if not cands:
                continue
            gold = np.array([abs(v - ans) < 1e-6 for v, _, _ in cands])
            if not gold.any():
                continue
            pg = p * gold; z = pg.sum()
            ll += math.log(max(z, 1e-300))
            hit += int(max(dist, key=dist.get) == round(ans, 6))
            g = pg / z - p  # gradient of the log marginal likelihood w.r.t. each candidate's score
            for (v, f, dk), gi in zip(cands, g):
                if abs(gi) > 1e-6:
                    np.add.at(theta, f, lr * gi)
                    if dense:
                        for b, si in dk:
                            W[b] += lr_d * gi * d.svec(si)
            theta *= (1 - l2); W *= (1 - l2)
        print(f"epoch {ep} train ll/doc {ll / len(docs):.3f} top1 {hit / len(docs):.3f}", flush=True)
    np.savez_compressed(out, theta=theta.astype(np.float32), W=W.astype(np.float32))


def load_model(path):
    z = np.load(path)
    W = z["W"].astype(np.float64) if "W" in z.files else np.zeros((len(BLOCK), 64))
    return z["theta"].astype(np.float64), W


def load_items(src):
    if src == "gsm8k-train":
        from datasets import load_dataset
        g = load_dataset("openai/gsm8k", "main", split="train", revision="740312add88f781978c0658806c59bc2815b9866")
        return [(r["question"], float(r["answer"].split("####")[-1].replace(",", "").strip())) for r in g.select(range(1000))]
    if src == "svamp-train":
        import glob
        import pandas as pd
        f = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--ChilleD--SVAMP/snapshots/*/data/train-*.parquet"))[0]
        return [(r.Body + " " + r.Question, float(r.Answer)) for r in pd.read_parquet(f).itertuples()]
    return [(d["text"], float(d["answer"])) for d in map(json.loads, open(src))]


def evaluate(model, src, beam=20, depth=int(os.environ.get("NUMOP_DEPTH", 2))):
    theta, W = load_model(model)
    items = load_items(src)
    top1 = reach = 0
    for text, ans in items:
        dist, cands, _ = Doc(text).dist(theta, W, beam, depth)
        if dist:
            top1 += int(abs(max(dist, key=dist.get) - ans) < 1e-6)
            reach += int(any(abs(v - ans) < 1e-6 for v in dist))
    print(f"{src}: n {len(items)} top1 {top1 / len(items):.3f} reachable {reach / len(items):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], dense="--nodense" not in sys.argv, depth=3 if "--d3" in sys.argv else 2)
    else:
        for s in sys.argv[3:]:
            evaluate(sys.argv[2], s)
