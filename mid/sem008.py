"""MID-SEM-008: EVIDENCE merging. Two documents about the SAME operation (SEM-007: plain union does not add breadth) put together three ways,
with every acquired effect, condition and binding kept as it is; only how an operation is RECOGNISED changes.

Which operations are the same is not supplied: two documents' operations are one capability when their acquired effects (term, roles,
conditions) are identical. Every member of such a group keeps its own binding; the reader tries each member's binding under the group's score.

  merged      plain union (SEM-007's baseline): each document's own log-odds against the background.
  calibrated  SHARED CALIBRATION, no other document's data: each document cross-fits its recogniser (5 folds) on its own sentences and the shared
              background, and fits for each operation a scale and shift of its held-out log-odds (logistic, operation against the rest). The reader
              compares calibrated scores.
  stats       MERGEABLE SUFFICIENT STATISTICS, no retained sentences: each document carries, per operation, the number of sentences, the count of
              each sentence feature, and the sum and scatter of the dense sentence vector. Statistics of one capability ADD. Recognition is the
              generative log-odds against the background from the added statistics (smoothed Bernoulli features; Gaussian, one pooled covariance).
              By construction this equals the same recogniser fitted on the pooled sentences.
  local       LOCAL CONSOLIDATION, retained sentences: for each family of documents that share a capability, ONE penalised recogniser is refitted on
              their pooled sentences (the documents' usual softmax against the background). Other documents are untouched.
  global      one recogniser refitted over every document's sentences (reference for what refitting recognition can do).
References (full refits, SEM-007's): mixed (four learners on 25 + 25), pooled (four learners on 50 + 50), four documents.
    python3 mid/sem008.py OUT.json SET [SET ...]        SEM008_ARMS=a,b,... limits the systems; SEM008_ALPHA, SEM008_TAU set the stats recogniser
"""
import hashlib, json, os, sys
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sem007 as V
Z, S = V.Z, V.S
LETTERS = ["A", "B", "C", "D", "A2", "B2", "D2"]
ALPHA, TAU, RHO = float(os.environ.get("SEM008_ALPHA", 0.5)), float(os.environ.get("SEM008_TAU", 0.25)), 0.1


class All(list):
    """A pool that sem001.learn's `[:50]` does not cut (pooled reference only)."""
    def __getitem__(self, k):
        return self if isinstance(k, slice) else list.__getitem__(self, k)


def sig(d, op):
    return json.dumps(d["ops"][op]["effect"], sort_keys=True)


def sentences(packs, p):
    """A document's retained evidence: (tokens, operation) for the sentences its learner was given."""
    return [(x["text"].split(), op) for op in S.PACKS[p[0]] for x in packs[p][op][:50]]


def feats(toks, kinds, base):
    return S.sent_feats(toks, kinds, base)


def own(d, toks, base):
    s = np.array(d["recog"]) @ S.matrix([feats(toks, d["kinds"], base)], d["scols"])[0]
    return {op: float(s[i] - s[-1]) for i, op in enumerate(d["classes"])}


def groups(docs):
    g = {}
    for p, d in docs.items():
        for op in d["classes"]:
            if d["ops"][op]["effect"]:
                g.setdefault(sig(d, op), []).append((p, op))
    return g


def families(docs, g):
    fam = {p: {p} for p in docs}
    for members in g.values():
        u = set().union(*(fam[p] for p, _ in members))
        for p in u:
            fam[p] = u
    return sorted({tuple(sorted(f)) for f in fam.values()})


# ---------------------------------------------------------------- shared calibration
def calibrate(packs, p, d, bg, base, lam):
    """Scale and shift per operation from the document's own cross-fitted log-odds. Uses its sentences and the shared background only."""
    data = sentences(packs, p)
    classes = d["classes"]
    F = [feats(t, d["kinds"], base) for t, _ in data] + [feats(t, d["kinds"], base) for t in bg]
    y = np.array([classes.index(op) for _, op in data] + [len(classes)] * len(bg))
    X = S.matrix(F, d["scols"])
    fold = np.arange(len(y)) % 5
    np.random.RandomState(8).shuffle(fold)
    lo = np.zeros((len(y), len(classes)))
    for k in range(5):
        W = S.fit_classes(X[fold != k], y[fold != k], len(classes) + 1, lam)
        s = X[fold == k] @ W.T
        lo[fold == k] = s[:, :-1] - s[:, -1:]
    out = {}
    for i, op in enumerate(classes):
        z, t = lo[:, i], (y == i).astype(float)
        wt = np.where(t > 0, 0.5 / t.sum(), 0.5 / (1 - t).sum()) * len(t)          # operation and rest weigh the same: a score of 0 is even odds

        def f(w):
            q = 1 / (1 + np.exp(-(w[0] * z + w[1])))
            return -(wt * (t * np.log(q + 1e-12) + (1 - t) * np.log(1 - q + 1e-12))).sum() + 1e-3 * ((w[0] - 1) ** 2 + w[1] ** 2)
        out[op] = [float(v) for v in minimize(f, np.array([1.0, 0.0]), method="Nelder-Mead").x]
    return out


# ---------------------------------------------------------------- mergeable sufficient statistics
def stats_of(rows, kinds, base):
    n, counts, s, sc = 0, {}, None, None
    for toks in rows:
        sp, dv = feats(toks, kinds, base)
        n += 1
        for k, v in sp.items():
            if v:
                counts[k] = counts.get(k, 0) + 1
        s = dv.copy() if s is None else s + dv
        sc = np.outer(dv, dv) if sc is None else sc + np.outer(dv, dv)
    return dict(n=n, counts=counts, sum=s, scatter=sc)


def add_stats(a, b):
    c = dict(a["counts"])
    for k, v in b["counts"].items():
        c[k] = c.get(k, 0) + v
    return dict(n=a["n"] + b["n"], counts=c, sum=a["sum"] + b["sum"], scatter=a["scatter"] + b["scatter"])


class Generative:
    """Log-odds of each capability against the background from added statistics."""
    def __init__(self, st, bgst, kinds, base, alpha=ALPHA, tau=TAU):
        self.kinds, self.base, self.tau, self.keys = kinds, base, tau, sorted(st)
        cl = [st[k] for k in self.keys] + [bgst]
        self.vocab = sorted(set().union(*(c["counts"] for c in cl)))
        P = np.array([[(c["counts"].get(f, 0) + alpha) / (c["n"] + 2 * alpha) for f in self.vocab] for c in cl])
        self.on, self.off = np.log(P) - np.log(1 - P), np.log(1 - P).sum(1)
        dim = len(bgst["sum"])
        self.lin = self.const = None
        if dim:
            mu = np.array([c["sum"] / c["n"] for c in cl])
            Wc = sum(c["scatter"] - c["n"] * np.outer(m, m) for c, m in zip(cl, mu)) / max(1, sum(c["n"] for c in cl) - len(cl))
            Wc += RHO * np.trace(Wc) / dim * np.eye(dim)
            A = np.linalg.solve(Wc, mu.T).T
            self.lin, self.const = A, -0.5 * (A * mu).sum(1)
        self.ix = {f: i for i, f in enumerate(self.vocab)}

    def __call__(self, toks):
        sp, dv = feats(toks, self.kinds, self.base)
        s = self.off.copy()
        for k, v in sp.items():
            if v and k in self.ix:
                s += self.on[:, self.ix[k]]
        if self.lin is not None:
            s += self.lin @ dv + self.const
        return {k: self.tau * float(s[i] - s[-1]) for i, k in enumerate(self.keys)}


# ---------------------------------------------------------------- refitted recognisers (local, global)
def refit(members, packs, docs, bg, base, lam):
    """One softmax over the capabilities of `members` (documents), fitted on their pooled retained sentences and the background."""
    kinds = docs[members[0]]["kinds"]
    keys = sorted({sig(docs[p], op) for p in members for op in docs[p]["classes"] if docs[p]["ops"][op]["effect"]})
    rows, y = [], []
    for p in members:
        for toks, op in sentences(packs, p):
            if docs[p]["ops"][op]["effect"]:
                rows.append(feats(toks, kinds, base))
                y.append(keys.index(sig(docs[p], op)))
    rows += [feats(t, kinds, base) for t in bg]
    y += [len(keys)] * len(bg)
    cols = {}
    X = S.matrix(rows, cols, True)
    W = S.fit_classes(X, np.array(y), len(keys) + 1, lam)

    def score(toks):
        s = W @ S.matrix([feats(toks, kinds, base)], cols)[0]
        return {k: float(s[i] - s[-1]) for i, k in enumerate(keys)}
    return score


# ---------------------------------------------------------------- the reader
class Lib(Z.Beam):
    """Beam reader over documents; `group_score(toks)` gives a score per capability (None: every document's own log-odds).
    Each member of a capability's group is offered with its own binding, the member that recognises the sentence best by itself first."""
    def __init__(self, docs, base, group_score=None, cal=None, **kw):
        self.named, self.gs, self.cal, self.memo = docs, group_score, cal, {}
        super().__init__(list(docs.values()), base, **kw)

    def scores(self, toks):
        k = tuple(toks)
        if k not in self.memo:
            out = []
            g = self.gs(toks) if self.gs else None
            for p, d in self.named.items():
                for op, lo in own(d, toks, self.base).items():
                    if not d["ops"][op]["effect"]:
                        continue
                    if self.cal:
                        a, b = self.cal[p][op]
                        v = a * lo + b
                    else:
                        v = g[sig(d, op)] if g else lo
                    out.append((v, lo, op, d))
            out.sort(key=lambda z: (-z[0], -z[1]))
            self.memo[k] = [(v, op, d) for v, _, op, d in out]
        return self.memo[k]


class Greedy(Lib):
    story = S.System.story


def build(base, arms=None, arm=Z.ARM):
    packs, bg = {p: S.load_pack(p) for p in LETTERS}, S.background(base)[:200]
    docs = {p: V.learner(packs, p, bg, base, arm) for p in LETTERS}
    g = groups(docs)
    fams = families(docs, g)
    kinds = docs["A"]["kinds"]
    info = dict(groups={", ".join(f"{p}.{op}" for p, op in m): len(m) for m in g.values()}, families=[list(f) for f in fams], documents={p: d["id"] for p, d in docs.items()})
    libs = {}

    def want(k):
        return arms is None or k in arms
    four = {p: docs[p] for p in "ABCD"}
    if want("four"):
        libs["four"] = Lib(four, base)
    if want("merged"):
        libs["merged"] = Lib(docs, base)
    if want("calibrated"):
        cal = {p: calibrate(packs, p, docs[p], bg, base, Z.LAM) for p in LETTERS}
        info["calibration"] = cal
        libs["calibrated"] = Lib(docs, base, cal=cal)
    if want("stats") or want("stats-four"):
        bgst = stats_of(bg, kinds, base)
        per = {p: {op: stats_of([t for t, o in sentences(packs, p) if o == op], kinds, base) for op in docs[p]["classes"] if docs[p]["ops"][op]["effect"]} for p in LETTERS}
        for name, lets in (("stats", LETTERS), ("stats-four", list("ABCD"))):
            if not want(name):
                continue
            st = {}
            for p in lets:
                for op, s_ in per[p].items():
                    k = sig(docs[p], op)
                    st[k] = add_stats(st[k], s_) if k in st else s_
            if name == "stats":                                   # added statistics equal the statistics of the pooled sentences
                k0 = sig(docs["A"], "gain")
                pooled = stats_of([t for p in ("A", "A2") for t, o in sentences(packs, p) if o == "gain"], kinds, base)
                assert st[k0]["n"] == pooled["n"] and st[k0]["counts"] == pooled["counts"] and np.allclose(st[k0]["scatter"], pooled["scatter"])
            libs[name] = Lib({p: docs[p] for p in lets}, base, Generative(st, bgst, kinds, base))
    if want("local"):
        fs = [(f, refit(list(f), packs, docs, bg, base, Z.LAM)) for f in fams if len(f) > 1]
        single = {p: docs[p] for f in fams if len(f) == 1 for p in f}

        def local(toks, fs=fs, single=single):
            out = {}
            for _, sc in fs:
                out.update(sc(toks))
            for p, d in single.items():
                for op, lo in own(d, toks, base).items():
                    if d["ops"][op]["effect"]:
                        out[sig(d, op)] = lo
            return out
        libs["local"] = Lib(docs, base, local)
    if want("global"):
        libs["global"] = Lib(docs, base, refit(LETTERS, packs, docs, bg, base, Z.LAM))
    if want("mixed"):
        mix = {p: {op: [x for pair in zip(packs[p][op][:25], packs[p + "2"][op][:25]) for x in pair] for op in S.PACKS[p]} for p in "ABD"}
        mix["C"] = packs["C"]
        libs["mixed"] = Lib({p: V.learner(mix, p, bg, base, arm, name=p + "-mixed") for p in "ABCD"}, base)
    if want("pooled"):
        n0, Z.N = Z.N, 100
        pool = {p: {op: All(packs[p][op][:50] + packs[p + "2"][op][:50]) for op in S.PACKS[p]} for p in "ABD"}
        pool["C"] = packs["C"]
        libs["pooled"] = Lib({p: (V.learner(pool, p, bg, base, arm, name=p + "-pooled") if p != "C" else docs["C"]) for p in "ABCD"}, base)
        Z.N = n0
    return libs, info


def main():
    out, names = sys.argv[1], sys.argv[2:]
    arms = os.environ.get("SEM008_ARMS")
    arms = arms.split(",") if arms else None
    base = S.Base()
    Z.USE["pre"] = True
    libs, info = build(base, arms)
    for extra in [a for a in (arms or []) if ":" in a]:                # e.g. local:words, merged:shuf+words
        k, arm = extra.split(":")
        libs[extra] = build(base, [k], arm)[0][k]
    res = dict(code={f: hashlib.sha256(open(f"{HERE}/{f}", "rb").read()).hexdigest()[:16] for f in ("sem001.py", "sem002.py", "sem007.py", "sem008.py")},
               settings=dict(alpha=ALPHA, tau=TAU, rho=RHO, lam=Z.LAM, arm=Z.ARM), info=info, sets={})
    for name in names:
        path = f"{S.SEM}/{name}/items.jsonl"
        stories = [json.loads(l) for l in open(path)]
        res["sets"][name] = dict(sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(), systems={})
        for k, lib in libs.items():
            lib.memo = {}
            rr = S.score_stories(lib, stories)
            res["sets"][name]["systems"][k] = rr
            print(f"{name:7s} {k:22s} answer {S.mean(rr, 'answer')} states {S.mean(rr, 'states')} operations {S.mean(rr, 'op')}", flush=True)
        json.dump(res, open(out, "w"), indent=1)
    res["execution"] = Z.executor().report()
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
