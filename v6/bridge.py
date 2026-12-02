"""SEMANTIC-BRIDGE-001 (EXPLORATORY, overnight 2026-12-02): which frozen pre-training base grounds arithmetic phrasings?

The mid-training grounding suite (mid/families.py, session 001 section 2.7; read-only, imported, never edited) is held
FIXED: the same 16 leave-families-out partitions, the same generated training/test stories (deterministic seeds), the
same frame supervision (gold per-sentence frames), the same learner (multinomial logistic regression, C = 10, over the
E/Q slot pattern + a dense base block), the same base-driven entity detection, and the same exact executor. Only the
dense block the learner reads (the frozen base's representation of the sentence) changes.

Bases (all frozen; nothing here is fitted to the base):
  word        mid's `lr`: word unigrams/bigrams of the abstracted sentence (no base)
  slots       mid's `slots`: slot pattern only (no base features; 10k base entity detection)
  E10         mid's `emb` with the 10k base: mean over the sentence's words of the unit-normalised 10k PPMI-SVD
              embedding (data-ts/embed-10000-svd-32.npz, = ckpt/fblock-F1-10k ein = ckpt/explore-10k-BC-pen ein)
  E10+K2      + K2 static role: mean over the same words of the word's training-average HMM forward posterior
              (data-ts/hmm-10000-50.npz, averaged over train[:10000]) projected by P (32 dims, ctx10k.py's P)
  E10+H1      + H1 occurrence role: mean over the same words of the causal forward posterior after the word, the HMM
              run over the sentence from its start (as in pre-training, where sentences are the HMM's sequences),
              projected by P
  E10+K2+H1   both; H1 / K2 alone (no embedding) as single-block controls
  ctx10/read10  mid's `ctx` / `read` arms on ckpt/explore-10k-BC-pen (its attention = runs/explore/t10-BC-p.npy,
              verified identical), run through the engine (qlm.BlockModel): sentence mean of [e(cur); r] / of r
  E10+rQ      non-mean variant: E10 + the attention read r at the state whose current token is the sentence's first
              quantity (so r reads the prefix before it: subject and verb); the final state if no quantity
  E10+rEnd    E10 + r at the sentence's final state (current token = last token, r over the rest of the sentence)
  E100        mid's `emb` with base v1 (ckpt/day-100k-BC-pen; ein = fblock-F1-100k ein, 64 dims): reference
Every non-embedding block is centred and scaled on the training rows to the embedding block's mean column RMS (the
ctx10k.py convention), so the fixed C = 10 penalty treats blocks comparably. No language-interpretation rule is
supplied: the role/attention features are whatever the frozen statistical models compute.

Three levels are reported per arm:
  (1) present: a low-capacity probe (logistic regression, C = 1, dense block only, no slots/words) trained on half of
      the HELD-OUT-family test stories and scored on the other half (2-fold by story), predicting the factored
      event label type:dir (learn.factorise). Controls: word identity (bag of words, the lexical upper bound) and
      the slot pattern. In-family decodability is nearly trivial for any representation containing word identity,
      so this level can only say "absent", never "useful".
  (2) accessible: the mid learner's per-sentence frame accuracy on held-out families (trained on training families).
  (3) used: exact answer end to end (the learner's frames executed by the supplied exact executor; trace = every
      frame right).
The verb-quantity failure family is the held-out sentences built from the phrasings "less", "owned", "kept",
"took ... from" and "was given ... by" (selected by keyword, for analysis only; "fewer" reported alongside).

Mechanisms: PPMI-SVD, EM-trained HMM forward posteriors, a fixed SVD projection, bilinear softmax attention reads,
logistic regression. No hidden layers, no MLP, no random features.
    OMP_NUM_THREADS=3 nice -n 10 python3 v6/bridge.py OUT.json [--partitions 16] [--sizes 1000] [--arms ...]
Prototype status: experiment harness; SEMANTIC-BRIDGE-001: frozen-base features; logistic probes are evaluation
only; uses qlm-block::model.
"""
import argparse, json, os, re, sys, time
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "mid"))
sys.path.insert(0, os.path.join(ROOT, "v5"))
import families as fam  # noqa: E402  (mid suite, read-only)
from learn import Arm, Base, CheckedArm, frame_valid, feats, abstract, unit_qs, gold_frames, gold_entities, factorise, execute, parse_num  # noqa: E402
import hmm as hmmmod  # noqa: E402

B10_PATH, B10_ID = "ckpt/explore-10k-BC-pen", "68e5d78db2a321bd19a56506bd84617b8c0ae793b2c60d6971e89890caffe980"
FAIL = {"less": lambda w: "less" in w and "than" in w, "owned": lambda w: "owned" in w, "kept": lambda w: "kept" in w,
        "took-from": lambda w: "took" in w and "from" in w, "given-by": lambda w: "given" in w and "by" in w,
        "fewer": lambda w: "fewer" in w}


def tag(unit):
    w = set(unit.split())
    return [k for k, f in FAIL.items() if f(w)]


# ------------------------------------------------------------------ frozen 10k role features
class Roles:
    """HMM roles over the data-ts vocabulary. K2[w] = mean forward posterior after w over train[:10000]; H1 of an
    occurrence = forward posterior after it given its sentence prefix. Both projected by P (ctx10k.py)."""

    def __init__(self, path="data-ts/hmm-10000-50.npz", n_train=10000):
        vocab = open("data-ts/vocab.txt").read().split()
        self.wid = {w: i for i, w in enumerate(vocab)}
        H = hmmmod.HMM.load(path, self.wid)
        self.pi, self.A, self.E = H.pi, H.A, H.E
        L = np.log(np.maximum(H.A @ H.E, 1e-300))
        L -= L.mean(0, keepdims=True)
        U_, S_, _ = np.linalg.svd(L, full_matrices=False)
        self.P = U_[:, :32] * S_[:32]
        K, V1 = self.E.shape
        acc, cnt = np.zeros((V1, K)), np.zeros(V1)
        t0 = time.time()
        for i, line in enumerate(open("data-ts/train.txt")):
            if i >= n_train:
                break
            ids = [self.wid[w] for w in line.split()]
            post = self.forward(ids)
            np.add.at(acc, ids, post)
            np.add.at(cnt, ids, 1)
        acc[cnt > 0] /= cnt[cnt > 0, None]
        self.K2P = acc @ self.P
        self.K2P[cnt == 0] = 0.0
        self.seen = cnt > 0
        self.cache = {}
        print(f"roles {path}: K2 over train[:{n_train}] in {time.time() - t0:.0f}s; {int(self.seen.sum())} words seen", flush=True)

    def forward(self, ids):
        a, out = self.pi, np.zeros((len(ids), self.E.shape[0]))
        for t, y in enumerate(ids):
            post = a * self.E[:, y]
            post /= post.sum()
            out[t] = post
            a = post @ self.A
        return out

    def h1(self, unit):
        if unit not in self.cache:
            ids = [self.wid.get(t, self.wid["3"]) for t in unit.split()]
            self.cache[unit] = self.forward(ids) @ self.P
        return self.cache[unit]


# ------------------------------------------------------------------ engine states (attention) of the 10k base
class States:
    def __init__(self, base):
        self.base = base
        base.ctx("a")  # loads the engine BlockModel exactly as mid's Base does
        self.cache = {}

    def run(self, unit):
        if unit not in self.cache:
            ids = [self.base.idx.get(t, self.base.idx["3"]) for t in unit.split()] + [len(self.base.idx)]
            self.cache[unit] = np.asarray(self.base._bm.run(ids)["states"])
        return self.cache[unit]

    def read_at(self, unit, where):
        st = self.run(unit)
        d = st.shape[1] // 2
        toks = unit.split()
        L = len(toks)
        if where == "Q":
            q = next((i for i, t in enumerate(toks) if parse_num(t) is not None), None)
            t = q + 1 if q is not None else L
        else:
            t = L
        return st[t, d:]


# ------------------------------------------------------------------ dense blocks
class Blocks:
    def __init__(self, base, roles=None, states=None):
        self.base, self.roles, self.states = base, roles, states

    def positions(self, toks):
        return [i for i, t in enumerate(toks) if self.base.has(t)]

    def block(self, name, unit, toks):
        pos = self.positions(toks)
        if name == "emb":
            return np.mean([self.base.vec(toks[i]) for i in pos], 0) if pos else np.zeros(self.base.E.shape[1])
        if name == "K2":
            return np.mean([self.roles.K2P[self.roles.wid[toks[i]]] for i in pos], 0) if pos else np.zeros(32)
        if name == "H1":
            h = self.roles.h1(unit)
            return h[pos].mean(0) if pos else np.zeros(32)
        if name in ("rQ", "rEnd"):
            return self.states.read_at(unit, name[1:])
        raise KeyError(name)


class FeatLR:
    """Slot pattern (sparse, as mid's LR with bag=False) + dense blocks. C = 10 as everywhere in the mid suite."""

    def __init__(self, blocks, names, C=10.0, slots=True):
        self.B, self.names, self.C, self.slots = blocks, names, C, slots

    def dense(self, toks_list, units):
        return [np.stack([self.B.block(n, u, t) for t, u in zip(toks_list, units)]) for n in self.names]

    def _x(self, toks_list, units, fit=False):
        from scipy.sparse import csr_matrix, hstack
        parts = []
        if self.slots:
            rows, cols, vals = [], [], []
            for i, toks in enumerate(toks_list):
                toks = [t for t in toks if t == "<Q>" or (t[0] == "E" and t[1:].isdigit())]
                for t, m in feats(toks).items():
                    j = self.fidx.get(t)
                    if j is None and fit:
                        j = self.fidx[t] = len(self.fidx)
                    if j is not None:
                        rows.append(i); cols.append(j); vals.append(m)
            parts.append(csr_matrix((vals, (rows, cols)), shape=(len(toks_list), max(1, len(self.fidx)))))
        D = self.dense(toks_list, units)
        if fit:
            emb = np.stack([self.B.block("emb", u, t) for t, u in zip(toks_list, units)])
            target = np.sqrt(((emb - emb.mean(0)) ** 2).mean(0)).mean()
            self.norm = {}
            for n, X in zip(self.names, D):
                mu = X.mean(0)
                rms = np.sqrt(((X - mu) ** 2).mean(0)).mean()
                self.norm[n] = (np.zeros_like(mu), 1.0) if n == "emb" else (mu, target / max(rms, 1e-12))
        for n, X in zip(self.names, D):
            mu, s = self.norm[n]
            parts.append(csr_matrix((X - mu) * s))
        return hstack(parts).tocsr()

    def fit(self, toks_list, y, units):
        from sklearn.linear_model import LogisticRegression
        self.fidx = {}
        X = self._x(toks_list, units, fit=True)
        self.const = y[0] if len(set(y)) == 1 else None
        if self.const is None:
            self.m = LogisticRegression(C=self.C, max_iter=3000).fit(X, y)
        return self

    def predict_many(self, toks_list, units):
        if self.const is not None:
            return [self.const] * len(toks_list)
        return list(self.m.predict(self._x(toks_list, units)))


class FeatArm(Arm):
    """mid's Arm with base entity detection (as `emb`) and a FeatLR frame classifier over the named blocks."""

    def __init__(self, kind, base, blocks, names):
        super().__init__(kind, base)
        self.B, self.names = blocks, names

    def fit(self, problems):
        t0 = time.process_time()
        self.ents = gold_entities(problems)
        self.seen = set(t for p in problems for u in p["units"] for t in u.split())
        self.ent_cands = sorted(w for w in self.ents if self.base.has(w))
        self.non_cands = sorted(w for w in self.seen - self.ents if self.base.has(w) and parse_num(w) is None)
        X, y, U = [], [], []
        for p in problems:
            for (toks, _, _, fr), u in zip(gold_frames(p, self.is_ent_train), p["units"]):
                X.append(toks); y.append(fr); U.append(u)
        self.train_frames = set(y)
        self.clf = FeatLR(self.B, self.names).fit(X, y, U)
        self.fit_cpu = time.process_time() - t0
        return self

    def is_ent(self, tok):
        if tok in self.ents:
            return True
        if tok in self.seen:
            return False
        e = self.base.nearest(tok, self.ent_cands)
        n = self.base.nearest(tok, self.non_cands)
        if e is None:
            return False
        return float(self.base.vec(tok) @ self.base.vec(e)) > float(self.base.vec(tok) @ self.base.vec(n))

    def solve(self, p):
        qids = unit_qs(p["units"])
        qvals, g = {}, 0
        for u in p["units"]:
            for tok in u.split():
                v = parse_num(tok)
                if v is not None:
                    qvals[g] = v; g += 1
        abstr = [abstract(u, qids[i], self.is_ent) for i, u in enumerate(p["units"])]
        preds = self.clf.predict_many([t for t, _, _ in abstr], p["units"])
        bound = [(json.loads(fr), emap, qmap, qvals) for (_, emap, qmap), fr in zip(abstr, preds)]
        ans, envs, err = execute(bound)
        return dict(answer=None if ans is None else str(ans), frames=preds, envs=envs, error=err,
                    ents=[sorted(e) for _, e, _ in abstr])


class FeatChecked(FeatArm):
    """`<arm>+chk`: the FeatArm frame classifier decoded as mid's CheckedArm (session 002): the most probable training
    frame that type-checks against the sentence's slots and the story state so far (the executor's own definedness
    rule; nothing learned or supplied beyond it)."""

    def solve(self, p):
        qids = unit_qs(p["units"])
        qvals, g = {}, 0
        for u in p["units"]:
            for tok in u.split():
                v = parse_num(tok)
                if v is not None:
                    qvals[g] = v; g += 1
        abstr = [abstract(u, qids[i], self.is_ent) for i, u in enumerate(p["units"])]
        clf = self.clf
        toks = [t for t, _, _ in abstr]
        if clf.const is not None:
            ranked = [[clf.const]] * len(toks)
        else:
            P = clf.m.predict_proba(clf._x(toks, p["units"]))
            ranked = [list(clf.m.classes_[np.argsort(-row)]) for row in P]
        defined, frames, bound = set(), [], []
        for (tk, emap, qmap), cands in zip(abstr, ranked):
            choice = next((c for c in cands if frame_valid(json.loads(c), emap, qmap, defined)), cands[0])
            fr = json.loads(choice)
            inv = {v: k for k, v in emap.items()}
            for d, _, _ in fr:
                if d.startswith("E") and d in inv:
                    defined.add(inv[d])
            frames.append(choice); bound.append((fr, emap, qmap, qvals))
        ans, envs, err = execute(bound)
        return dict(answer=None if ans is None else str(ans), frames=frames, envs=envs, error=err,
                    ents=[sorted(e) for _, e, _ in abstr])


# ------------------------------------------------------------------ evaluation with per-unit records
def ops_of(fr):
    return sorted(op for _, op, _ in json.loads(fr))


def lab(fr):
    f = factorise(fr)
    return f["type"] + (":" + f["dir"] if "dir" in f else "") + (":" + f["src"] if "src" in f else "")


def evaluate(arm, problems):
    """Same story-level definitions as mid/run001.evaluate (acc, trace, unit_frame), plus per-unit records for the
    failure family and the factor labels."""
    c = Counter()
    fam_c = defaultdict(Counter)
    for p in problems:
        r = arm.solve(p)
        ok = r["answer"] == p["answer"]
        gents = gold_entities([p])
        gold = gold_frames(p, lambda t: t in gents)
        ent_ok = all(sorted(g[1]) == e for g, e in zip(gold, r["ents"]))
        fr_ok = [g[3] == f for g, f in zip(gold, r["frames"])]
        trace = ent_ok and all(fr_ok)
        c["n"] += 1; c["correct"] += ok; c["trace"] += trace
        c["units"] += len(gold); c["unit_frame"] += sum(fr_ok)
        c["unit_lab"] += sum(lab(g[3]) == lab(f) for g, f in zip(gold, r["frames"]))
        tags = set()
        for u, g, f, k in zip(p["units"], gold, r["frames"], fr_ok):
            for t in tag(u):
                tags.add(t)
                fc = fam_c[t]
                fc["units"] += 1; fc["frame"] += k; fc["lab"] += lab(g[3]) == lab(f)
                fc["gold_in_train"] += g[3] in arm.train_frames
                fc["pred:" + lab(f)] += 1
                fc["gold:" + lab(g[3])] += 1
        for t in tags:
            fam_c[t]["stories"] += 1; fam_c[t]["stories_correct"] += ok; fam_c[t]["stories_trace"] += trace
    out = dict(n=c["n"], acc=c["correct"] / c["n"], trace=c["trace"] / c["n"], unit_frame=c["unit_frame"] / c["units"],
               unit_lab=c["unit_lab"] / c["units"], fail={k: dict(v) for k, v in fam_c.items()})
    return out


# ------------------------------------------------------------------ level (1): in-family presence probe
def presence(test, arm, rep):
    """2-fold (by story) logistic probe, C = 1, on held-out-family sentences: dense representation -> type:dir label.
    `rep` is a function (unit, abstracted toks) -> vector, or "bow" (word identity) / "slots"."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction import DictVectorizer
    rows = []
    for si, p in enumerate(test):
        gents = gold_entities([p])
        for u, g in zip(p["units"], gold_frames(p, lambda t: t in gents)):
            rows.append((si % 2, u, g[0], lab(g[3]), tag(u)))
    if rep in ("bow", "slots"):
        dv = DictVectorizer()
        keep = (lambda t: True) if rep == "bow" else (lambda t: t == "<Q>" or (t[0] == "E" and t[1:].isdigit()))
        X = dv.fit_transform([dict(feats([t for t in r[2] if keep(t)])) for r in rows])
    else:
        X = np.stack([rep(r[1], r[2]) for r in rows])
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    y = np.array([r[3] for r in rows]); fold = np.array([r[0] for r in rows])
    pred = np.empty(len(y), dtype=object)
    for f in (0, 1):
        tr, te = fold != f, fold == f
        if len(set(y[tr])) == 1:
            pred[te] = y[tr][0]
        else:
            pred[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr]).predict(X[te])
    ok = pred == y
    out = {"all": float(ok.mean())}
    for k in FAIL:
        m = np.array([k in r[4] for r in rows])
        if m.any():
            out[k] = [int(ok[m].sum()), int(m.sum())]
    return out


def bridge100_roles():
    """Roles of the 100k HMM (data-ts/hmm-100000-50.npz), K2 averaged over train[:100000], its own P."""
    return Roles("data-ts/hmm-100000-50.npz", 100000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--partitions", type=int, default=16)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--sizes", default="1000")
    ap.add_argument("--test-n", type=int, default=400)
    ap.add_argument("--arms", default="word,slots,E10,E10+K2,E10+H1,E10+K2+H1,K2,H1,ctx10,read10,E10+rQ,E10+rEnd,E100")
    ap.add_argument("--probe", default="bow,slots,E10,K2,H1,E10+H1,rQ,E100")
    ap.add_argument("--trainfam", action="store_true", help="also score trained families (sanity)")
    a = ap.parse_args()
    b10 = Base(B10_PATH, expect=B10_ID)
    b100 = Base()
    roles = Roles()
    states = States(b10)
    blk10 = Blocks(b10, roles, states)
    need100 = any(("K2h" in k or "H1h" in k) for k in a.arms.split(","))
    blk100 = Blocks(b100, bridge100_roles() if need100 else None)
    res = json.load(open(a.out)) if os.path.exists(a.out) else dict(
        note=__doc__.split("\n")[0], argv=sys.argv, base10=b10.id, base100=b100.id, rows=[], probes=[])
    done = {(r["partition"], r["n"], r["arm"], r["split"]) for r in res["rows"]}

    def make(kind):
        if kind == "word":
            return Arm("lr", None)
        if kind == "slots":
            return Arm("slots", b10)
        if kind == "E10":
            return Arm("emb", b10)
        if kind == "E100":
            return Arm("emb", b100)
        if kind == "ctx10":
            return Arm("ctx", b10)
        if kind == "read10":
            return Arm("read", b10)
        if "K2h" in kind or "H1h" in kind:  # 100k base: F1-100k embeddings + the 100k HMM's roles
            names = {"E100": "emb", "K2h": "K2", "H1h": "H1"}
            parts = [x for x in kind.split("+") if x != "chk"]
            return (FeatChecked if kind.endswith("+chk") else FeatArm)(kind, b100, blk100, [names[x] for x in parts])
        if kind == "E10+chk":
            return CheckedArm("emb+chk", b10)
        if kind == "E100+chk":
            return CheckedArm("emb+chk", b100)
        chk = kind.endswith("+chk")
        names = ["emb" if x == "E10" else x for x in kind.split("+") if x != "chk"]
        return (FeatChecked if chk else FeatArm)(kind, b10, blk10, names)

    t0 = time.time()
    for part in range(a.first, a.first + a.partitions):
        tr, te = fam.partition(part)
        pool = fam.gen(tr, 1000, f"fam-train:{part}")
        test = fam.gen(te, a.test_n, f"fam-test:{part}", frozenset("\n".join(p["lines"]) for p in pool))
        tests = [("heldfam", test)]
        if a.trainfam:
            tests.append(("trainfam", fam.gen(tr, a.test_n, f"fam-iid:{part}", frozenset("\n".join(p["lines"]) for p in pool))))
        for n in [int(x) for x in a.sizes.split(",")]:
            for kind in a.arms.split(","):
                if all((part, n, kind, s) in done for s, _ in tests):
                    continue
                t1 = time.time()
                arm = make(kind).fit(pool[:n])
                for s, t in tests:
                    m = evaluate(arm, t)
                    m.update(arm=kind, n=n, partition=part, split=s, sec=round(time.time() - t1, 1))
                    res["rows"].append(m)
                print(f"  p{part} n{n} {kind}: {m['acc']:.3f} ({time.time() - t1:.0f}s)", flush=True)
        if a.probe and not any(r["partition"] == part for r in res["probes"]):
            reps = {"bow": "bow", "slots": "slots", "E10": lambda u, t: blk10.block("emb", u, t),
                    "K2": lambda u, t: blk10.block("K2", u, t), "H1": lambda u, t: blk10.block("H1", u, t),
                    "E10+H1": lambda u, t: np.concatenate([blk10.block("emb", u, t), blk10.block("H1", u, t)]),
                    "rQ": lambda u, t: blk10.block("rQ", u, t), "E100": lambda u, t: blk100.block("emb", u, t)}
            pr = {"partition": part}
            for k in a.probe.split(","):
                pr[k] = presence(test, None, reps[k])
            res["probes"].append(pr)
        tmp = a.out + ".tmp"
        json.dump(res, open(tmp, "w"), indent=0)
        os.replace(tmp, a.out)
        print(f"partition {part} done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
