"""QLM-MID-MATH-001 learners: sentence -> operation frame, executed exactly over typed state.

Pipeline for one problem (every arm shares steps 1, 2 and 5; arms differ in 3 and 4):
  1. typed reader (SUPPLIED primitive): digit strings and the words zero..ten become exact integers
     (Q slots, numbered by order inside the sentence);
  2. entity detection (LEARNED): a token is an entity if training programs used it as a variable;
     an unseen token is an entity if its nearest seen token in base v1's `ein` space is one
     (base arms only; without the base an unseen token is never an entity);
  3. abstraction: entities -> E1, E2 by first occurrence in the sentence, quantities -> Q;
  4. frame selection (LEARNED): abstracted sentence -> frame, a list of steps over slots, e.g.
     [E1 := sub(E1, Q1); E2 := add(E2, Q1)] for "a gave n o to b";
  5. execution (SUPPLIED): frames instantiated with the sentence's bindings, applied in order to a
     dict of exact Fractions; the frame with dst ANS gives the answer.

The composition of sentences is done by step 5, the sequential executor: it is architecture, not
learned. What the depth and composition tests measure is whether per-sentence frames learned from
short stories stay correct in longer and unseen combinations.

Arms:
  oracle      gold frames (checks the executor and the abstraction)
  nb          counting (naive Bayes over unigrams and bigrams of the abstracted sentence)
  nb+base     nb, with unseen words replaced by their nearest seen word in base v1 `ein` space,
              and base entity detection
  lr          logistic regression over the same features
  lr+base     lr plus the mean base embedding of the sentence's words, and base entity detection
  lr+ctx      lr plus the mean CONTEXTUAL state of the frozen base (engine BlockModel: embedding |
              attention read, 128) over the sentence; base entity detection
  ctx         contextual state plus the E/Q slot pattern only: no word identities
  read        as ctx, with only the attention-read half of the state
  emb         control for ctx: mean INPUT embedding (ein) plus the slot pattern; no words, no context
  slots       control for emb: the slot pattern alone (base entity detection only)
  readmax     slot pattern + mean (+) max over the sentence of the attention-read half of the state
  embmax      matched control: slot pattern + mean (+) max of the embedding half of the state
  tok         answer-as-token control: the answer string predicted as a class from the story's
              bag of words (it can only emit answers seen in training)
"""
import json, math, os, random, sys, time
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mathstories import parse_num  # noqa: E402

BASE_V1 = os.path.join(ROOT, "ckpt", "day-100k-BC-pen")
BASE_V1_ID = "a6ebad5b481a1346d3e5baf683a9b7336e5d88302908d293012a20098cfbc2c7"
ENGINE = os.path.expanduser("~/chris-source/qlm-engine-track/target/pyrepr")  # qlm main bab53ad


# ------------------------------------------------------------------ base
class Base:
    """Read-only view of a frozen base: vocabulary and input embeddings (`ein`) only."""

    def __init__(self, path=BASE_V1, expect=BASE_V1_ID):
        sys.path.insert(0, os.path.join(ROOT, "v6"))
        import ckpt  # the pre-training loader; verifies every array's sha256
        man, arrays, vocab = ckpt.load(path, verify=True)  # verifies the id and every array's sha256
        assert man["checkpoint_id"] == expect, man["checkpoint_id"]
        self.id = man["checkpoint_id"]
        self.path = path
        self.idx = {w: i for i, w in enumerate(vocab)}
        ein = arrays["ein"]
        self.E = ein / (np.linalg.norm(ein, axis=1, keepdims=True) + 1e-12)

    def ctx(self, unit):
        """Mean contextual state (engine qlm.BlockModel, 128 = embedding | attention read) of one unit,
        run as its own sentence + END. Words outside the base vocabulary (large numerals) are given
        as the token "3", since numbers are read by the typed reader, not by the base."""
        cache = self.__dict__.setdefault("_ctx", {})
        if unit not in cache:
            if not hasattr(self, "_bm"):
                sys.path.insert(0, ENGINE)
                import qlm
                self._bm = qlm.BlockModel(self.path)
            ids = [self.idx.get(t, self.idx["3"]) for t in unit.split()] + [len(self.idx)]
            st = np.asarray(self._bm.run(ids)["states"])[:-1]
            cache[unit] = st.mean(0)
            self.__dict__.setdefault("_ctxmax", {})[unit] = st.max(0)
        return cache[unit]

    def ctx_meanmax(self, unit, half):
        """mean (+) max over the unit's tokens of one half of the contextual state: 'emb' or 'read'."""
        m = self.ctx(unit); x = self._ctxmax[unit]
        d = m.shape[0] // 2
        sl = slice(0, d) if half == "emb" else slice(d, None)
        return np.concatenate([m[sl], x[sl]])

    def has(self, w):
        return w in self.idx

    def vec(self, w):
        return self.E[self.idx[w]]

    def nearest(self, w, cands):
        """Nearest of `cands` (words in the base vocab) to w by cosine; None if w is not in the base."""
        if w not in self.idx or not cands:
            return None
        key = (w, id(cands), len(cands))
        cache = self.__dict__.setdefault("_nn", {})
        if key not in cache:
            mk = (id(cands), len(cands))
            mats = self.__dict__.setdefault("_mats", {})
            if mk not in mats:
                mats[mk] = (cands, np.stack([self.vec(c) for c in cands]))
            cache[key] = cands[int(np.argmax(mats[mk][1] @ self.vec(w)))]
        return cache[key]


# ------------------------------------------------------------------ problems -> units
def load(path):
    return [json.loads(l) for l in open(path)]


def unit_qs(units):
    """Global quantity mention ids per unit, in textual order (the same reader as the generator)."""
    out, g = [], 0
    for u in units:
        ids = []
        for tok in u.split():
            if parse_num(tok) is not None:
                ids.append(g); g += 1
        out.append(ids)
    return out


def gold_entities(problems):
    ents = set()
    for p in problems:
        for d, op, args in p["program"]:
            if d not in ("ANS", "_h"):
                ents.add(d)
    return ents


def abstract(unit, qids, is_ent):
    """Abstracted tokens, entity slot map (name -> E1..), quantity slot map (global id -> Q1..)."""
    toks, emap, qmap, qi = [], {}, {}, 0
    for tok in unit.split():
        if parse_num(tok) is not None:
            qmap[qids[qi]] = f"Q{qi + 1}"; qi += 1
            toks.append("<Q>")
        elif is_ent(tok):
            if tok not in emap:
                emap[tok] = f"E{len(emap) + 1}"
            toks.append(emap[tok])
        else:
            toks.append(tok)
    return toks, emap, qmap


def gold_frames(p, is_ent):
    """Per-unit gold frame (as a canonical string) and its abstraction, from the program."""
    qids = unit_qs(p["units"])
    steps = defaultdict(list)
    for (d, op, args), u in zip(p["program"], p["step_unit"]):
        steps[u].append((d, op, args))
    out = []
    for u, text in enumerate(p["units"]):
        toks, emap, qmap = abstract(text, qids[u], is_ent)
        fr = []
        for d, op, args in steps.get(u, []):
            def s(x):
                t, v = x
                if t == "q":
                    return qmap.get(v, "Q?")
                if t == "k":
                    return f"K{v}"
                return emap.get(v, v if v in ("_h",) else "E?")
            dd = d if d in ("ANS", "_h") else emap.get(d, "E?")
            fr.append([dd, op, [s(a) for a in args]])
        out.append((toks, emap, qmap, json.dumps(fr)))
    return out


def execute(frames_bound):
    """frames_bound: per unit, (frame list, emap, qmap, qvals). Returns (answer or None, envs, error)."""
    env, envs = {}, []
    try:
        for fr, emap, qmap, qvals in frames_bound:
            inv_e = {v: k for k, v in emap.items()}
            inv_q = {v: k for k, v in qmap.items()}

            def val(x):
                if x.startswith("Q"):
                    return Fraction(qvals[inv_q[x]])
                if x.startswith("K"):
                    return Fraction(int(x[1:]))
                if x == "_h":
                    return env["_h"]
                return env[inv_e[x]]
            for d, op, args in fr:
                xs = [val(a) for a in args]
                r = {"copy": lambda: xs[0], "add": lambda: xs[0] + xs[1], "sub": lambda: xs[0] - xs[1],
                     "mul": lambda: xs[0] * xs[1], "div": lambda: xs[0] / xs[1]}[op]()
                key = d if d in ("ANS", "_h") else inv_e[d]
                env[key] = r
            envs.append({k: v for k, v in env.items() if k not in ("_h",)})
    except (KeyError, ZeroDivisionError, IndexError) as e:
        return None, envs, type(e).__name__
    return env.get("ANS"), envs, None


# ------------------------------------------------------------------ features and classifiers
def feats(toks):
    f = Counter(toks)
    f.update(f"{a}|{b}" for a, b in zip(["^"] + toks, toks + ["$"]))
    return f


class NB:
    def __init__(self, alpha=0.5):
        self.alpha = alpha

    def fit(self, X, y):
        self.cls = Counter(y)
        self.fc = defaultdict(Counter)
        self.tot = Counter()
        for f, c in zip(X, y):
            self.fc[c].update(f); self.tot[c] += sum(f.values())
        self.vocab = set(k for c in self.fc for k in self.fc[c])
        return self

    def predict(self, f):
        best, bs = None, -1e300
        V = len(self.vocab) + 1
        n = sum(self.cls.values())
        for c, k in self.cls.items():
            s = math.log(k / n)
            for t, m in f.items():
                if t in self.vocab:
                    s += m * math.log((self.fc[c][t] + self.alpha) / (self.tot[c] + self.alpha * V))
            if s > bs:
                best, bs = c, s
        return best


class LR:
    def __init__(self, base=None, C=10.0, ctx=None, bag=True):
        self.base, self.C, self.ctx, self.bag = base, C, ctx, bag

    def _x(self, toks_list, fit=False):
        from scipy.sparse import csr_matrix, hstack
        rows, cols, vals = [], [], []
        for i, toks in enumerate(toks_list):
            if not self.bag:  # slot pattern only: the order of E/Q slots, no words
                toks = [t for t in toks if t == "<Q>" or (t[0] == "E" and t[1:].isdigit())]
            for t, m in feats(toks).items():
                j = self.fidx.get(t)
                if j is None and fit:
                    j = self.fidx[t] = len(self.fidx)
                if j is not None:
                    rows.append(i); cols.append(j); vals.append(m)
        X = csr_matrix((vals, (rows, cols)), shape=(len(toks_list), max(1, len(self.fidx))))
        if self.base is not None:
            E = np.zeros((len(toks_list), self.base.E.shape[1]))
            for i, toks in enumerate(toks_list):
                vs = [self.base.vec(t) for t in toks if self.base.has(t)]
                if vs:
                    E[i] = np.mean(vs, axis=0)
            X = hstack([X, csr_matrix(E)]).tocsr()
        if self.ctx is not None:
            if self.ctx in ("readmax", "embmax"):
                C = np.stack([self.base.ctx_meanmax(u, self.ctx[:-3]) for u in self._units])
                return hstack([X, csr_matrix(C)]).tocsr()
            C = np.stack([self.base.ctx(u) for u in self._units])
            if self.ctx == "read":  # the attention-read half only (states are embedding | read)
                C = C[:, C.shape[1] // 2:]
            X = hstack([X, csr_matrix(C)]).tocsr()
        return X

    def fit(self, toks_list, y, units=None):
        from sklearn.linear_model import LogisticRegression
        self._units = units
        self.fidx = {}
        X = self._x(toks_list, fit=True)
        self.const = y[0] if len(set(y)) == 1 else None
        if self.const is None:
            self.m = LogisticRegression(C=self.C, max_iter=3000).fit(X, y)
        return self

    def predict_many(self, toks_list, units=None):
        self._units = units
        if self.const is not None:
            return [self.const] * len(toks_list)
        X = self._x(toks_list)
        X = X[:, : self.m.coef_.shape[1]] if X.shape[1] > self.m.coef_.shape[1] else X
        return list(self.m.predict(X))


# ------------------------------------------------------------------ an arm, end to end
class Arm:
    def __init__(self, kind, base=None):
        self.kind, self.base = kind, base

    def fit(self, problems):
        t0 = time.process_time()
        self.ents = gold_entities(problems)
        seen_tokens = Counter(t for p in problems for u in p["units"] for t in u.split())
        self.seen = set(seen_tokens)
        self.ent_cands = sorted(w for w in self.ents if self.base and self.base.has(w))
        self.non_cands = sorted(w for w in self.seen - self.ents
                                if self.base and self.base.has(w) and parse_num(w) is None)
        if self.kind == "tok":
            self.tok = NB(alpha=0.1).fit([Counter(t for u in p["units"] for t in u.split()) for p in problems],
                                         [p["answer"] for p in problems])
        else:
            X, y, U = [], [], []
            for p in problems:
                for (toks, _, _, fr), u in zip(gold_frames(p, self.is_ent_train), p["units"]):
                    X.append(toks); y.append(fr); U.append(u)
            self.train_frames = set(y)
            self.wcands = sorted(w for w in set(t for x in X for t in x)
                                 if self.base and self.base.has(w))
            if self.kind in ("lr+ctx", "ctx", "read", "readmax", "embmax"):
                part = {"read": "read", "readmax": "readmax", "embmax": "embmax"}.get(self.kind, "all")
                self.clf = LR(base=self.base, ctx=part, bag=self.kind == "lr+ctx").fit(X, y, units=U)
            elif self.kind == "emb":  # control: mean INPUT embedding + slot pattern, no words, no context
                self.clf = LR(base=self.base, bag=False).fit(X, y)
            elif self.kind == "slots":  # control for emb: the E/Q slot pattern alone (no words, no base)
                self.clf = LR(base=None, bag=False).fit(X, y)
            elif self.kind.startswith("nb"):
                self.clf = NB().fit([feats(x) for x in X], y)
            elif self.kind.startswith("lr"):
                self.clf = LR(base=self.base if self.kind == "lr+base" else None).fit(X, y)
            elif self.kind in ("lr+ctx", "ctx"):
                pass
        self.fit_cpu = time.process_time() - t0
        return self

    def is_ent_train(self, tok):
        return tok in self.ents

    def is_ent(self, tok):
        if tok in self.ents:
            return True
        if tok in self.seen or self.base is None or not (self.kind.endswith("base") or self.kind in ("lr+ctx", "ctx", "read", "emb", "slots", "readmax", "embmax")):
            return False
        # unseen token: nearest seen base word, entity or not
        e = self.base.nearest(tok, self.ent_cands)
        n = self.base.nearest(tok, self.non_cands)
        if e is None:
            return False
        return float(self.base.vec(tok) @ self.base.vec(e)) > float(self.base.vec(tok) @ self.base.vec(n))

    def map_unseen(self, toks):
        if not self.kind.endswith("base"):
            return toks
        out = []
        for t in toks:
            if t in self.seen or t.startswith("E") and t[1:].isdigit() or t == "<Q>":
                out.append(t)
            else:
                nn = self.base.nearest(t, self.wcands)
                out.append(nn if nn is not None else t)
        return out

    def solve(self, p):
        """Returns dict: answer, per-unit predicted frames, envs, error."""
        if self.kind == "tok":
            a = self.tok.predict(Counter(t for u in p["units"] for t in u.split()))
            return dict(answer=a, frames=None, error=None)
        qids = unit_qs(p["units"])
        qvals = {}
        g = 0
        for u in p["units"]:
            for tok in u.split():
                v = parse_num(tok)
                if v is not None:
                    qvals[g] = v; g += 1
        bound, preds = [], []
        abstr = [abstract(u, qids[i], self.is_ent) for i, u in enumerate(p["units"])]
        if self.kind == "oracle":
            gold = gold_frames(p, lambda t: t in gold_entities([p]))
            preds = [g[3] for g in gold]
            abstr = [(g[0], g[1], g[2]) for g in gold]
        elif self.kind.startswith("nb"):
            preds = [self.clf.predict(feats(self.map_unseen(t))) for t, _, _ in abstr]
        elif "ctx" in self.kind or self.kind in ("read", "readmax", "embmax"):
            preds = self.clf.predict_many([t for t, _, _ in abstr], units=p["units"])
        else:
            preds = self.clf.predict_many([self.map_unseen(t) for t, _, _ in abstr])
        for (toks, emap, qmap), fr in zip(abstr, preds):
            bound.append((json.loads(fr), emap, qmap, qvals))
        ans, envs, err = execute(bound)
        return dict(answer=None if ans is None else str(ans), frames=preds, envs=envs, error=err,
                    ents=[sorted(e) for _, e, _ in abstr])


# ------------------------------------------------------------------ factored events (MID-SEMANTIC/BIND-001)
OPN = {"add": "+", "sub": "-", "mul": "x"}
NPO = {v: k for k, v in OPN.items()}


def factorise(fr):
    """Gold frame (json) -> factors {type, dir, src}. Inverse of `compile_factors` on every frame seen."""
    f = json.loads(fr)
    if not f:
        return dict(type="none")
    if f[0][0] == "ANS":
        d, op, a = f[0]
        return dict(type={"copy": "ask_have", "add": "ask_total", "sub": "ask_diff", "div": "ask_share"}[op])
    if len(f) == 3:
        return dict(type="half", src=f[0][2][0])
    if len(f) == 2:
        return dict(type="transfer", src=f[0][0])
    d, op, a = f[0]
    if op == "copy":
        return dict(type="set")
    if op == "mul" and a[0].startswith("Q"):
        return dict(type="groups")
    if a[0] == d:
        return dict(type="change", dir=OPN[op])
    return dict(type="compare", dir=OPN[op])


def compile_factors(fac, has_q):
    t = fac["type"]
    amt = "Q1" if has_q else "K2"
    if t == "none":
        return []
    if t == "set":
        return [["E1", "copy", ["Q1"]]]
    if t == "groups":
        return [["E1", "mul", ["Q1", "Q2"]]]
    if t in ("change", "compare"):
        ref = "E1" if t == "change" else "E2"
        return [["E1", NPO[fac["dir"]], [ref, amt]]]
    s = fac.get("src", "E1"); o = "E2" if s == "E1" else "E1"
    if t == "transfer":
        return [[s, "sub", [s, "Q1"]], [o, "add", [o, "Q1"]]]
    if t == "half":
        return [["_h", "div", [s, "K2"]], [s, "sub", [s, "_h"]], [o, "add", [o, "_h"]]]
    return [{"ask_have": ["ANS", "copy", ["E1"]], "ask_total": ["ANS", "add", ["E1", "E2"]],
             "ask_diff": ["ANS", "sub", ["E1", "E2"]], "ask_share": ["ANS", "div", ["E1", "Q1"]]}[t]]


class FacArm(Arm):
    """Factored event learner: one classifier per factor (type; direction for change/compare; source
    for transfer/half), each over the same features as the frame arm it mirrors ("fac-emb" = emb
    features, "fac-lr" = word features), compiled to an executable frame."""

    def fit(self, problems):
        t0 = time.process_time()
        self.ents = gold_entities(problems)
        self.seen = set(t for p in problems for u in p["units"] for t in u.split())
        self.ent_cands = sorted(w for w in self.ents if self.base and self.base.has(w))
        self.non_cands = sorted(w for w in self.seen - self.ents if self.base and self.base.has(w) and parse_num(w) is None)
        X, F = [], []
        for p in problems:
            for toks, _, _, fr in gold_frames(p, self.is_ent_train):
                X.append(toks); F.append(factorise(fr))
        mk = lambda: LR(base=self.base, bag=False) if self.kind == "fac-emb" else LR(base=None)
        self.heads = {}
        for name, keep in (("type", lambda f: True), ("dir", lambda f: "dir" in f), ("src", lambda f: "src" in f)):
            idx = [i for i, f in enumerate(F) if keep(f)]
            if idx:
                self.heads[name] = mk().fit([X[i] for i in idx], [F[i][name] for i in idx])
        self.train_frames = set(json.dumps(compile_factors(f, True)) for f in F)
        self.fit_cpu = time.process_time() - t0
        return self

    def is_ent(self, tok):
        if tok in self.ents:
            return True
        if tok in self.seen or self.base is None or self.kind == "fac-lr":  # match the mirrored arm (lr)
            return False
        e = self.base.nearest(tok, self.ent_cands); n = self.base.nearest(tok, self.non_cands)
        return e is not None and float(self.base.vec(tok) @ self.base.vec(e)) > float(self.base.vec(tok) @ self.base.vec(n))

    def solve(self, p):
        qids = unit_qs(p["units"])
        qvals, g = {}, 0
        for u in p["units"]:
            for tok in u.split():
                v = parse_num(tok)
                if v is not None:
                    qvals[g] = v; g += 1
        abstr = [abstract(u, qids[i], self.is_ent) for i, u in enumerate(p["units"])]
        toks = [t for t, _, _ in abstr]
        typ = self.heads["type"].predict_many(toks)
        dirs = self.heads["dir"].predict_many(toks) if "dir" in self.heads else ["+"] * len(toks)
        srcs = self.heads["src"].predict_many(toks) if "src" in self.heads else ["E1"] * len(toks)
        facs, frames, bound = [], [], []
        for (tk, emap, qmap), t, d, s in zip(abstr, typ, dirs, srcs):
            fac = dict(type=t)
            if t in ("change", "compare"):
                fac["dir"] = d
            if t in ("transfer", "half"):
                fac["src"] = s
            fr = compile_factors(fac, "<Q>" in tk)
            facs.append(fac); frames.append(json.dumps(fr)); bound.append((fr, emap, qmap, qvals))
        ans, envs, err = execute(bound)
        return dict(answer=None if ans is None else str(ans), frames=frames, envs=envs, error=err,
                    ents=[sorted(e) for _, e, _ in abstr], factors=facs)


# ------------------------------------------------------------------ state-checked decoding (session 001, 21:53Z)
def frame_valid(fr, emap, qmap, defined, mode="both"):
    """A frame type-checks if every slot it names is bound in this sentence and every variable it
    reads is already defined in the story state. No knowledge beyond the executor's own rules.
    mode (ablation, session 003): "both"; "slot" = sentence binding only (no story state);
    "def" = story-state definedness only (slots the sentence lacks are not rejected)."""
    es, qs = set(emap.values()), set(qmap.values())
    slot, dfn = mode in ("both", "slot"), mode in ("both", "def")
    local = set()
    for d, op, args in fr:
        for a in args:
            if a.startswith("Q") and a not in qs:
                if slot:
                    return False
            if a.startswith("E"):
                if a not in es:
                    if slot:
                        return False
                    continue
                if dfn and [k for k, v in emap.items() if v == a][0] not in defined:
                    return False
            if a == "_h" and "_h" not in local:
                return False
        if d.startswith("E") and d not in es and slot:
            return False
        local.add(d)
    return True


class CheckedArm(Arm):
    """`emb+chk` / `lr+chk`: the frame classifier of `emb` / `lr`, decoded by taking the most probable
    training frame that type-checks against the sentence's slots and the state so far."""

    def __init__(self, kind, base=None):
        base_kind, _, mode = kind.partition("+chk")
        super().__init__(base_kind, base)
        self.label, self.mode = kind, mode or "both"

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
        toks = [self.map_unseen(t) for t, _, _ in abstr]
        if clf.const is not None:
            ranked = [[clf.const]] * len(toks)
        else:
            P = clf.m.predict_proba(clf._x(toks)[:, : clf.m.coef_.shape[1]])
            ranked = [list(clf.m.classes_[np.argsort(-row)]) for row in P]
        defined, frames, bound, fallback = set(), [], [], 0
        for (tk, emap, qmap), cands in zip(abstr, ranked):
            choice = next((c for c in cands if frame_valid(json.loads(c), emap, qmap, defined, self.mode)), None)
            if choice is None:
                choice = cands[0]; fallback += 1
            fr = json.loads(choice)
            inv = {v: k for k, v in emap.items()}
            for d, _, _ in fr:
                if d.startswith("E") and d in inv:
                    defined.add(inv[d])
            frames.append(choice); bound.append((fr, emap, qmap, qvals))
        ans, envs, err = execute(bound)
        return dict(answer=None if ans is None else str(ans), frames=frames, envs=envs, error=err,
                    ents=[sorted(e) for _, e, _ in abstr], fallback=fallback)
