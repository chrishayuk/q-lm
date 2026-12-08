"""MID-SEM-001 (exploratory): semantic operations acquired from examples, composed over explicit state, and merged as documents.
Protocol: docs/mid/sem-001-protocol.md. Prototype only (Python reference); the effect terms are in the term space of qlm-synth's term stage.

An operation = EFFECT (straight-line ADD/SUB terms over role counts and the sentence's number, found by exact enumeration from state
transitions; role assignment latent) + BINDING (softmax addressing over token positions per role, log-linear) + RECOGNITION (log-linear,
log-odds against a shared background class). REFERENCE = softmax addressing over the people mentioned so far for a referring token.
Learning: enumeration, and penalised maximum likelihood of single log-linear layers (L-BFGS); the base is frozen and never differentiated
through. No hidden layer, no word list, no rule of word order, verb, pronoun or gender. The teacher (sem_teacher.EFFECT) is used only to
generate transitions and to score.
    python3 mid/sem001.py dev OUT.json            # development: curves, arms, spliced stories
    python3 mid/sem001.py eval OUT.json ARM LAM   # set S, once
"""
import hashlib, itertools, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "v6"))
import numpy as np
from scipy.optimize import minimize
import sem_teacher as T
import ckpt, qlm_build as QB  # the engine build: QLM_PKG (default) or QLM_REPR (v6/qlm_build.py)

BASE, NUMBER, SEM = "ckpt/ctx100k-H1@3+K4@3", "three", "data/mid/sem"
L1 = "lucy tom mia ben sam anna max lily tim sue jack emma leo amy bob kim dan zoe joe mary".split()
L2 = "john sara nick ella fred paul jane lisa ann pete kate jim meg ted jill sally billy molly jenny sarah peter alice david".split()
PACKS = dict(A=["own", "gain", "lose", "q_count"], B=["transfer", "more", "fewer", "q_diff"], C=["some", "total", "q_total"])
ARMS = {"words": ("words",), "emb": ("emb",), "ctx": ("ctx",), "emb+words": ("emb", "words"), "ctx+emb+words": ("ctx", "emb", "words"), "shuf+words": ("shuf", "words")}
ABSENT = "absent"


class Base:
    def __init__(self, path=BASE):
        _, arr, self.vocab = ckpt.load(path)
        self.m, self.ix, self.ein, self.memo = QB.block.BlockModel(path), {w: i for i, w in enumerate(self.vocab)}, arr["ein"], {}
        self.perm = list(range(len(self.vocab)))
        random.Random(1).shuffle(self.perm)

    def ids(self, toks):
        return [self.ix[NUMBER if t.isdigit() else t] for t in toks]

    def emb(self, toks, shuffle=False):
        e = self.ein[[self.perm[i] for i in self.ids(toks)] if shuffle else self.ids(toks)]
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)

    def ctx(self, toks):
        k = tuple(toks)
        if k not in self.memo:
            ids = self.ids(toks)
            x = np.asarray(self.m.run(ids + [ids[0]])["states"])[1:len(ids) + 1]
            self.memo[k] = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
        return self.memo[k]


# ---------------------------------------------------------------- features
def word(t):
    return "N" if t.isdigit() else t


def pos_feats(toks, kinds, base):
    """One (sparse dict, dense vector) per token position."""
    n, num = len(toks), next((i for i, t in enumerate(toks) if t.isdigit()), None)
    e = base.emb(toks, "shuf" in kinds) if ("emb" in kinds or "shuf" in kinds) else None
    c = base.ctx(toks) if "ctx" in kinds else None
    out = []
    for i in range(n):
        s = {"bias": 1.0, f"pos:{min(i, 7)}": 1.0, f"end:{min(n - 1 - i, 7)}": 1.0}
        if num is not None:
            s["before-number" if i < num else "after-number"] = 1.0
        if "words" in kinds:
            s["t:" + word(toks[i])] = 1.0
            for o in (-2, -1, 1, 2):
                s[f"{o}:" + (word(toks[i + o]) if 0 <= i + o < n else "#")] = 1.0
        d = []
        if e is not None:
            z = np.zeros(e.shape[1])
            d += [e[i], e[i - 1] if i else z, e[i + 1] if i + 1 < n else z]
        if c is not None:
            d += [c[i], c[i - 1] if i else np.zeros(c.shape[1])]
        out.append((s, np.concatenate(d) if d else np.zeros(0)))
    return out


def sent_feats(toks, kinds, base):
    s = {"bias": 1.0, "has-number": float(any(t.isdigit() for t in toks)), f"len:{min(len(toks) // 3, 5)}": 1.0}
    if "words" in kinds:
        for t in toks:
            s["w:" + word(t)] = 1.0
    d = []
    if "emb" in kinds or "shuf" in kinds:
        d.append(base.emb(toks, "shuf" in kinds).mean(0) * 3)
    if "ctx" in kinds:
        c = base.ctx(toks)
        d += [c[-1], c.mean(0) * 3]
    return s, np.concatenate(d) if d else np.zeros(0)


def ref_feats(pron, lex, cands, toks, kinds, base):
    """One row per candidate person (most recent first): rank, whether named in this sentence, and the pronoun-specific view of the name."""
    out = []
    for k, name in enumerate(cands):
        s = {f"rank:{min(k, 3)}": 1.0, "in-sentence": float(name in toks), f"pr:{pron}|rank:{min(k, 3)}": 1.0}
        if "words" in kinds and not ({"emb", "shuf", "ctx"} & set(kinds)):   # name identity only when no representation of the name is read (development, refdev)
            s[f"pr:{pron}|{name}"] = 1.0
        d = np.zeros(0)
        if "emb" in kinds or "shuf" in kinds or "ctx" in kinds:
            e = base.emb([name], "shuf" in kinds)[0]
            d = np.zeros(len(lex) * len(e))
            if pron in lex:
                j = lex.index(pron)
                d[j * len(e):(j + 1) * len(e)] = e
        out.append((s, d))
    return out


def matrix(feats, cols, grow=False):
    if grow:
        for s, _ in feats:
            for k in s:
                cols.setdefault(k, len(cols))
    M = np.zeros((len(feats), len(cols) + len(feats[0][1])))
    for r, (s, d) in enumerate(feats):
        for k, v in s.items():
            if k in cols:
                M[r, cols[k]] = v
        M[r, len(cols):] = d
    return M


# ---------------------------------------------------------------- log-linear fits
def fit_groups(Xs, ys, lam):
    """Softmax over the rows of each group; maximise the log probability of the target row, less lam |w|^2."""
    X, sizes = np.vstack(Xs), [len(x) for x in Xs]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    gid, tgt = np.repeat(np.arange(len(Xs)), sizes), starts + np.array(ys)

    def f(w):
        s = X @ w
        m = np.maximum.reduceat(s, starts)
        e = np.exp(s - m[gid])
        z = np.add.reduceat(e, starts)
        p = e / z[gid]
        p[tgt] -= 1
        return (np.log(z) + m - s[tgt]).sum() + lam * w @ w, X.T @ p + 2 * lam * w
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=400)).x


def fit_classes(X, y, C, lam):
    Y = np.eye(C)[y]

    def f(w):
        W = w.reshape(C, -1)
        s = X @ W.T
        s -= s.max(1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(1, keepdims=True)
        return -(np.log(p[np.arange(len(y)), y] + 1e-300)).sum() + lam * w @ w, ((p - Y).T @ X).ravel() + 2 * lam * w
    return minimize(f, np.zeros(C * X.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=400)).x.reshape(C, -1)


# ---------------------------------------------------------------- effects: exact enumeration of straight-line terms
def all_terms():
    L = ["n", "x", "y"]
    t1 = [(o, a, b) for o in ("ADD", "SUB") for a in L for b in L]
    t2 = [(o, a, b) for o in ("ADD", "SUB") for t in t1 for a, b in ((t, l) for l in L)] + [(o, l, t) for o in ("ADD", "SUB") for t in t1 for l in L]
    return [(0, t) for t in L] + [(1, t) for t in t1] + [(2, t) for t in t2]


TERMS = all_terms()


def ev(t, env):
    if isinstance(t, str):
        v = env[t]
        if not isinstance(v, int):
            raise KeyError(t)
        return v
    a, b = ev(t[1], env), ev(t[2], env)
    return a + b if t[0] == "ADD" else a - b


def run_term(t, env):
    try:
        return ev(t, env)
    except KeyError:
        return None


def people(ex):
    keys = set(ex["before"]) | set(ex.get("after", {}))
    out = []
    for t in ex["toks"]:
        if t in keys and t not in out:
            out.append(t)
    return out


def acquire_effect(exs):
    """The smallest hypothesis (a term or KEEP or UNKNOWN per role; or one answer term) consistent with every example under some assignment
    of the sentence's people to roles. Returns (effect, [roles' names per example])."""
    ar = max(set(len(people(e)) for e in exs), key=[len(people(e)) for e in exs].count)
    exs = [e for e in exs if len(people(e)) == ar]
    orients = [(0, 1), (1, 0)][:ar] if ar == 2 else [(0,)]
    query = "answer" in exs[0]

    def env(e, o):
        p = [people(e)[i] for i in o]
        g = lambda name: e["before"].get(name) if isinstance(e["before"].get(name), int) else None
        return dict(n=e["n"], x=g(p[0]), y=g(p[1]) if ar == 2 else None), p
    if query:
        for size, t in TERMS:
            fit = [[run_term(t, env(e, o)[0]) == e["answer"] for o in orients] for e in exs]
            if all(any(f) for f in fit):
                return dict(kind="query", arity=ar, terms=[t]), [env(e, orients[f.index(True)])[1] for e, f in zip(exs, fit)], len(exs)
        return None, None, 0
    H = [(0, "KEEP"), (0, "UNKNOWN")] + TERMS

    def ok(h, e, o, r):
        ev_, p = env(e, o)
        name = p[r]
        bef, aft = e["before"].get(name, ABSENT), e["after"].get(name, ABSENT)
        if h == "KEEP":
            return bef == aft
        if h == "UNKNOWN":
            return aft is None and bef is not None
        v = run_term(h, ev_)
        return v is not None and aft == v and not isinstance(aft, bool)
    fit = {(hi, r): np.array([[ok(h, e, o, r) for o in orients] for e in exs]) for hi, (_, h) in enumerate(H) for r in range(ar)}
    best = None
    for combo in sorted(itertools.product(range(len(H)), repeat=ar), key=lambda c: (sum(H[i][0] for i in c), c)):
        if all(H[i][1] == "KEEP" for i in combo):
            continue
        m = np.logical_and.reduce([fit[i, r] for r, i in enumerate(combo)])
        if m.any(1).all():
            best = (combo, m)
            break
    if best is None:
        return None, None, 0
    combo, m = best
    return dict(kind="update", arity=ar, terms=[H[i][1] for i in combo]), [env(e, orients[int(np.argmax(row))])[1] for e, row in zip(exs, m)], len(exs)


def apply_effect(eff, state, names, n):
    """New state, or the answer; None when undefined on this state (a count it reads is unknown, or a count would be negative)."""
    g = lambda name: state.get(name) if isinstance(state.get(name), int) else None
    env = dict(n=n, x=g(names[0]), y=g(names[1]) if len(names) > 1 else None)
    if eff["kind"] == "query":
        v = run_term(tuple_(eff["terms"][0]), env)
        return v if v is not None and v >= 0 else None
    new = dict(state)
    for name, h in zip(names, eff["terms"]):
        if h == "KEEP":
            continue
        if h == "UNKNOWN":
            new[name] = None
            continue
        v = run_term(tuple_(h), env)
        if v is None or v < 0:
            return None
        new[name] = v
    return new


def tuple_(t):
    return t if isinstance(t, str) else (t[0], tuple_(t[1]), tuple_(t[2]))


# ---------------------------------------------------------------- data
def load_pack(p):
    items = [json.loads(l) for l in open(f"{SEM}/pack{p}/items.jsonl")]
    by = {}
    for x in items:
        by.setdefault(x["op"], []).append(x)
    return by


def transition(x, r, names=L1):
    """A training example for the sentence: the teacher draws counts and bystanders and applies the operation. The learner gets the
    sentence, the states (or the answer) and the number: never the role annotations."""
    t, op = x["text"].split(), x["op"]
    a, b = (t[x["a"]] if x.get("a") is not None else None), (t[x["b"]] if x.get("b") is not None else None)
    n = int(t[x["n"]]) if x.get("n") is not None else None
    before = {}
    if op in ("gain", "q_count"):
        before[a] = r.randint(0, 40)
    if op == "lose":
        before[a] = n + r.randint(0, 30)
    if op == "transfer":
        before[a], before[b] = n + r.randint(0, 30), r.randint(0, 40)
    if op in ("more", "fewer", "total"):
        before[a] = (n + r.randint(0, 30)) if op == "fewer" else r.randint(0, n) if op == "total" else r.randint(0, 40)
        if r.random() < .5:
            before[b] = None
    if op in ("q_total", "q_diff"):
        before[b] = r.randint(0, 40)
        before[a] = before[b] + r.randint(1, 30) if op == "q_diff" else r.randint(0, 40)
    for name in r.sample([m for m in names if m not in t], r.randint(0, 2)):
        before[name] = r.choice([None] + [r.randint(0, 40)] * 5)
    out = T.apply(before, op, a, b, n)
    ex = dict(toks=t, n=n, before=before, op=op)
    ex.update(answer=out) if op.startswith("q_") else ex.update(after=out)
    return ex


def background(base, k=400):
    out = []
    for line in open("../q-lm/data/ts/dev.txt" if not os.path.exists("data/ts/dev.txt") else "data/ts/dev.txt"):
        t = line.split()
        if 3 <= len(t) <= 16 and all(w in base.ix for w in t) and "<unk>" not in t:
            out.append(t)
        if len(out) == 4000:
            break
    random.Random(7).shuffle(out)
    return out[:k]


# ---------------------------------------------------------------- a learner and its document
def learn(ops_items, ref_items, bg, kinds, lam, base, seed, n, name):
    """One learner: its operations' examples (n per operation), optional reference examples, the background. Returns a JSON-able document."""
    r = random.Random(f"sem001:{name}:{seed}")
    doc = dict(learner=name, kinds=list(kinds), lam=lam, n=n, seed=seed, ops={}, provenance="acquired from examples (MID-SEM-001); effects by enumeration, weights by penalised likelihood")
    S, y, classes = [], [], sorted(ops_items)
    pcols, feats = {}, {}
    for op in classes:
        pool = ops_items[op][:50]
        exs = [transition(x, r) for x in r.sample(pool, min(n, len(pool)))]
        eff, roles, used = acquire_effect(exs)
        doc["ops"][op] = dict(effect=eff, examples=len(exs), fitted=used)
        for e in exs:
            S.append(sent_feats(e["toks"], kinds, base))
            y.append(classes.index(op))
        if eff is None:
            continue
        exs = [e for e in exs if len(people(e)) == eff["arity"]]
        feats[op] = [(pos_feats(e["toks"], kinds, base), [e["toks"].index(p) for p in rl]) for e, rl in zip(exs, roles)]
        for f, _ in feats[op]:
            matrix(f, pcols, True)
    for op, fs in feats.items():
        doc["ops"][op]["bind"] = [fit_groups([matrix(f, pcols) for f, _ in fs], [pos[k] for _, pos in fs], lam).tolist() for k in range(doc["ops"][op]["effect"]["arity"])]
    for t in bg:
        S.append(sent_feats(t, kinds, base))
        y.append(len(classes))
    scols = {}
    X = matrix(S, scols, True)
    doc.update(classes=classes, pcols=pcols, scols=scols, recog=fit_classes(X, np.array(y), len(classes) + 1, lam).tolist())
    if ref_items:
        lex = sorted({x["text"].split()[int(i)] for x in ref_items for i in x["ref"]})
        groups, ys, rcols = [], [], {}
        for x in ref_items:
            t = x["text"].split()
            cands = x["prior"][::-1]
            for i, who in x["ref"].items():
                f = ref_feats(t[int(i)], lex, cands, t, kinds, base)
                matrix(f, rcols, True)
                groups.append(f)
                ys.append(cands.index(who))
        doc["ref"] = dict(lexicon=lex, cols=rcols, w=fit_groups([matrix(f, rcols) for f in groups], ys, lam).tolist(), examples=len(ref_items))
    doc["id"] = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
    return doc


class System:
    """Documents put together unchanged. Each operation is scored by ITS learner's log-odds against the background."""

    def __init__(self, docs, base, veto=True, use_ref=True, swap=True):
        self.docs, self.base, self.veto, self.swap = docs, base, veto, swap
        self.ref = next((d for d in docs if "ref" in d), None) if use_ref else None

    def scores(self, toks):
        out = []
        for d in self.docs:
            s = np.array(d["recog"]) @ matrix([sent_feats(toks, d["kinds"], self.base)], d["scols"])[0]
            out += [(float(s[i] - s[-1]), op, d) for i, op in enumerate(d["classes"]) if d["ops"][op]["effect"]]
        return sorted(out, key=lambda z: -z[0])

    def bind(self, d, op, toks):
        P = matrix(pos_feats(toks, d["kinds"], self.base), d["pcols"])
        sc = [P @ np.array(w) for w in d["ops"][op]["bind"]]
        if len(sc) == 1:
            return [int(np.argmax(sc[0]))]
        j = sc[0][:, None] + sc[1][None, :]
        np.fill_diagonal(j, -np.inf)
        return [int(v) for v in np.unravel_index(np.argmax(j), j.shape)]

    def resolve(self, tok, toks, register, taken):
        if self.ref is None or tok not in self.ref["ref"]["lexicon"]:
            return tok
        cands = [p for p in register[::-1] if p not in taken]
        if not cands:
            return tok
        R = self.ref["ref"]
        s = matrix(ref_feats(tok, R["lexicon"], cands, toks, self.ref["kinds"], self.base), R["cols"]) @ np.array(R["w"])
        return cands[int(np.argmax(s))]

    def sentence(self, toks, state, register):
        """(operation or 'none', names, new state or answer). With the definedness check, a two-role operation whose best assignment of
        positions to roles is undefined on the state is tried with the two positions exchanged before the next operation is considered."""
        nums = [int(t) for t in toks if t.isdigit()]
        n = nums[0] if nums else None
        lex = self.ref["ref"]["lexicon"] if self.ref else []
        for lo, op, d in self.scores(toks):
            if lo < 0:
                break
            pos = self.bind(d, op, toks)
            first = None
            for order in ([pos, pos[::-1]] if len(pos) == 2 and self.veto and self.swap else [pos]):
                named = [toks[i] for i in order if toks[i] not in lex]
                names = []
                for i in order:
                    names.append(self.resolve(toks[i], toks, register, names + named))
                out = apply_effect(d["ops"][op]["effect"], state, names, n) if len(set(names)) == len(names) else None
                if out is not None:
                    return op, names, out
                first = first or names
            if not self.veto:
                return op, first, None
        return "none", [], None

    def outcomes(self, toks, state, register):
        """Every DISTINCT defined outcome among the operations above the background and both role assignments (diagnostic: how often
        definedness leaves more than one executable reading)."""
        nums = [int(t) for t in toks if t.isdigit()]
        lex, outs = (self.ref["ref"]["lexicon"] if self.ref else []), []
        for lo, op, d in self.scores(toks):
            if lo < 0:
                break
            pos = self.bind(d, op, toks)
            for order in ([pos, pos[::-1]] if len(pos) == 2 else [pos]):
                named, names = [toks[i] for i in order if toks[i] not in lex], []
                for i in order:
                    names.append(self.resolve(toks[i], toks, register, names + named))
                out = apply_effect(d["ops"][op]["effect"], state, names, nums[0] if nums else None) if len(set(names)) == len(names) else None
                if out is not None and out not in outs:
                    outs.append(out)
        return outs

    def story(self, toks):
        state, register, ans, trace = {}, [], None, []
        for idx in T.sentences(toks):
            st = [toks[i] for i in idx]
            alts = self.outcomes(st, state, register)
            op, names, out = self.sentence(st, state, register)
            if isinstance(out, dict):
                state = out
            elif out is not None:
                ans = out
            for t in st:                                   # people in order of mention, most recent last
                p = t if t in state else None
                if p:
                    register = [q for q in register if q != p] + [p]
            for p in names:
                if p in state and p not in st:
                    register = [q for q in register if q != p] + [p]
            trace.append((op, dict(state), ans, alts))
        return ans, trace


def gold_trace(x):
    state, out = {}, []
    for g in x["sentences"]:
        r = T.apply(state, g["op"], g.get("a"), g.get("b"), g.get("n"))
        if isinstance(r, dict):
            state = r
        out.append((g["op"], dict(state), None if isinstance(r, dict) else r))
    return out


def score_stories(sysm, stories):
    rows = []
    for x in stories:
        ans, tr = sysm.story(x["text"].split())
        g = gold_trace(x)
        ops = [a[0] == b[0] for a, b in zip(tr, g)]
        states = [a[1] == b[1] for a, b in zip(tr, g)]
        amb = dict(sentences=0, chosen_right=0, right_available=0)
        for k, (tr_k, g_k) in enumerate(zip(tr, g)):          # sentences reached with the right state, where more than one reading executes
            if (k == 0 or states[k - 1]) and len(tr_k[3]) > 1:
                want = g_k[2] if g_k[2] is not None else g_k[1]
                amb["sentences"] += 1
                amb["chosen_right"] += bool(states[k] and (g_k[2] is None or tr_k[2] == g_k[2]))
                amb["right_available"] += want in tr_k[3]
        rows.append(dict(id=x["id"], amb=amb, answer=ans == x["answer"], trace=all(ops) and all(states) and ans == x["answer"], states=all(states), op=float(np.mean(ops)), step=float(np.mean(states)),
                         got=ans, ops=[a[0] for a in tr]))
    return rows


def splice(r, held, names, n_people=None):
    """A development story: held-out sentences in a valid order, the teacher keeping count; names and numbers replaced."""
    while True:
        ppl = r.sample(names, n_people or r.choice([2, 2, 3]))
        state, text, gold = {}, [], []
        for step in range(r.randint(2, 5)):
            known = [p for p in ppl if isinstance(state.get(p), int)]
            new = [p for p in ppl if not isinstance(state.get(p), int)]
            fresh = [p for p in ppl if p not in state]
            opts = []
            if fresh:
                opts += [("own", r.choice(fresh), None)] * 3 + [("some", r.choice(fresh), None)]
            if known:
                opts += [("gain", r.choice(known), None), ("lose", r.choice(known), None)]
                if new:
                    opts += [(o, r.choice(known), r.choice(new)) for o in ("more", "fewer", "total")]
            if len(known) > 1:
                a, b = r.sample(known, 2)
                opts += [("transfer", a, b)] * 2
            if not opts:
                break
            op, a, b = r.choice(opts)
            lim = state[a] if op in ("lose", "transfer", "fewer") else 30
            if lim < 1:
                continue
            n = None if op == "some" else (state[a] + r.randint(0, 20) if op == "total" else r.randint(1, min(lim, 30)))
            if n is not None and not 1 <= n <= 60:
                continue
            state = T.apply(state, op, a, b, n)
            text.append((op, a, b, n))
        known = [p for p in ppl if isinstance(state.get(p), int)]
        qs = [("q_count", r.choice(known), None)] if known else []
        if len(known) > 1:
            a, b = r.sample(known, 2)
            qs += [("q_total", a, b)] + ([("q_diff", a, b)] if state[a] > state[b] else [])
        if not qs or len(text) < 2:
            continue
        text.append(r.choice(qs) + (None,))
        toks = []
        for op, a, b, n in text:
            x = r.choice(held[op])
            t = x["text"].split()
            if any(w in L1 for i, w in enumerate(t) if i not in (x.get("a"), x.get("b"))):
                break
            if x.get("a") is not None:
                t[x["a"]] = a
            if x.get("b") is not None:
                t[x["b"]] = b
            if x.get("n") is not None:
                t[x["n"]] = str(n)
            toks += t
            gold.append(dict(op=op, a=a, b=b, n=n))
        else:
            return dict(id="dev", text=" ".join(toks), sentences=gold, answer=T.apply(state, *text[-1]))


def held_checks(docs, base, packs, r):
    """Development sentences (never trained on): is the right operation top among the documents given, and does binding + effect reproduce the teacher's transition?"""
    sysm, out = System(docs, base), {}
    for p, by in packs.items():
        for op, items in by.items():
            if op == "ref":
                continue
            rec = trans = 0
            for x in items[50:]:
                e = transition(x, r)
                sc = sysm.scores(e["toks"])
                rec += bool(sc) and sc[0][1] == op and sc[0][0] > 0
                d = next((d for d in docs if op in d["ops"] and d["ops"][op]["effect"]), None)
                if d:
                    names = [e["toks"][i] for i in sysm.bind(d, op, e["toks"])]
                    o = apply_effect(d["ops"][op]["effect"], e["before"], names, e["n"])
                    trans += o is not None and o == e.get("after", e.get("answer"))
            out[op] = dict(recognised=rec / len(items[50:]), transition=trans / len(items[50:]))
    return out


def ref_check(doc, items, base):
    sysm, ok, n = System([doc], base), 0, 0
    for x in items:
        t = x["text"].split()
        for i, who in x["ref"].items():
            ok += sysm.resolve(t[int(i)], t, x["prior"], []) == who
            n += 1
    return ok / max(n, 1)


def build(packs, bg, kinds, lam, base, seed, n, joint=False):
    refs = packs["C"].get("ref", [])
    rn = min(120, max(15, n * 12 // 5))
    if joint:
        allops = {op: v for p in packs for op, v in packs[p].items() if op != "ref"}
        return [learn(allops, refs[:rn], bg, kinds, lam, base, seed, n, "joint")]
    return [learn({op: packs[p][op] for op in PACKS[p]}, refs[:rn] if p == "C" else None, bg, kinds, lam, base, seed, n, p) for p in "ABC"]


def mean(rows, k):
    return round(float(np.mean([r[k] for r in rows])), 3) if rows else None


def dev(out):
    base, res = Base(), dict(base=BASE, rows=[])
    packs, bg = {p: load_pack(p) for p in "ABC"}, background(base)
    held = {op: packs[p][op][50:] for p in "ABC" for op in PACKS[p]}
    stories = {nm: [splice(random.Random(f"dev:{nm}:{i}"), held, names) for i in range(200)] for nm, names in (("seen", L1), ("unseen", L2))}
    arms = os.environ.get("SEM_ARMS", ",".join(ARMS)).split(",")
    for arm, lam, n in itertools.product(arms, [float(x) for x in os.environ.get("SEM_LAMS", "0.1,1").split(",")], [int(x) for x in os.environ.get("SEM_NS", "5,10,20,50").split(",")]):
        for seed in range(1 if n == 50 else 3):
            docs = build(packs, bg[:200], ARMS[arm], lam, base, seed, n)
            row = dict(arm=arm, lam=lam, n=n, seed=seed, effects={op: d["ops"][op]["effect"] and d["ops"][op]["effect"]["terms"] for d in docs for op in d["ops"]},
                       held=held_checks(docs, base, packs, random.Random(f"held:{seed}")), ref=ref_check(docs[2], packs["C"].get("ref", [])[120:], base),
                       bg_false=float(np.mean([System(docs, base).scores(t)[0][0] > 0 for t in bg[200:]])))
            for nm, st in stories.items():
                for label, sysm in (("merged", System(docs, base)), ("noswap", System(docs, base, swap=False)), ("noveto", System(docs, base, veto=False))):
                    rr = score_stories(sysm, st)
                    row[f"{nm}:{label}"] = dict(answer=mean(rr, "answer"), trace=mean(rr, "trace"), op=mean(rr, "op"), step=mean(rr, "step"))
            if n == 50:
                j = build(packs, bg[:200], ARMS[arm], lam, base, seed, n, joint=True)
                for nm, st in stories.items():
                    rr = score_stories(System(j, base), st)
                    row[f"{nm}:joint"] = dict(answer=mean(rr, "answer"), trace=mean(rr, "trace"), op=mean(rr, "op"), step=mean(rr, "step"))
            res["rows"].append(row)
            h = row["held"]
            print(arm, lam, n, seed, "rec", round(np.mean([v["recognised"] for v in h.values()]), 2), "trans", round(np.mean([v["transition"] for v in h.values()]), 2), "ref", round(row["ref"], 2),
                  "bgfalse", round(row["bg_false"], 2), {k: (v["answer"], v["trace"]) for k, v in row.items() if ":" in k}, flush=True)
            json.dump(res, open(out, "w"), indent=1)


def needs(x, lex=T.PRONOUNS):
    """Which learners' documents a story needs: by its gold operations, and C's reference part when a pronoun fills a role."""
    of = {op: p for p, ops in PACKS.items() for op in ops}
    out = {of[g["op"]] for g in x["sentences"] if g["op"] != "none"}
    toks = x["text"].split()
    pron = any(t in lex for t in toks)
    return "".join(sorted(out | ({"C"} if pron else set()))), pron


def evaluate(out, arm, lam, n=50, freeze=False):
    base = Base()
    packs, bg = {p: load_pack(p) for p in "ABC"}, background(base)
    docs = build(packs, bg[:200], ARMS[arm], lam, base, 0, n)
    A, B, C = docs
    os.makedirs(f"{SEM}/documents", exist_ok=True)
    for d in docs:
        json.dump(d, open(f"{SEM}/documents/{arm}-{lam}-{n}-{d['learner']}-{d['id'][:12]}.json", "w"))
    if freeze:
        print(json.dumps(dict(arm=arm, lam=lam, n=n, documents={d["learner"]: d["id"] for d in docs}, code=hashlib.sha256(open(__file__, "rb").read()).hexdigest())))
        return
    joint = build(packs, bg[:200], ARMS[arm], lam, base, 0, n, joint=True)
    stories = [json.loads(l) for l in open(f"{SEM}/evalS/items.jsonl")]
    sha = hashlib.sha256(open(f"{SEM}/evalS/items.jsonl", "rb").read()).hexdigest()
    systems = {"A": [A], "B": [B], "C": [C], "A+B": [A, B], "A+C": [A, C], "B+C": [B, C], "A+B+C": docs, "C+B+A (order)": docs[::-1], "joint": joint}
    res = dict(arm=arm, lam=lam, n=n, base=BASE, set_sha256=sha, documents={d["learner"]: d["id"] for d in docs + joint}, effects={op: d["ops"][op]["effect"] for d in docs for op in d["ops"]},
               stories=[dict(id=x["id"], needs=needs(x)[0], pronoun=needs(x)[1], unseen=int(x["id"].split("-")[1]) > 80, ops=[g["op"] for g in x["sentences"]]) for x in stories], systems={})
    runs = [(k, System(v, base)) for k, v in systems.items()] + [("A+B+C no definedness", System(docs, base, veto=False)), ("A+B+C no exchange", System(docs, base, swap=False)),
                                                                  ("A+B+C no reference", System(docs, base, use_ref=False))]
    for k, sysm in runs:
        res["systems"][k] = score_stories(sysm, stories)
        rr = res["systems"][k]
        print(f"{k:24s} answer {mean(rr, 'answer')} trace {mean(rr, 'trace')} ops {mean(rr, 'op')} states {mean(rr, 'step')}", flush=True)
    json.dump(res, open(out, "w"), indent=1)


def refdev(out):
    """Development: reference to people whose NAMES the reference learner never saw. Names are split by seed; training items mention only kept names in
    `prior`; test pronouns stand for a held-out name. Only frozen-base knowledge of the name can carry over."""
    base, items, rows = Base(), load_pack("C")["ref"][:120], []
    for seed in range(5):
        names = sorted({n for x in items for n in x["prior"]})
        random.Random(f"refdev:{seed}").shuffle(names)
        held = set(names[:len(names) // 3])
        tr = [x for x in items if not held & set(x["prior"])]
        te = [x for x in items if set(x["ref"].values()) & held]
        for arm in ("words", "emb", "emb+words", "shuf+words"):
            for lam in (0.01, 0.1, 1.0):
                d = learn({}, tr, [["the"]], ARMS[arm], lam, base, seed, 0, "ref")
                sysm, ok, n, rank = System([d], base), 0, 0, 0
                for x in te:
                    t = x["text"].split()
                    for i, who in x["ref"].items():
                        if who in held:
                            ok += sysm.resolve(t[int(i)], t, x["prior"], []) == who
                            rank += x["prior"][-1] == who
                            n += 1
                rows.append(dict(seed=seed, arm=arm, lam=lam, train=len(tr), test=n, acc=ok / n, most_recent=rank / n))
                print(rows[-1], flush=True)
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        dev(sys.argv[2])
    if sys.argv[1] == "eval":
        evaluate(sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 50, freeze=sys.argv[2] == "freeze")
    if sys.argv[1] == "refdev":
        refdev(sys.argv[2])
