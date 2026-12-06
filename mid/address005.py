"""MID-ADDRESS-005: deeper compositions with several deep arguments, by hierarchical composition and reuse
(protocol docs/mid/address-005-protocol.md).

The frozen mechanism (`address002.Dyn`) and the adapter (`address003`) are imported and never edited. `Hier` subclasses `Dyn`
and adds, all on the task's training examples, nothing named, nothing task-specific:

  join      MEET IN THE MIDDLE through behaviour rows. A hypothesis "the last step is h(a, ?)" with the known argument a taken
            from the WHOLE forward table (leaves, F1 and F2: terms of up to two applications), not only leaves and F1. From h's
            rows the required other argument per example (a set when h is not injective, empty when h is partial or cannot
            give the goal: the hypothesis is refuted); the frozen `match` looks that sub-goal up in the same table. Two
            two-application sub-terms are composed without any five-application term being enumerated. Rows for the join are
            tabulated over the SPARSE domain: the distinct values that occur in the table (the unknown argument must be a
            table value), at most SDOM_CAP of them, smallest magnitude first. Three-argument operations: one argument from the
            table, one unknown, the third from the leaves (arms h1t, h3t only; the
            other arms join by two-argument operations).
  under     the join applied to a SUB-GOAL of one backward step (H3): the frozen `hypotheses` of the target give sub-goals
            (unary steps first, then steps whose known argument is a leaf, then F1), and the join is run on each in turn.
  wide      (H3, seven applications) the table widened by every two-argument operation applied to two F1 values, then the join.
  store     (H2) ABSTRACTIONS: a two-application skeleton cut from a derived term, its other arguments replaced by parameter
            slots; data (a term), executed by executing its two library operations inside their contracts. Offered as single
            applications: they enter F1 and F2 like any operation (hypothesised steps stay library operations). A store grows in
            task order (across-task reuse); the ABS_MAX most recurring are offered.
  promote   (H2, within a task) F2 values that survive as the known argument of a hypothesised last step are promoted to
            known arguments (single applications) and the frozen derivation is run again with them.

Stages of an arm run in a fixed order under ONE budget (address003's: 12M expansions, 10^10 steps, 3M stored terms); every
application, row, hypothesis and comparison is charged as in address002, by stage and part. Candidates of a join are ordered by
number of applications, then by the fixed order of generation; the first is returned.

    QLM_SYNTH=<pinned 0f6f8ab> NATIVE=<stages caedca2> A003_CACHE=<dir with lib.pkl, setx.pkl> A005_OUT=<dir> \
        python3 mid/address005.py OUT.json SET arm,.. [first:last]
    SET: D (select-deep-001, spent), X (ADDRESS-003's), G (generated here, seed GSEED).
    arms: reference relevant full dyn (address003's, unchanged) | h1 h1t h1late h3 h3t h3w h2w, and h1c h3c .. (tie rule by steps) | store:<arm> (the arm with the growing store)
    python3 mid/address005.py gen                 writes the generated set, its log and dev-expressions.json
    python3 mid/address005_score.py FILE..        tables
"""
import hashlib, itertools, json, math, os, pickle, random, sys, time
import numpy as np
ARGV = list(sys.argv)
sys.argv = [sys.argv[0]]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import address003 as A3                                               # noqa: E402  (frozen adapter; imports the frozen address002)
A2, R, M = A3.A2, A3.R, A3.M
E, ST, TERMS = A3.E, A3.ST, A3.TERMS                                  # 12,000,000 / 10^10 / 3,000,000: ADDRESS-004's budget
OUT = os.environ.get("A005_OUT", "/private/tmp/claude-501/s/657547361341/scratchpad/addr005")

# ---- constants of the mechanisms (protocol)
SDOM_CAP = 256            # sparse row domain of the join: at most this many distinct table values
E_FROZEN_LATE = E // 2    # h1late: the frozen derivation's share before the join
JOIN_ARITY = 2            # the join composes by two-argument operations (arms ending in 't': three-argument ones too, the third argument a leaf)
E_JOIN = E // 3           # expansions the join on the target may spend
E_UNDER = E // 3          # h3: expansions the joins under sub-goals may spend in all
E_WIDE = E // 2           # h3w: expansions the widened table and its join may spend in all
PROMOTE = 64              # h2w: F2 values promoted to known arguments
ABS_ARITY = 2             # store: an abstraction has at most this many parameter slots
ABS_MAX = 16              # store: at most this many abstractions offered: those cut from the most earlier derivations, then the oldest
KEEP = 2000               # candidates of a join kept for the report (all are counted)
GSEED, GPER = 5005, 8


# ---------------------------------------------------------------- development sets
def set_d():
    """select-deep-001 (spent): address003.set_d's public part, with the released definitions (the reading of the corpus side's
    set_d-oracle-reader.diff, done here so that address003.py stays as it is)."""
    base = A3.CORPUS + "/experiments/select_deep/release/"
    sealed = {t["task"]: t for t in json.load(open(base + "deep-tasks.json"))}
    out = A3.set_d()
    for t in out:
        t["need"], t["ref"] = sorted(sealed[t["name"]]["authored"]), A3.term_of(sealed[t["name"]]["expression"])
    return out


GT = {                                               # f, g, h, k, m binary; u, v, w unary; inputs a, b, c. The six shapes of the confirmation set.
    "d5a": (5, "fguhv", lambda f, g, u, h, v: [f, [g, [u, "$a"], "$b"], [h, [v, "$c"], "$a"]]),
    "d5b": (5, "fugvh", lambda f, u, g, v, h: [f, [u, [g, "$a", "$b"]], [v, [h, "$b", "$c"]]]),
    "h5c": (5, "fguvh", lambda f, g, u, v, h: [f, [g, [u, "$a"], "$b"], [v, [h, "$b", "$c"]]]),
    "h6a": (6, "ufguhv", lambda w, f, g, u, h, v: [w, [f, [g, [u, "$a"], "$b"], [h, [v, "$c"], "$a"]]]),
    "h6b": (6, "ufugvh", lambda w, f, u, g, v, h: [w, [f, [u, [g, "$a", "$b"]], [v, [h, "$b", "$c"]]]]),
    "h7a": (7, "fghukvm", lambda f, g, h, u, k, v, m: [f, [g, [h, "$a", "$b"], [u, "$c"]], [k, [v, "$a"], [m, "$b", "$c"]]])}


def set_g():
    """A further development set by address003.set_x's own code path (its draws, filters and exactness check), with these
    templates, GPER per template and the seed in the label: the corpus Rng is seeded by 'address003/X/g<GSEED>.<template>'."""
    gdir = f"{OUT}/setg-{GSEED}"
    os.makedirs(gdir, exist_ok=True)
    keep = A3.TEMPLATES, A3.PER, A3.CACHE
    lib = A3.library()                                # from the adapter's cache, before the cache path is redirected
    A3.library = lambda: lib
    A3.TEMPLATES, A3.PER, A3.CACHE = {f"g{GSEED}.{k}": v for k, v in GT.items()}, GPER, gdir
    try:
        out, log = A3.set_x()
    finally:
        A3.TEMPLATES, A3.PER, A3.CACHE = keep
    for t in out:
        t["shape"] = t["shape"].split(".")[1]
    return out, log


def tasks_of(which):
    return set_d() if which == "D" else A3.set_x()[0] if which == "X" else set_g()[0]


def rows_of(task):
    return [dict(part=p, input=[v for _, v in e["inputs"]], output=e["output"]) for p in ("train", "interp", "extrap") for e in task["data"][p]]


def gen():
    out, log = set_g()
    p = f"{OUT}/setg-{GSEED}/setx.pkl"
    js = [dict(name=t["name"], shape=t["shape"], apps=t["apps"], need=t["need"], expr=t["expr"], ref=t["ref"], examples=rows_of(t)) for t in out]
    json.dump(dict(generator="mid/address005.py: set_g (address003.set_x's code path)", seed=GSEED, label=f"address003/X/g{GSEED}.<template>", per=GPER, tasks=js, log=log),
              open(f"{OUT}/set-g.json", "w"), indent=1)
    dev = [dict(set=s, name=t["name"], ref=t["ref"], inputs=[r["input"] for r in rows_of(t)], outputs=[r["output"] for r in rows_of(t)])
           for s, ts in (("X", A3.set_x()[0]), ("G", out)) for t in ts]
    json.dump(dev, open(f"{OUT}/dev-expressions.json", "w"), indent=1)
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    print(len(out), "tasks;", {k: sum(1 for t in out if t["shape"] == k) for k in GT}, "draws", len(log), "dropped", [(l["template"], l["why"]) for l in log if l["why"]])
    for f in (p, f"{OUT}/set-g.json", f"{OUT}/dev-expressions.json"):
        print(sha(f), f)
    grid = list(itertools.product((0, 1, 2, 3, 5), repeat=3))
    sig = lambda expr: tuple(A3.evaluate(expr, dict(a=a, b=b, c=c)) for a, b, c in grid)
    seen = {}
    for s, ts in (("X", A3.set_x()[0]), ("D", [dict(name=t["task"], expr=t["expression"]) for t in json.load(open(A3.CORPUS + "/experiments/select_deep/release/deep-tasks.json"))])):
        for t in ts:
            seen[sig(t["expr"])] = s + ":" + t["name"]
    print("functions of G equal on the grid to a task of X or D:", [(t["name"], seen[sig(t["expr"])]) for t in out if sig(t["expr"]) in seen])


# ---------------------------------------------------------------- abstractions (data: a two-application skeleton with slots)
def apps_of(t):
    return 0 if t[0] in ("in", "const", "arg") else 1 + sum(map(apps_of, t[1:]))


def skeletons(term):
    """Every two-application skeleton of a term: an application with ONE argument that is itself an application; every other
    argument of the two becomes a slot, numbered left to right."""
    out = []
    if term[0] in ("in", "const", "arg"):
        return out
    for i, c in enumerate(term[1:]):
        out += skeletons(c)
        if c[0] not in ("in", "const", "arg"):
            n = itertools.count()
            outer = [("arg", next(n)) for _ in term[1:i + 1]]
            inner = (c[0], *[("arg", next(n)) for _ in c[1:]])
            rest = [("arg", next(n)) for _ in term[i + 2:]]
            out.append((term[0], *outer, inner, *rest))
    return out


def abstraction(sk):
    arity = sum(1 for _ in slots(sk))
    name = "abs:" + json.dumps(sk)
    return dict(name=name, id=name, abs=sk, arity=arity, napps=apps_of(sk), op=dict(interface=dict(memory="none", inputs=list(range(arity)))))


def slots(t):
    if t[0] == "arg":
        yield t
    elif t[0] not in ("in", "const"):
        for x in t[1:]:
            yield from slots(x)


def expand(term):
    """A term with abstraction applications as a term over library operations."""
    if term[0] in ("in", "const"):
        return term
    args = [expand(x) for x in term[1:]]
    if term[0].startswith("abs:"):
        sub = lambda t: args[t[1]] if t[0] == "arg" else t if t[0] in ("in", "const") else (t[0], *map(sub, t[1:]))
        return sub(tuple_of(json.loads(term[0][4:])))
    return (term[0], *args)


def tuple_of(x):
    return tuple(tuple_of(y) if isinstance(y, list) else y for y in x)


# ---------------------------------------------------------------- the hierarchical arm
class Hier(A2.Dyn):
    def __init__(self, examples, caps, memo, absn=()):
        super().__init__(examples, caps, memo)
        self.stage, self.cost5 = "forward", {}
        self.byname = {"ADD": "ADD", "SUB": "SUB", **{c["name"]: c for c in caps}}
        self.ops += [(a, a["arity"]) for a in absn]
        self.tg = self.post = None
        self.join_arity = JOIN_ARITY

    def charge(self, part, exp, steps):
        c = self.cost5.setdefault(self.stage, {}).setdefault(part, [0, 0])
        c[0] += exp
        c[1] += steps
        super().charge(part, exp, steps)

    def run(self, op, a, e):
        if isinstance(op, dict) and "abs" in op:           # an abstraction: its library operations, each inside its own contract
            key = (op["id"], a)
            if key not in self.memo:
                def ev(t):
                    if t[0] == "arg":
                        return a[t[1]], 0
                    vals, steps = [], 0
                    for x in t[1:]:
                        v, s = ev(x)
                        steps += s
                        if v is None:
                            return None, steps
                        vals.append(v)
                    v, s = self.run(self.byname[t[0]], tuple(vals), e)
                    return v, steps + s
                self.memo[key] = ev(op["abs"])
            return self.memo[key]
        return super().run(op, a, e)

    def apply(self, op, args):
        if isinstance(op, dict) and "abs" in op:
            self.charge("forward", op["napps"] - 1, 0)     # one expansion per library application
        return super().apply(op, args)

    def row(self, op, pos, known, e):
        if isinstance(op, dict) and "abs" in op and (op["name"], pos, known, None) not in self.rows:
            self.charge("tables", (op["napps"] - 1) * -(-len(self.dom) // 40), 0)
        return super().row(op, pos, known, e)

    # ---- stages
    def frozen(self, depth, cap=None):
        """address002.Dyn.solve, as it is, on the tables already built: `depth` backward steps, stopping at `cap` expansions."""
        self.forward = lambda: None
        self.rate = {}
        keep = A2.DEPTH, A2.E
        A2.DEPTH, A2.E = depth, min(E, cap) if cap else E
        try:
            return A2.Dyn.solve(self)
        except A2.Stop as s:
            if self.exp > E or self.steps > ST or "expansions" not in str(s):
                raise
            return None
        finally:
            A2.DEPTH, A2.E = keep

    def capped(self, cap, fn, *a):
        keep = A2.E
        A2.E = min(E, cap)
        try:
            return fn(*a)
        except A2.Stop as s:
            if self.exp > E or self.steps > ST or "expansions" not in str(s):
                raise
            return None
        finally:
            A2.E = keep

    def join(self, goal, sink=None):
        """Meet in the middle: candidates (applications, term) for `goal` as one operation over a table value and a matched table value."""
        if self.tg is None:
            self.tg = {}
            for x in self.vecs:
                self.tg.setdefault(x[0][0], []).append(x)
            vals = sorted({x for v, _, _ in self.vecs for x in v}, key=lambda x: (abs(x), x))
            self.sdom_all = len(vals)
            self.sdom, self.srows = sorted(vals[:SDOM_CAP]), {}
            self.charge("match", len(self.vecs) // 40 + 1, 0)
        f0 = [x for x in self.known if x[2] == 0]
        g0 = goal[0]
        out = [] if sink is None else sink
        self.njoin = getattr(self, "njoin", 0)
        dom, rows = self.dom, self.rows
        self.dom, self.rows = self.sdom, self.srows
        try:
            for op, k in self.ops:
                if k < 2 or k > self.join_arity:
                    continue
                for pos in range(k):
                    for kp in range(k - 1):
                        for rest in itertools.product(f0, repeat=k - 2):
                            r0 = tuple(z[0][0] for z in rest)
                            for x, members in self.tg.items():
                                self.charge("backward", 1, 0)
                                r = self.row(op, pos, r0[:kp] + (x,) + r0[kp:], 0)
                                if not ((g0 in r) if isinstance(g0, int) else any(t in r for t in g0)):
                                    continue
                                for known in members:
                                    self.charge("backward", 1, 0)
                                    kn = rest[:kp] + (known,) + rest[kp:]
                                    sub = self.subgoal(op, pos, tuple(z[0] for z in kn), goal)
                                    if sub is None:
                                        continue
                                    m = self.jmatch(sub)
                                    if m is not None:
                                        self.njoin += 1
                                        if len(out) < KEEP:
                                            out.append((1 + sum(z[2] for z in kn) + m[2], len(out),
                                                        (self.name(op), *(z[1] for z in kn[:pos]), m[1], *(z[1] for z in kn[pos:]))))
        finally:
            self.dom, self.rows = dom, rows
        return out

    def jmatch(self, sub):
        """The frozen `match` for exact sub-goals and for loose ones (every example allows three or more values: leaves and F1 only,
        as frozen). Otherwise: start from the example, among those allowing one or two values, whose allowed values are rarest in
        the table, and filter on the others, narrowest first; charged per 40 comparisons."""
        size = [1 if isinstance(x, int) else len(x) for x in sub]
        tight = [e for e in range(self.n) if size[e] <= 2]
        if not tight or min(size) == max(size) == 1:
            return self.match(sub)
        if self.V is None:
            self.V = np.array([v for v, _, _ in self.vecs], dtype=np.int64)
            self.apps = np.array([a for _, _, a in self.vecs])
        if self.post is None:
            self.post = []
            for e in range(self.n):
                col = self.V[:, e]
                o = np.argsort(col, kind="stable")
                vals, start = np.unique(col[o], return_index=True)
                self.post.append({int(v): o[a:b] for v, a, b in zip(vals, start, list(start[1:]) + [len(o)])})
                self.charge("match", len(self.vecs) // 40 + 1, 0)
        allowed = lambda e: (sub[e],) if isinstance(sub[e], int) else sub[e]
        count = {e: sum(len(self.post[e].get(w, ())) for w in allowed(e)) for e in tight}
        first = min(tight, key=lambda e: (count[e], e))
        work = self.n
        if not count[first]:
            self.charge("match", work // 40 + 1, 0)
            return None
        ids = np.sort(np.concatenate([self.post[first][w] for w in allowed(first) if w in self.post[first]]))
        work += len(ids)
        for e in sorted((e for e in range(self.n) if e != first), key=lambda e: (size[e], e)):
            col = self.V[ids, e]
            ids = ids[col == sub[e]] if isinstance(sub[e], int) else ids[np.isin(col, list(sub[e]))]
            work += len(ids)
            if not len(ids):
                break
        self.charge("match", work // 40 + 1, 0)
        if not len(ids):
            return None
        return self.vecs[int(ids[np.argmin(self.apps[ids])])]

    def subgoals(self):
        """Sub-goals of one backward step from the target (the frozen `hypotheses`), unary steps first, then leaf arguments, then F1."""
        rate = {k: list(v) for k, v in self.rate.items()}
        subs = [(0 if not known else 1 if not sum(k[2] for k in known) else 2, i, op, pos, known, sub)
                for i, (op, pos, known, sub) in enumerate(self.hypotheses(self.target))]
        self.rate = rate
        return sorted(subs, key=lambda s: s[:2])

    def under(self, cands):
        """The join under each sub-goal in turn; the candidates of the first sub-goal that has any."""
        for cls, _, op, pos, known, sub in self.subgoals():
            got = self.join(sub)
            if got:
                wrap = lambda t: (self.name(op), *(k[1] for k in known[:pos]), t, *(k[1] for k in known[pos:]))
                cands += [(a + 1 + sum(k[2] for k in known), i, wrap(t)) for a, i, t in got]
                return cands
        return cands

    def widen(self):
        """Every two-argument operation applied to two F1 values, kept in the table (three applications)."""
        for op, k in self.ops:
            if k != 2:
                continue
            for a in self.f1:
                for b in self.f1:
                    v = self.apply(op, [a[0], b[0]])
                    if v is not None:
                        self.keep(v, (self.name(op), a[1], b[1]), 3)
        self.retable()

    def term_steps(self, term):
        """Logical steps of a term on the training examples (executed again: charged), for the tie rule of arms ending in 'c'."""
        total = 0
        def ev(t, e):
            nonlocal total
            if t[0] == "in":
                return self.ex[e]["inputs"][t[1] - 1][1]
            if t[0] == "const":
                return t[1]
            v, s = self.run(self.byname[t[0]], tuple(ev(x, e) for x in t[1:]), e)
            total += s
            return v
        for e in range(self.n):
            ev(term, e)
        self.charge("forward", apps_of(term), total)
        return total

    def retable(self):
        self.tg, self.post, self.V, self.idx, self.idx2, self.idxk, self.groups = None, None, None, {}, {}, {}, None

    def promote(self):
        """Within-task abstraction: F2 values that survive as the known argument of a last step, in order of the surprise of that
        step's operation (survival rate over the table, measured here), become known arguments: single applications."""
        dom, rows = self.dom, self.rows
        self.dom, self.rows = self.sdom, self.srows
        surv, rate = [], {}
        try:
            for op, k in self.ops:
                if k != 2:
                    continue
                st = rate.setdefault(self.name(op), [0, 0])
                for pos in range(2):
                    for x, members in self.tg.items():
                        self.charge("backward", 1, 0)
                        st[0] += len(members)
                        if self.target[0] not in self.row(op, pos, (x,), 0):
                            continue
                        for known in members:
                            if known[2] != 2:
                                continue
                            self.charge("backward", 1, 0)
                            if self.subgoal(op, pos, (known[0],), self.target) is not None:
                                st[1] += 1
                                surv.append((self.name(op), len(surv), known))
        finally:
            self.dom, self.rows = dom, rows
        s = lambda nm: -math.log((rate[nm][1] + 1) / (rate[nm][0] + 2))
        surv.sort(key=lambda z: (-s(z[0]), z[1]))
        seen, new = set(), []
        for _, _, known in surv:
            if known[0] not in seen and len(new) < PROMOTE:
                seen.add(known[0])
                new.append(known)
        self.known = self.known + new                       # `match` reads known as a prefix of the table: reorder the table to keep that true
        ids = {id(x) for x in self.known}
        self.vecs = self.known + [x for x in self.vecs if id(x) not in ids]
        self.store = {x[0]: j for j, x in enumerate(self.vecs)}
        self.retable()
        return len(new)


def solve(d, arm):
    """(term or None, how, info). Stages in a fixed order under the one budget."""
    info = dict(candidates=0)
    cheap = arm.endswith("c")
    arm = arm[:-1] if cheap else arm
    if arm.endswith("t"):
        d.join_arity, arm = 3, arm[:-1]
    pick = lambda c: min(c, key=lambda x: x[:2])[2] if c else None

    def note(c, n):                                         # candidates by TRUE number of library applications, then order of generation
        c[:] = [(apps_of(expand(t)), i, t) for _, i, t in c]
        if cheap and c:                                     # arms ending in 'c': among the shortest, the fewest logical steps on the training examples first
            least = min(x[0] for x in c)
            c[:] = [(a, (d.term_steps(expand(t)), i) if a == least else (0, i), t) for a, i, t in c]
        info.update(candidates=n, cands=c)
    d.stage = "forward"
    A2.Dyn.forward(d)
    d.ops = [o for o in d.ops if not (isinstance(o[0], dict) and "abs" in o[0])]      # abstractions give table values; steps are hypothesised over library operations
    if d.target in d.store:
        return d.vecs[d.store[d.target]][1], "forward", info
    if arm == "h1late":                                     # the frozen derivation first, on half the budget, then the join
        d.stage = "frozen"
        t = d.frozen(3, E_FROZEN_LATE)
        if t is not None:
            return t, "derivation", info
        d.stage = "join"
        c = []
        try:
            d.join(d.target, c)
        except A2.Stop:
            if not c:
                raise
        note(c, d.njoin)
        return pick(c), "join" if c else None, info
    d.stage = "round1"
    t = d.frozen(1)                                         # one backward step with leaf and F1 arguments: exactly the frozen first round
    if t is not None:
        return t, "derivation", info
    d.stage = "join"
    c = []
    d.capped(d.exp + E_JOIN, d.join, d.target, c)
    note(c, d.njoin)
    if c:
        return pick(c), "join", info
    if arm in ("h3", "h3w"):
        d.stage = "under"
        c = d.capped(d.exp + E_UNDER, d.under, [])
        if c:
            note(c, len(c))
            return pick(c), "under", info
    if arm == "h3w":
        d.stage = "wide"
        def wide():
            d.widen()
            return d.join(d.target)
        d.njoin = 0
        c = d.capped(d.exp + E_WIDE, wide)
        if c:
            note(c, d.njoin)
            return pick(c), "wide", info
    if arm == "h2w":
        d.stage = "promote"
        info["promoted"] = d.promote()
    d.stage = "frozen"
    t = d.frozen(3)
    return t, "derivation" if t is not None else None, info


def one(task, lib, arm, memo, store):
    caps = lib[:]
    random.Random(f"c002:order:{A3.SEED}:{task['name']}").shuffle(caps)     # address003's order, the same in every arm
    row = dict(task=task["name"], apps=task["apps"], shape=task["shape"], arm=arm, library=len(caps), need=task["need"])
    base = arm.split(":")[-1]
    offered = [sk for sk, _ in sorted(store, key=lambda x: -x[1])[:ABS_MAX]] if arm.startswith("store:") else []     # stable sort: ties stay oldest first
    absn = [abstraction(sk) for sk in offered]
    t0 = time.time()
    d = Hier(sorted(task["data"]["train"], key=lambda e: e["size"]), caps, memo, absn)
    term, how, status, info = None, None, "no derivation", {}
    try:
        term, how, info = solve(d, base)
    except A2.Stop as s:
        status = str(s)
    n_in = len(task["data"]["train"][0]["inputs"])
    row.update(h=dict(status=how or status, cost=d.cost5, expansions=d.exp, steps=d.steps, stored=len(d.vecs), f1=len(getattr(d, "f1", ())), sdom=getattr(d, "sdom_all", None),
                      candidates=info.get("candidates", 0), promoted=info.get("promoted"), offered_abstractions=len(absn)),
               expansions=d.exp, steps=d.steps, found=term is not None)
    if term is not None:
        full = expand(term)
        prog, used = A3.program(full, caps, n_in)
        row.update(by=how, term=repr(full), raw=repr(term) if full != term else None, term_apps=apps_of(full), used_abstraction=full != term, **A3.score(prog, task["data"], used))
        if arm.startswith("store:"):
            for sk in dict.fromkeys(skeletons(full)):       # once per derivation
                if sum(1 for _ in slots(sk)) <= ABS_ARITY:
                    old = next((x for x in store if x[0] == sk), None)
                    if old:
                        old[1] += 1
                    else:
                        store.append([sk, 1])
    cands = sorted(info.get("cands") or [])
    if cands:                                               # NOT part of the mechanism and not charged: how far the training examples settle the task
        verdict, sigs = [], set()
        for a, i, t in cands[:40]:
            prog, _ = A3.program(expand(t), caps, n_in)
            ok = {p: R.exact(prog, task["data"][p]) for p in ("interp", "extrap")}
            verdict.append(dict(apps=a, exact=all(ok["interp"]) and all(ok["extrap"]), term=repr(expand(t))))
            sigs.add((tuple(ok["interp"]), tuple(ok["extrap"])))
        row["ambiguity"] = dict(candidates=info["candidates"], kept=len(cands), checked=len(verdict), exact=sum(v["exact"] for v in verdict),
                                wrong=sum(not v["exact"] for v in verdict), shortest=cands[0][0], shortest_tied=sum(1 for c in cands if c[0] == cands[0][0]),
                                shortest_tied_wrong=sum(1 for v in verdict if v["apps"] == cands[0][0] and not v["exact"]), first=verdict[:6])
    row["store"] = len(store)
    row["wall"] = round(time.time() - t0, 1)
    return row


def main():
    if ARGV[1] == "gen":
        return gen()
    out, which, arms = ARGV[1], ARGV[2], ARGV[3].split(",")
    lib = A3.library()
    tasks = tasks_of(which)
    lo, hi = (int(x) for x in ARGV[4].split(":")) if len(ARGV) > 4 else (0, len(tasks))
    res = dict(set=which, budget=dict(expansions=E, steps=ST, terms=TERMS, sdom_cap=SDOM_CAP, e_frozen_late=E_FROZEN_LATE, e_join=E_JOIN, join_arity=JOIN_ARITY, e_under=E_UNDER, e_wide=E_WIDE, promote=PROMOTE,
                                      abs_arity=ABS_ARITY, abs_max=ABS_MAX, dom_cap=A2.DOM_CAP, probe_expansions=A2.PROBE_E), seed=A3.SEED, slice=[lo, hi], rows=[], stores={})
    done = set()
    if os.path.exists(out):
        old = json.load(open(out))
        res["rows"], res["stores"] = old["rows"], old.get("stores", {})
        done = {(r["task"], r["arm"]) for r in res["rows"]}
    seed = json.load(open(os.environ["A005_STORE"]))["stores"] if os.environ.get("A005_STORE") and not res["rows"] else res["stores"]   # a store carried over from an earlier set
    res["store_from"] = os.environ.get("A005_STORE")
    memo, stores = {}, {a: [[tuple_of(s), c] for s, c in seed.get(a, [])] for a in arms}
    for task in tasks[lo:hi]:
        for arm in arms:
            if (task["name"], arm) in done:
                continue
            if arm in ("reference", "relevant", "full", "dyn"):
                r = A3.one(task, lib, arm, memo, {})
            else:
                r = one(task, lib, arm, memo, stores[arm])
            res["rows"].append(r)
            res["stores"] = stores
            print({k: v for k, v in r.items() if k not in ("dyn", "ranked", "stages", "need", "h", "ambiguity", "raw")}, (r.get("h") or r.get("dyn") or {}).get("status"),
                  (r.get("h") or {}).get("cost"), {k: v for k, v in (r.get("ambiguity") or {}).items() if k != "first"}, flush=True)
            json.dump(res, open(out + ".tmp", "w"), indent=1)
            os.replace(out + ".tmp", out)


if __name__ == "__main__":
    main()
