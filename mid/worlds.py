"""Session 003: reasoning over possible worlds (MID-STATE-002 + MID-BEAM-001 + MID-CONSTRAINT-001).

Exact arithmetic inside every candidate interpretation; uncertainty only over WHICH interpretation.

World state
  values   entity -> linear expression over unknowns (exact Fractions); `first` keeps each entity's
           first value (for "how many did E have at first?")
  unknowns reading an entity whose count was never stated creates a fresh unknown (an assumption)
           in symbolic mode, and kills the branch in hard mode (the session-002 check)
  eq       "now E has N" asserts value == N: solved when linear in one unknown, kept pending
           otherwise, a contradiction when it reduces to a false constant equation
  counts   an entity's count that becomes a known constant must be >= 0; a solved unknown that is
           an entity's first count must be >= 0
  answer   a number when ANS has no free unknowns, "unknown" when it does (underdetermined);
           "contradiction" when every branch is eliminated
Products and quotients of two non-constant expressions are rejected (outside this executor).
"""
import json, math, os, random, sys, time
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mathstories as ms  # noqa: E402
from learn import abstract, parse_num, unit_qs  # noqa: E402


class Contra(Exception):
    pass


class Invalid(Exception):
    pass


# ------------------------------------------------------------------ exact linear expressions
def lin(c=0, var=None):
    return {var: Fraction(1)} if var is not None else ({1: Fraction(c)} if c else {})


def ladd(a, b, s=1):
    r = dict(a)
    for k, v in b.items():
        r[k] = r.get(k, 0) + s * v
        if r[k] == 0:
            del r[k]
    return r


def lconst(a):
    return all(k == 1 for k in a)


def lval(a):
    return a.get(1, Fraction(0))


def lscale(a, c):
    return {k: v * c for k, v in a.items()} if c else {}


class World:
    __slots__ = ("val", "first", "subst", "pending", "nvar", "assume", "score", "frames", "firstvars")

    def __init__(self):
        self.val, self.first, self.subst, self.pending = {}, {}, {}, []
        self.nvar, self.assume, self.score, self.frames, self.firstvars = 0, 0, 0.0, [], set()

    def copy(self):
        w = World.__new__(World)
        w.val, w.first, w.subst = dict(self.val), dict(self.first), dict(self.subst)
        w.pending, w.nvar, w.assume = list(self.pending), self.nvar, self.assume
        w.score, w.frames, w.firstvars = self.score, list(self.frames), self.firstvars
        return w

    def res(self, e):
        """Apply the substitutions found so far."""
        out = {}
        for k, v in e.items():
            out = ladd(out, lscale(self.res(self.subst[k]), v) if k in self.subst else {k: v})
        return out

    def get(self, name, symbolic):
        if name not in self.val:
            if not symbolic:
                raise Invalid(name)
            x = ("x", self.nvar); self.nvar += 1; self.assume += 1
            self.val[name] = self.first[name] = lin(var=x)
            self.firstvars = self.firstvars | {x}
        return self.res(self.val[name])

    def put(self, name, e):
        e = self.res(e)
        if name not in ("ANS", "_h") and lconst(e) and lval(e) < 0:
            raise Contra("negative")
        self.val[name] = e
        self.first.setdefault(name, e)

    def constrain(self, e):
        """Assert e == 0."""
        todo = [e] + self.pending
        self.pending = []
        changed = True
        while changed:
            changed, rest = False, []
            for c in todo:
                c = self.res(c)
                vars_ = [k for k in c if k != 1]
                if not vars_:
                    if lval(c) != 0:
                        raise Contra("eq")
                elif len(vars_) == 1:
                    x = vars_[0]
                    sol = lscale({1: lval(c)}, Fraction(-1) / c[x])
                    if x in self.firstvars and lval(sol) < 0:
                        raise Contra("negative first")
                    self.subst[x] = sol; changed = True
                else:
                    rest.append(c)
            todo = rest
        self.pending = todo
        for n, v in self.val.items():
            v = self.res(v)
            if n not in ("ANS", "_h") and lconst(v) and lval(v) < 0:
                raise Contra("negative")

    def step(self, dst, op, args, symbolic):
        """args: ('q', Fraction) | ('k', int) | ('v', name). Raises Invalid / Contra."""
        if op == "first":
            (_, n), = args
            if n not in self.first:
                self.get(n, symbolic)
            self.put(dst, self.first[n]); return
        if op == "eq":
            (_, v), = args
            if dst not in self.val:
                self.put(dst, lin(v)); return
            self.constrain(ladd(self.get(dst, symbolic), lin(v), -1)); return
        xs = [lin(a[1]) if a[0] in ("q", "k") else self.get(a[1], symbolic) for a in args]
        if op == "copy":
            r = xs[0]
        elif op == "add":
            r = ladd(xs[0], xs[1])
        elif op == "sub":
            r = ladd(xs[0], xs[1], -1)
        elif op == "mul":
            if lconst(xs[1]):
                r = lscale(xs[0], lval(xs[1]))
            elif lconst(xs[0]):
                r = lscale(xs[1], lval(xs[0]))
            else:
                raise Invalid("nonlinear")
        elif op == "div":
            if not lconst(xs[1]) or lval(xs[1]) == 0:
                raise Invalid("div")
            r = lscale(xs[0], 1 / lval(xs[1]))
        else:
            raise Invalid(op)
        self.put(dst, r)

    def answer(self):
        if "ANS" not in self.val:
            return None
        a = self.res(self.val["ANS"])
        return str(lval(a)) if lconst(a) else "unknown"


def run_gold(program, qvals):
    """Gold semantics over the generator's program; returns answer string."""
    w = World()
    try:
        for d, op, args in program:
            w.step(d, op, [("q", Fraction(qvals[v])) if t == "q" else (t, v) for t, v in args], True)
    except Contra:
        return "contradiction"
    return w.answer()


# ------------------------------------------------------------------ new phrasing families
NOW = ["now {a} has {n} {o} .", "at the end of the day , {a} had {n} {o} .",
       "{a} counted {ps} {o} and there were {n} .", "after that , {a} had {n} {o} left .",
       "when {p} looked again , {a} had {n} {o} .", "in the end {a} had {n} {o} ."]
FIRST = ["how many {o} did {a} have at first ?", "how many {o} did {a} start with ?",
         "how many {o} did {a} have at the start ?", "how many {o} did {a} have before all this ?"]


def world_partition(seed, tr_old, te_old):
    rng = random.Random(f"worlds:{seed}")
    out = []
    for fams in (NOW, FIRST):
        f = fams[:]; rng.shuffle(f); h = (len(f) + 1) // 2
        out.append((f[:h], f[h:]))
    tr = ({**tr_old[0], "now": out[0][0]}, {**tr_old[1], "first": out[1][0]})
    te = ({**te_old[0], "now": out[0][1]}, {**te_old[1], "first": out[1][1]})
    return tr, te


SCEN = dict(regular=0.45, now_ok=0.15, late_resolved=0.2, late_unknown=0.1, contra=0.1)


def make_world(rng, fams, scen):
    """One story of scenario `scen` using only phrasing families `fams` ((events, questions))."""
    ev, qs = fams
    cfg = dict(ms.BASE)
    if scen == "regular":  # the original generator (all session-001 kinds), restricted to these families
        old = ms.Builder.tmpl
        ms.Builder.tmpl = lambda self, table, kind: self.rng.choice((ev if table is ms.T else qs)[kind])
        try:
            lines, units, evs, P = ms.make_problem(rng, cfg)
        finally:
            ms.Builder.tmpl = old
        qv = [q["value"] for q in ms.quantities(units)]
        ans = run_gold(P, qv)
        if ans in (None, "unknown", "contradiction") or Fraction(ans) < 0 or Fraction(ans).denominator != 1:
            return None
        if lines != units:  # share questions split into two lines; keep units as the reading units
            pass
        return dict(lines=lines, units=units, step_unit=list(P.unit), quantities=ms.quantities(lines),
                    program=[[d, op, [list(x) for x in args]] for d, op, args in P], answer=ans, scen=scen)
    B = ms.Builder(rng, cfg)
    B.tmpl = lambda table, kind: rng.choice((ev if table is ms.T else qs)[kind])
    a, b = rng.sample(ms.NAMES_TRAIN, 2)
    o = rng.choice(ms.OBJS_TRAIN)
    P = B.program
    late = scen.startswith("late")
    if not late:
        n = B.num(); (i,) = B.emit(B.tmpl(ms.T, "init"), a=a, o=o, ns=(n,)); P.append((a, "copy", [("q", i)]))
    two = rng.random() < 0.5
    if two:
        n = B.num(); (i,) = B.emit(B.tmpl(ms.T, "init"), a=b, o=o, ns=(n,)); P.append((b, "copy", [("q", i)]))
    for t in range(rng.randint(1, 2)):
        who = a if (late and t == 0) or not two else rng.choice([a, b])
        other = b if who == a else a
        kind = rng.choice(["add", "sub", "scale"] + (["transfer"] if two and not (late and t == 0) else []))
        if kind == "scale" and late:
            kind = "add"
        if kind == "scale":
            f = rng.choice(list(ms.FACTORS)); ids = B.emit(B.tmpl(ms.T, kind), a=who, o=o, f=f)
            P.append((who, "mul", [("v", who), ("q", ids[0]) if ids else ("k", 2)]))
        else:
            n = B.num(); (i,) = B.emit(B.tmpl(ms.T, kind), a=who, b=other, o=o, ns=(n,))
            if kind == "add":
                P.append((who, "add", [("v", who), ("q", i)]))
            elif kind == "sub":
                P.append((who, "sub", [("v", who), ("q", i)]))
            else:
                P.append((who, "sub", [("v", who), ("q", i)])); P.append((other, "add", [("v", other), ("q", i)]))
    # the true current value of a, from a hidden start for late stories
    if scen in ("now_ok", "late_resolved", "contra"):
        hidden = rng.randint(4, 15)
        qv = [Fraction(q["value"]) for q in ms.quantities(B.sents)]
        w = World()
        try:
            for d, op, args in P:
                w.step(d, op, [("q", qv[v]) if t == "q" else (t, v) for t, v in args], True)
        except (Contra, Invalid):
            return None
        cur = w.res(w.val[a])
        if not lconst(cur):  # a's start is the only unknown
            x = [k for k in cur if k != 1][0]
            cur = lval(cur) + cur[x] * hidden
        else:
            cur = lval(cur)
        if cur < 0 or cur.denominator != 1:
            return None
        if scen == "contra":
            cur = cur + rng.choice([-3, -2, -1, 1, 2, 3])
            if cur < 0:
                return None
        (i,) = B.emit(B.tmpl(ms.T, "now"), a=a, o=o, ns=(int(cur),)); P.append((a, "eq", [("q", i)]))
        if rng.random() < 0.5:
            n = B.num(); kind = rng.choice(["add", "sub"])
            (i,) = B.emit(B.tmpl(ms.T, kind), a=a, b=b, o=o, ns=(n,)); P.append((a, kind, [("v", a), ("q", i)]))
    qk = rng.choice(["have", "first"] + (["total", "diff"] if two else []))
    who = a if (late or qk == "first" or not two) else rng.choice([a, b])
    if scen == "late_unknown" and two and rng.random() < 0.3:
        who, qk = b, "have"  # an unknown that the question does not need
    other = b if who == a else a
    if qk == "first":
        B.emit(B.tmpl(ms.Q, "first"), a=who, o=o); P.append(("ANS", "first", [("v", who)]))
    elif qk == "have":
        B.emit(B.tmpl(ms.Q, "have"), a=who, o=o); P.append(("ANS", "copy", [("v", who)]))
    elif qk == "total":
        B.emit(B.tmpl(ms.Q, "total"), a=who, b=other, o=o); P.append(("ANS", "add", [("v", who), ("v", other)]))
    else:
        B.emit(B.tmpl(ms.Q, "diff"), a=who, b=other, o=o); P.append(("ANS", "sub", [("v", who), ("v", other)]))
    units = list(B.sents)
    qv = [q["value"] for q in ms.quantities(units)]
    ans = run_gold(P, qv)
    if (ans == "contradiction") != (scen == "contra") or (ans == "unknown") != (scen == "late_unknown" and who == a):
        return None
    if ans is None or (ans not in ("unknown", "contradiction") and (Fraction(ans) < 0 or Fraction(ans).denominator != 1)):
        return None
    return dict(lines=units, units=units, step_unit=list(P.unit), quantities=ms.quantities(units),
                program=[[d, op, [list(x) for x in args]] for d, op, args in P], answer=ans, scen=scen)


def gen_worlds(fams, n, tag, exclude=frozenset(), mix=SCEN):
    rng = random.Random(tag)
    out, seen = [], set(exclude)
    names, ws = list(mix), list(mix.values())
    while len(out) < n:
        p = make_world(rng, fams, rng.choices(names, ws)[0])
        if p is None or "\n".join(p["lines"]) in seen:
            continue
        seen.add("\n".join(p["lines"])); out.append(p)
    return out


# ------------------------------------------------------------------ decoding
def ranked(arm, p):
    """Per unit: (emap, qmap, [(frame_str, logp)] best first), and the story's quantity values."""
    qids = unit_qs(p["units"])
    qvals, g = {}, 0
    for u in p["units"]:
        for tok in u.split():
            v = parse_num(tok)
            if v is not None:
                qvals[g] = v; g += 1
    abstr = [abstract(u, qids[i], arm.is_ent) for i, u in enumerate(p["units"])]
    clf = arm.clf
    toks = [arm.map_unseen(t) for t, _, _ in abstr]
    if clf.const is not None:
        return [(e, q, [(clf.const, 0.0)]) for _, e, q in abstr], qvals
    P = clf.m.predict_proba(clf._x(toks)[:, : clf.m.coef_.shape[1]])
    out = []
    for (t, e, q), row in zip(abstr, P):
        idx = (-row).argsort()
        out.append((e, q, [(clf.m.classes_[i], math.log(max(row[i], 1e-12))) for i in idx]))
    return out, qvals


def bind(fr, emap, qmap, qvals):
    """Frame slots -> executor args; Invalid if a slot is not bound in the sentence."""
    inv_e = {v: k for k, v in emap.items()}
    inv_q = {v: k for k, v in qmap.items()}

    def arg(x):
        if x.startswith("Q"):
            if x not in inv_q:
                raise Invalid(x)
            return ("q", Fraction(qvals[inv_q[x]]))
        if x.startswith("K"):
            return ("k", int(x[1:]))
        if x == "_h":
            return ("v", "_h")
        if x not in inv_e:
            raise Invalid(x)
        return ("v", inv_e[x])
    steps = []
    for d, op, args in fr:
        dd = d if d in ("ANS", "_h") else inv_e.get(d)
        if dd is None:
            raise Invalid(d)
        steps.append((dd, op, [arg(a) for a in args]))
    return steps


def extend(w, cand, emap, qmap, qvals, symbolic, lam):
    fs, lp = cand
    w2 = w.copy()
    try:
        for d, op, args in bind(json.loads(fs), emap, qmap, qvals):
            w2.step(d, op, args, symbolic)
    except (Invalid, KeyError):
        return None, "invalid"
    except Contra:
        return None, "contra"
    w2.score = w.score + lp - lam * (w2.assume - w.assume)
    w2.frames.append(fs)
    return w2, "ok"


def decode(R, qvals, mode, K=1, lam=0.0, det=False, gold=None, want_beam=False):
    """mode: hard (greedy, no unknowns) | greedy (symbolic) | beam (symbolic).
    Returns answer, frames, stats; with gold, also whether gold survives in the final beam."""
    symbolic = mode != "hard"
    beam, expansions = [World()], 0
    contra_seen = False
    for emap, qmap, cands in R:
        nb = []
        for w in beam:
            width = len(cands) if mode != "beam" else min(len(cands), max(K, 1) * 2)
            got = 0
            for c in cands[:width]:
                expansions += 1
                w2, st = extend(w, c, emap, qmap, qvals, symbolic, lam)
                contra_seen |= st == "contra"
                if w2 is not None:
                    nb.append(w2); got += 1
                    if mode != "beam":
                        break
        if not nb:
            if want_beam:
                return []
            return dict(answer="contradiction" if contra_seen or symbolic else None, frames=None,
                        expansions=expansions, assume=0, gold_in_beam=False, gold_rank=None)
        nb.sort(key=lambda w: -w.score)
        beam = nb[:K] if mode == "beam" else nb[:1]
    if want_beam:
        return beam
    finals = beam
    if det:
        d = [w for w in finals if w.answer() not in (None, "unknown")]
        finals = d or finals
    best = finals[0]
    gib = gold is not None and any(w.frames == gold for w in beam)
    grank = next((i for i, w in enumerate(beam) if gold is not None and w.frames == gold), None)
    return dict(answer=best.answer(), frames=best.frames, expansions=expansions, assume=best.assume,
                gold_in_beam=gib, gold_rank=grank)


def states(frames, maps, qvals):
    """Per-sentence resolved entity states of executing `frames` symbolically (for trace
    equivalence: two readings are equivalent when every intermediate state is identical)."""
    w, out = World(), []
    try:
        for fs, (emap, qmap) in zip(frames, maps):
            for d, op, args in bind(json.loads(fs), emap, qmap, qvals):
                w.step(d, op, args, True)
            out.append(tuple(sorted((k, tuple(sorted(w.res(v).items(), key=str))) for k, v in w.val.items() if k != "_h")))
    except Contra:
        out.append("contradiction")
    except (Invalid, KeyError):
        out.append("invalid")
    return out
