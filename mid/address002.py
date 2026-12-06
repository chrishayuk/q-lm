"""MID-ADDRESS-002: state-dependent capability addressing (prototype; protocol docs/mid/address-002-protocol.md).

Prototype of a selection rule for `qlm-synth` (crates/qlm-synth/src/address.rs holds the static rules `direct` and `pair`).

Mechanism of the dynamic arm (`dyn`), all on the task's 40 training examples, nothing named, nothing task-specific:
  forward   values of the leaves (inputs, constants), of every ONE application over them (F1) and of every application with
            one F1 argument and the rest leaves (F2); one term kept per value vector (as the deduplicated term search does).
  tables    a capability's BEHAVIOUR ROW: with its other arguments fixed at values that occurred, its output for every value w
            of the unknown argument in a bounded domain (the integers spanned by the leaves', F1's and the target's training
            values, at most DOM_CAP wide). Rows are observed executions; no inverse is supplied, ADD and SUB included.
  backward  a hypothesis is "the last step is h(known.., ?)" with the known arguments taken from leaves and F1. From h's rows:
            the SUB-GOAL, per example the set of w with h(known_e, w) in goal_e. An example with an empty set refutes it.
  address   a sub-goal met by a stored value (leaf, F1, F2; leaf or F1 only when every example allows three or more values) completes a derivation. Otherwise the sub-goal becomes the goal
            of the next round, so every hypothesised step changes which capabilities are considered next. Sub-goals are tried
            in order of surprise: -sum(log survival rate of the operations hypothesised), survival rates measured in the run
            (an operation whose hypotheses nearly always survive, like ADD, says little); sub-goals whose last known arguments
            are leaves and the others are taken in turn. At most DEPTH backward steps.
  learning  none: statistics of the capabilities' own executions and exact set intersection. No fitted parameter.
Charged like the term search: one expansion per application on the examples, per hypothesis, per 40 comparisons of stored
values with a sub-goal (at least one per sub-goal), and per 40 executions of a row; every execution's logical steps (calls remembered save time, never steps).

Arms: relevant, pair4, direct4, random4, full (as compose002.py, native); widen (pair ranking, k = 4, 8, 16, 32 in turn, a quarter of the budget each);
pair3 (three-call chains among the 12 best by pair score, then the best 4); dyn (derivation, else its 4 most surprising
capabilities to the unchanged native term search with what is left of the budget).

    QLM_SYNTH=<pinned> NATIVE=<stages binary> python3 mid/address002.py OUT.json seed,.. arm,.. [task,..]
"""
import itertools, json, math, os, pickle, random, subprocess, sys, threading, time
import numpy as np
ARGV, sys.argv = sys.argv, [sys.argv[0], "/dev/null", "0", "none", "none"]
HERE = __file__.rsplit("/", 1)[0]
sys.path.insert(0, HERE)
D = dict(__file__=HERE + "/compose001_deep.py", __name__="d")
exec(compile(open(HERE + "/compose001_deep.py").read().rsplit("\nmain()", 1)[0], "deep", "exec"), D)
A, M, TASKS, G = D["A"], D["M"], D["D"], D["G"]
NATIVE = os.environ.get("NATIVE", "")
E, ST, TERMS, SECS = 30_000_000, 10 ** 10, 3_000_000, 900
DOM_CAP, DEPTH, PROBE_E, K = 256, 3, 20_000_000, 4
CACHE = os.environ.get("A002_CACHE", "/private/tmp/claude-501/s/052278350454/scratchpad/addr002")
PY_SECS = int(os.environ.get("A002_PY_SECS", "2400"))

# ---------------------------------------------------------------- fresh formulas (written before any run of them)
tri, hop, I, abc, sab = D["tri"], D["hop"], D["I"], D["abc"], D["sab"]
FRESH = {
    "e3a": (3, ["max2", "tri"], abc(5, 5, 5), lambda m, a, b, c: tri(max(a, b)) + c, ("ADD", ("tri", ("max2", I(1), I(2))), I(3))),
    "e3b": (3, ["mul", "rem"], abc(4, 5, 5), lambda m, a, b, c: (a * b) % c + a, ("ADD", ("rem", ("mul", I(1), I(2)), I(3)), I(1))),
    "e4a": (4, ["mul", "tri", "max2"], abc(5, 5, 4), lambda m, a, b, c: max(a * b, tri(c)) - a, ("SUB", ("max2", ("mul", I(1), I(2)), ("tri", I(3))), I(1))),
    "e4b": (4, ["hop", "absdiff", "max2", "mul"], sab(), lambda m, s, a, b: hop(m, s, abs(a - b)) * max(a, b),
            ("mul", ("hop", I(1), ("absdiff", I(2), I(3))), ("max2", I(2), I(3)))),
    "e5a": (5, ["tri", "rem", "absdiff", "mul"], abc(5, 5, 4), lambda m, a, b, c: tri(a % c) + abs(b - a * c),
            ("ADD", ("tri", ("rem", I(1), I(3))), ("absdiff", I(2), ("mul", I(1), I(3))))),
    "e5b": (5, ["mul", "max2", "rem"], abc(5, 5, 4), lambda m, a, b, c: max(a * b, b * c) % (a + 1),
            ("rem", ("max2", ("mul", I(1), I(2)), ("mul", I(2), I(3))), ("ADD", I(1), ("const", 1))))}
for _n, (_d, _need, _draw, _f, _ref) in FRESH.items():
    def _g(r, big, draw=_draw, f=_f):
        m = A.mem(r, big)
        a = draw(r, big, m)
        return a, m, f(m, *a)
    M.TASKS[_n], A.TASKDEF[_n] = (_g, 4, True), (_need, _g)
TASKS = {**TASKS, **FRESH}


class Stop(Exception):
    pass


# ---------------------------------------------------------------- the dynamic arm
class Dyn:
    def __init__(self, examples, caps, memo):
        self.ex, self.n, self.caps = examples, len(examples), caps
        self.target = tuple(e["output"] for e in examples)
        self.exp = self.steps = 0
        self.cost = dict(forward=[0, 0], tables=[0, 0], backward=[0, 0], match=[0, 0])   # [expansions, steps]
        self.memo, self.t0 = memo, time.time()
        self.ops = [("ADD", 2), ("SUB", 2), ("LOAD", 1)] + [(c, len(c["op"]["interface"]["inputs"])) for c in caps]
        self.name = lambda op: op if isinstance(op, str) else op["name"]
        self.rows, self.store, self.vecs, self.idx = {}, {}, [], {}
        self.rate = {}                                    # operation -> [hypotheses, survivors]
        self.mk = [tuple(e["memory"]) for e in examples]
        self.V, self.idxk, self.groups, self.idx2 = None, {}, None, {}

    def charge(self, part, exp, steps):
        self.exp += exp
        self.steps += steps
        self.cost[part][0] += exp
        self.cost[part][1] += steps
        if self.exp > E:
            raise Stop("out_of_budget: expansions")
        if self.steps > ST:
            raise Stop("out_of_budget: steps")
        if time.time() - self.t0 > PY_SECS:
            raise Stop("wall clock (python)")

    def run(self, op, a, e):
        """(value or None, logical steps) of one execution on example e's memory."""
        if op == "ADD":
            return a[0] + a[1], 1
        if op == "SUB":
            return a[0] - a[1], 1
        if op == "LOAD":
            m = self.ex[e]["memory"]
            return (m[a[0]] if 0 <= a[0] < len(m) else None), 1
        i = op["op"]["interface"]
        reads = i["memory"] == "read_only"
        key = (op["id"], a, self.mk[e] if reads else None)
        if key not in self.memo:
            s, work = i["steps"], [0]
            allow = min(s["base"] + s["per_unit"] * sum(map(abs, a)), s["max"])
            out = M.execute(dict(op["op"], out=i["output"]), list(zip(i["inputs"], a)), self.ex[e]["memory"] if reads else [], allow, work)
            self.memo[key] = out, work[0] + 1
        return self.memo[key]

    def apply(self, op, args):
        out, cost = [], 0
        for e in range(self.n):
            v, s = self.run(op, tuple(x[e] for x in args), e)
            cost += s
            if v is None:
                self.charge("forward", 1, cost)
                return None
            out.append(v)
        self.charge("forward", 1, cost)
        return tuple(out)

    def keep(self, v, term, apps):
        if v in self.store:
            return False
        if len(self.vecs) >= TERMS:
            raise Stop("out_of_budget: terms kept")
        self.store[v] = len(self.vecs)
        self.vecs.append((v, term, apps))
        return True

    def forward(self):
        for r, v in zip([r for r, _ in self.ex[0]["inputs"]], zip(*[[v for _, v in e["inputs"]] for e in self.ex])):
            self.keep(tuple(v), ("in", r), 0)
        for k in M.CONST:
            self.keep((k,) * self.n, ("const", k), 0)
        f0 = list(self.vecs)
        for op, k in self.ops:
            for args in itertools.product(f0, repeat=k):
                v = self.apply(op, [a[0] for a in args])
                if v is not None:
                    self.keep(v, (self.name(op), *(a[1] for a in args)), 1)
        self.f1 = self.vecs[len(f0):]
        self.known = list(self.vecs)                      # leaves and F1: the known arguments of hypotheses
        vals = [x for v, _, _ in self.known for x in v] + list(self.target)
        lo, hi = min(min(vals), 0), max(vals)
        if hi - lo + 1 > DOM_CAP:
            lo, hi = max(lo, -(DOM_CAP // 4)), min(hi, max(lo, -(DOM_CAP // 4)) + DOM_CAP - 1)
        self.dom = range(lo, hi + 1)
        if self.target in self.store:
            return
        for op, k in self.ops:
            for pos in range(k):
                for one in self.f1:
                    for rest in itertools.product(f0, repeat=k - 1):
                        args = list(rest[:pos]) + [one] + list(rest[pos:])
                        v = self.apply(op, [a[0] for a in args])
                        if v is not None:
                            self.keep(v, (self.name(op), *(a[1] for a in args)), 2)
                            if v == self.target:
                                return

    def row(self, op, pos, known, e):
        """Behaviour row: output -> the unknown argument's values giving it, the other arguments fixed (on example e's memory)."""
        reads = not isinstance(op, str) and op["op"]["interface"]["memory"] == "read_only" or op == "LOAD"
        key = (self.name(op), pos, known, e if reads else None)
        r = self.rows.get(key)
        if r is None:
            r, steps = {}, 0
            for w in self.dom:
                v, s = self.run(op, known[:pos] + (w,) + known[pos:], e)
                steps += s
                if v is not None:
                    r.setdefault(v, []).append(w)
            self.rows[key] = r
            self.charge("tables", -(-len(self.dom) // 40), steps)
        return r

    def subgoal(self, op, pos, known, goal):
        """Per example the set of values the unknown argument may take; None when some example allows none."""
        out = []
        for e in range(self.n):
            r = self.row(op, pos, tuple(k[e] for k in known), e)
            g = goal[e]
            if isinstance(g, int):
                w = r.get(g)
            else:
                w = [x for t in g if t in r for x in r[t]]
            if not w:
                return None
            out.append(w[0] if len(w) == 1 else frozenset(w))
        return tuple(out)

    def match(self, sub):
        """A stored value inside the sub-goal, fewest applications first; None if there is none. Charged per 40 comparisons."""
        if all(isinstance(x, int) for x in sub):
            self.charge("match", 1, 0)
            j = self.store.get(sub)
            return None if j is None else self.vecs[j]
        if self.V is None:
            self.V = np.array([v for v, _, _ in self.vecs], dtype=np.int64)
            self.apps = np.array([a for _, _, a in self.vecs])
        size = [1 if isinstance(x, int) else len(x) for x in sub]
        order = sorted(range(self.n), key=size.__getitem__)
        e = order[0]
        if size[e] > 2:                                   # every example allows three or more values: matched against leaves and F1 only (bounded)
            if e not in self.idxk:
                ix = {}
                for j in range(len(self.known)):
                    ix.setdefault(self.vecs[j][0][e], []).append(j)
                self.idxk[e] = ix
                self.charge("match", len(self.known) // 40 + 1, 0)
            ids = [j for w in sub[e] for j in self.idxk[e].get(w, ())]
            work, out = len(ids), None
            for j in ids:
                v = self.vecs[j][0]
                for x, t in zip(v, sub):
                    work += 1
                    if not (x == t if isinstance(t, int) else x in t):
                        break
                else:
                    if out is None or self.vecs[j][2] < out[2]:
                        out = self.vecs[j]
            self.charge("match", work // 40 + 1, 0)
            return out
        e2 = order[1]
        if size[e] * size[e2] <= 4 and ((e, e2) in self.idx2 or len(self.idx2) < 64):      # two selective examples: a pair key
            if (e, e2) not in self.idx2:
                ix = {}
                for j, (v, _, _) in enumerate(self.vecs):
                    ix.setdefault((v[e], v[e2]), []).append(j)
                self.idx2[(e, e2)] = ix
                self.charge("match", len(self.vecs) // 40 + 1, 0)
            ix, out, work = self.idx2[(e, e2)], None, 0
            for a in ([sub[e]] if isinstance(sub[e], int) else sub[e]):
                for b in ([sub[e2]] if isinstance(sub[e2], int) else sub[e2]):
                    for j in ix.get((a, b), ()):
                        v = self.vecs[j][0]
                        for x, t in zip(v, sub):
                            work += 1
                            if not (x == t if isinstance(t, int) else x in t):
                                break
                        else:
                            if out is None or self.vecs[j][2] < out[2]:
                                out = self.vecs[j]
            self.charge("match", work // 40 + 1, 0)
            return out
        if e not in self.idx:
            col = self.V[:, e]
            o = np.argsort(col, kind="stable")
            vals, start = np.unique(col[o], return_index=True)
            self.idx[e] = {int(v): o[a:b] for v, a, b in zip(vals, start, list(start[1:]) + [len(o)])}
            self.charge("match", len(self.vecs) // 40 + 1, 0)
        post = [self.idx[e][w] for w in ([sub[e]] if isinstance(sub[e], int) else sub[e]) if w in self.idx[e]]
        if not post:
            self.charge("match", 1, 0)
            return None
        ids = np.concatenate(post)
        work = len(ids)
        for e in order[1:]:
            col = self.V[ids, e]
            ids = ids[col == sub[e]] if isinstance(sub[e], int) else ids[np.isin(col, list(sub[e]))]
            work += len(ids)
            if not len(ids):
                break
        self.charge("match", work // 40 + 1, 0)
        if not len(ids):
            return None
        return self.vecs[int(ids[np.argmin(self.apps[ids])])]

    def hypotheses(self, goal):
        """Surviving (operation, position, known arguments, sub-goal) for one goal, counting survival per operation.
        Known arguments with the same value on the first example are refuted together by one row lookup (the value addresses them)."""
        f0 = [x for x in self.known if x[2] == 0]
        if self.groups is None:
            self.groups = {}
            for x in self.known:
                self.groups.setdefault(x[0][0], []).append(x)
        g0 = goal[0]
        for op, k in self.ops:
            st = self.rate.setdefault(self.name(op), [0, 0])
            for pos in range(k):
                if k == 2:
                    for x, members in self.groups.items():
                        self.charge("backward", 1, 0)
                        r = self.row(op, pos, (x,), 0)
                        if not ((g0 in r) if isinstance(g0, int) else any(t in r for t in g0)):
                            st[0] += len(members)
                            continue
                        for known in members:
                            self.charge("backward", 1, 0)
                            st[0] += 1
                            sub = self.subgoal(op, pos, (known[0],), goal)
                            if sub is not None:
                                st[1] += 1
                                yield op, pos, (known,), sub
                    continue
                for known in itertools.product(*([f0] * (k - 1))):          # three-argument operations: known arguments from the leaves only
                    self.charge("backward", 1, 0)
                    st[0] += 1
                    sub = self.subgoal(op, pos, tuple(x[0] for x in known), goal)
                    if sub is not None:
                        st[1] += 1
                        yield op, pos, known, sub

    def solve(self):
        """(derivation term or None, evidence per capability name)."""
        self.evidence = {}
        self.forward()
        if self.target in self.store:
            return self.vecs[self.store[self.target]][1]
        frontier, seen, best = [(0.0, self.target, None)], {self.target}, None
        build = lambda node, inner: inner if node is None else build(node[0], (self.name(node[1]), *(k[1] for k in node[3][:node[2]]), inner, *(k[1] for k in node[3][node[2]:])))
        apps = lambda t: 0 if t[0] in ("in", "const") else 1 + sum(map(apps, t[1:]))
        for depth in range(1, DEPTH + 1):
            nxt = []
            for sur, goal, node in frontier:
                if depth > 1 and self.exp > PROBE_E:
                    break
                for op, pos, known, sub in self.hypotheses(goal):
                    child = (node, op, pos, known)
                    m = self.match(sub)
                    if m is not None:
                        t = build(child, m[1])
                        if depth > 1:
                            return t                      # later rounds: the first derivation, in order of surprise
                        if best is None or apps(t) < apps(best):
                            best = t
                    elif sub not in seen:
                        seen.add(sub)
                        nxt.append((child, sub))
            if best is not None:
                return best
            # surprise of a sub-goal: how rarely hypotheses of its operations survive (rates measured so far)
            def surprise(child):
                s = 0.0
                while child is not None:
                    h, a = self.rate[self.name(child[1])]
                    s -= math.log((a + 1) / (h + 2))
                    child = child[0]
                return s
            scored = [(surprise(c), sub, c) for c, sub in nxt]
            order = sorted(range(len(scored)), key=lambda i: (-scored[i][0], i))
            simple = [scored[i] for i in order if not sum(k[2] for k in scored[i][2][3])]     # last step's known arguments are leaves
            other = [scored[i] for i in order if sum(k[2] for k in scored[i][2][3])]
            frontier = [x for pair in itertools.zip_longest(simple, other) for x in pair if x is not None]   # the two queues in turn
            for s, _, c in frontier:
                names, x = set(), c
                while x is not None:
                    names.add(self.name(x[1]))
                    for k in x[3]:
                        names |= caps_in(k[1])
                    x = x[0]
                for nm in names:
                    self.evidence[nm] = max(self.evidence.get(nm, 0.0), s)
        return None


def caps_in(t):
    if t[0] in ("in", "const"):
        return set()
    return {t[0]}.union(*map(caps_in, t[1:]))


# ---------------------------------------------------------------- native arms (compose002.one, with an explicit budget)
def native(task, seed, caps, select=None, exp=E, steps=ST, loops=False):
    pool = A.pool_of(task, seed)
    store = {}
    for c in caps:
        store.update(c["store"])
    req = dict(frame=dict(data=4, constants=M.CONST), ops=["ADD", "SUB"], read=True, output=0, initial=pool if not loops else [pool[i * (len(pool) - 1) // 3] for i in range(4)], pool=pool,
               plan=dict(M.PLAN, call_slots=1 << 16, max_rounds=100), time_limit_secs=SECS, capabilities=store, library=[dict(capability=c["id"]) for c in caps],
               terms=dict(max_applications=5, keep="distinct", max_terms=TERMS, max_bytes=1 << 34),
               budget=dict(max_expansions=exp, max_steps=steps, terms_expansions=exp // 3 if loops else exp, terms_steps=steps // 3 if loops else steps), graph=loops)
    if select:
        req["select"] = dict(rule=select, keep=K, probes=8, max_steps=A.PROBE_STEPS)
    p = subprocess.run(["nice", "-n", "10", NATIVE, "-"], input=json.dumps(req), capture_output=True, text=True, timeout=SECS + 120)
    if p.returncode:
        return dict(error=p.stderr.strip(), found=False, expansions=0, steps=0, secs=0)
    r = json.loads(p.stdout)
    row = dict(offered=[caps[j]["name"] for j in r["offered"]], found=r["found"], terms=r["terms"]["status"], graph=(r["graph"] or {}).get("status"),
               expansions=r["expansions"], steps=r["steps"], secs=round(r["secs"], 2),
               select=r["selection"] and {k: r["selection"][k] for k in ("expansions", "steps", "cut")})
    if r["selection"]:
        row["scores"] = {caps[j]["name"]: x for j, x in enumerate(r["selection"]["scores"])}
    if r["found"]:
        g = M.judge(task, r["program"], f"held:{seed}")
        row.update(exact=g["exact"], held=g["held"], success=g["exact"] == g["held"], nodes=len(r["program"]["nodes"]))
    return row


def judged(term, caps, task, seed):
    p, used = G["program"](term, caps)
    g = M.judge(task, p, f"held:{seed}")
    return dict(term=repr(term), used=used, exact=g["exact"], held=g["held"], success=g["exact"] == g["held"])


def triple(caps, top, examples):
    """Three-call chains among `top`: THIRD(.. SECOND(.. FIRST(inputs) ..) ..), share of probe examples explained; (scores, expansions, steps)."""
    pr, n, exp = A.Prober(examples), len(examples), 0
    pr_limit = A.PROBE_STEPS
    vals = [[v for _, v in e["inputs"]] for e in examples]
    k = len(vals[0])
    scores = {c["name"]: 0.0 for c in caps}
    for c1 in top:
        for b1 in A.bindings(c1, k):
            exp += 1
            m1 = [pr.run(c1, [v[j] for j in b1], e) for e, v in enumerate(vals)]
            if None in m1:
                continue
            for c2 in top:
                for b2 in A.bindings(c2, k + 1):
                    if k not in b2:
                        continue
                    exp += 1
                    m2 = [pr.run(c2, [(v + [m1[e]])[j] for j in b2], e) for e, v in enumerate(vals)]
                    if None in m2:
                        continue
                    for c3 in top:
                        for b3 in A.bindings(c3, k + 2):
                            if k + 1 not in b3:
                                continue
                            exp += 1
                            ok = 0
                            for e, v in enumerate(vals):
                                w = v + [m1[e], m2[e]]
                                if pr.run(c3, [w[j] for j in b3], e) != examples[e]["output"]:
                                    break
                                ok += 1
                            if ok:
                                for c in (c1, c2, c3):
                                    scores[c["name"]] = max(scores[c["name"]], ok / n)
    return scores, exp, pr.spent


def one(task, seed, lib, arm, memo, shared):
    caps = lib[:]
    random.Random(f"c002:order:{seed}:{task}").shuffle(caps)   # ties follow this order, the same in every arm (as compose002)
    need, loops = TASKS[task][1], TASKS[task][0] == 0
    by = {c["name"]: c for c in caps}
    row = dict(task=task, depth=TASKS[task][0], seed=seed, arm=arm, library=len(caps))
    t0 = time.time()
    if arm in ("relevant", "random4", "full", "pair4", "direct4"):
        sub = [c for c in caps if c["name"] in need] if arm == "relevant" else caps[:4] if arm == "random4" else caps
        r = native(task, seed, sub, arm[:-1] if arm in ("pair4", "direct4") else None, loops=loops)
        if arm == "pair4":
            shared["pair"] = r
        row.update({k: v for k, v in r.items() if k != "scores"})
        row["recall"] = sum(x in row.get("offered", []) for x in need) / len(need)
        row["offered"] = row["offered"] if len(row.get("offered", [])) < 8 else len(row["offered"])
    elif arm in ("widen", "pair3"):
        p = shared["pair"]                               # the pair4 run of this task: its selection is charged once, its search too
        sc = p.get("scores") or {}
        ranked = sorted(caps, key=lambda c: -sc.get(c["name"], 0))
        exp, steps, r, stages = p["expansions"], p["steps"], p, [dict(k=4, found=p["found"], expansions=p["expansions"])]
        if arm == "pair3":
            exp, steps = p["select"]["expansions"], p["select"]["steps"]     # selection only; the pair search is not run in this arm
            s3, e3, st3 = triple(caps, ranked[:12], A.probe_examples(task, seed))
            exp, steps = exp + e3, steps + st3
            top = sorted(caps, key=lambda c: (-s3[c["name"]], -sc.get(c["name"], 0)))[:K]
            r = native(task, seed, top, None, max(E - exp, 1), max(ST - steps, 1), loops)
            exp, steps = exp + r["expansions"], steps + r["steps"]
            stages = [dict(probe_expansions=e3, probe_steps=st3)]
        else:
            exp, steps, stages = p["select"]["expansions"], p["select"]["steps"], []     # selection charged once; four equal shares of the rest,
            share_e, share_s = (E - exp) // 4, (ST - steps) // 4                         # an unused part carried to the next stage
            for i, k in enumerate((4, 8, 16, 32)):
                r = native(task, seed, ranked[:k], None, min(E - exp, exp0 := (i + 1) * share_e - (exp - p["select"]["expansions"])), min(ST - steps, (i + 1) * share_s - (steps - p["select"]["steps"])), loops)
                exp, steps = exp + r["expansions"], steps + r["steps"]
                stages.append(dict(k=k, found=r["found"], expansions=r["expansions"], terms=r.get("terms")))
                if r["found"]:
                    break
        row.update({k: v for k, v in r.items() if k not in ("scores", "select", "expansions", "steps")})
        row.update(expansions=exp, steps=steps, stages=stages)
        row["recall"] = sum(x in row.get("offered", []) for x in need) / len(need)
        row["offered"] = row["offered"] if len(row.get("offered", [])) < 8 else len(row["offered"])
    elif arm == "dyn":
        d = Dyn(A.pool_of(task, seed), caps, memo)
        term, status = None, "no derivation"
        try:
            term = d.solve()
        except Stop as s:
            status = str(s)
        row.update(dyn=dict(status="derived" if term else status, cost=d.cost, expansions=d.exp, steps=d.steps, stored=len(d.vecs), f1=len(getattr(d, "f1", ())),
                            domain=[d.dom[0], d.dom[-1]] if hasattr(d, "dom") else None, rows=len(d.rows),
                            rates={k: v for k, v in sorted(d.rate.items(), key=lambda kv: kv[1][1] / max(kv[1][0], 1))[:12]}))
        ev = sorted(d.evidence, key=lambda nm: -d.evidence[nm])
        row["ranked"] = [(nm, round(d.evidence[nm], 2)) for nm in ev if nm in by][:8]
        if term is not None and not loops:
            row.update(found=True, by="derivation", offered=sorted(caps_in(term) & set(by)), **judged(term, caps, task, seed), expansions=d.exp, steps=d.steps)
        else:
            top = [by[nm] for nm in (sorted(caps_in(term) & set(by)) if term else []) + [nm for nm in ev if nm in by]]
            top = list({c["id"]: c for c in top}.values())[:K] or caps[:K]
            r = native(task, seed, top, None, max(E - d.exp, 1), max(ST - d.steps, 1), loops)
            row.update({k: v for k, v in r.items() if k not in ("scores", "select", "expansions", "steps")})
            row.update(by="search" if r["found"] else None, expansions=d.exp + r["expansions"], steps=d.steps + r["steps"])
    off = row.get("offered")
    if "recall" not in row:
        row["recall"] = None if not isinstance(off, list) else sum(n in off for n in need) / len(need)
    row["wall"] = round(time.time() - t0, 1)
    return row


def library(seed):
    os.makedirs(CACHE, exist_ok=True)
    p = f"{CACHE}/lib-{seed}.pkl"
    if not os.path.exists(p):
        names = list(A.DISTRACT)
        random.Random(f"a001:lib:{seed}").shuffle(names)
        lib = A.build(seed, A.RELEVANT + names[:59], dict(libraries=[]), threading.Lock())
        pickle.dump(lib, open(p + ".tmp", "wb"))
        os.replace(p + ".tmp", p)
    return pickle.load(open(p, "rb"))


def main():
    out, seeds, arms = ARGV[1], [int(x) for x in ARGV[2].split(",")], ARGV[3].split(",")
    tasks = ARGV[4].split(",") if len(ARGV) > 4 else list(TASKS)
    res = dict(native=NATIVE, budget=dict(expansions=E, steps=ST, terms=TERMS, probe_expansions=PROBE_E, dom_cap=DOM_CAP, depth=DEPTH, k=K), libraries=[], rows=[])
    for seed in seeds:
        lib = library(seed)
        res["libraries"].append(dict(seed=seed, kept=len(lib), missing=sorted(set(A.RELEVANT) - {c["name"] for c in lib})))
        print(res["libraries"][-1], flush=True)
        memo = {}
        for task in tasks:
            shared = {}
            for arm in arms:
                if arm in ("widen", "pair3") and "pair" not in shared:
                    one(task, seed, lib, "pair4", memo, shared)
                try:
                    r = one(task, seed, lib, arm, memo, shared)
                except subprocess.TimeoutExpired:
                    r = dict(task=task, depth=TASKS[task][0], seed=seed, arm=arm, error="native wall clock", found=False)
                res["rows"].append(r)
                print({k: v for k, v in r.items() if k not in ("dyn",)}, (r.get("dyn") or {}).get("status"), (r.get("dyn") or {}).get("cost"), flush=True)
                json.dump(res, open(out, "w"), indent=1)


if os.environ.get("A002_NOMAIN") != "1":
    main()
