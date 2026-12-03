"""MID-COMPOSE-001 development prototype: bottom-up composition of acquired capabilities over retained intermediate values.

Straight-line programs only (no loops, no branches): it complements the program-graph search and does not replace it.
A term is an input, a constant, or ADD/SUB/LOAD/a capability applied to terms; its value on every training example is kept.
Every application is charged as the engine charges it: one choice, and the logical steps it executes (memory of earlier
calls saves time, never charged steps). Terms failing on any example are dropped: without branches they cannot be part of a
solution. Arms: tree (every term), dedup (one term per value vector), cost (dedup, cheapest charged steps first).

    python3 mid/compose001.py OUT.json seed size arm,... task,...
"""
import heapq, itertools, json, os, random, sys, threading, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import address001 as A
import merge001 as M
MAX_CALLS, CHOICES, STEPS, SECS, KEEP = 4, 30_000_000, 10_000_000_000, 900, 3_000_000
DEV = ["maxdiff", "hopdiff", "prodrem", "sqdiff", "maxhops"]


class Stop(Exception):
    pass


class Space:
    def __init__(self, examples, caps):
        self.ex, self.n, self.caps = examples, len(examples), caps
        self.choices = self.steps = 0
        self.memo, self.t0 = {}, time.time()
        self.target = tuple(e["output"] for e in examples)
        self.ops = [("ADD", 2), ("SUB", 2), ("LOAD", 1)] + [(c, len(c["op"]["interface"]["inputs"])) for c in caps]
        self.leaves = [(tuple(v), ("in", r)) for r, v in zip([r for r, _ in examples[0]["inputs"]], zip(*[[v for _, v in e["inputs"]] for e in examples]))]
        self.leaves += [((k,) * self.n, ("const", k)) for k in M.CONST]

    def call(self, cap, args, e):
        i = cap["op"]["interface"]
        key = (cap["id"], args, e if i["memory"] == "read_only" else None)
        if key not in self.memo:
            s, work = i["steps"], [0]
            allow = min(s["base"] + s["per_unit"] * sum(map(abs, args)), s["max"])
            out = M.execute(dict(cap["op"], out=i["output"]), list(zip(i["inputs"], args)),
                            self.ex[e]["memory"] if i["memory"] == "read_only" else [], allow, work)
            self.memo[key] = out, work[0]
        return self.memo[key]

    def apply(self, op, args, goal):
        """Value vector of one application (None if it fails anywhere), and its charged steps. With `goal`, stop at the first miss."""
        self.choices += 1
        if self.choices > CHOICES:
            raise Stop("out_of_budget: choices")
        if not self.choices % 1024 and time.time() - self.t0 > SECS:
            raise Stop("wall clock")
        out, cost = [], 0
        for e in range(self.n):
            a = tuple(x[e] for x in args)
            cost += 1
            if op == "ADD":
                v = a[0] + a[1]
            elif op == "SUB":
                v = a[0] - a[1]
            elif op == "LOAD":
                m = self.ex[e]["memory"]
                v = m[a[0]] if 0 <= a[0] < len(m) else None
            else:
                v, s = self.call(op, a, e)
                cost += s
            if v is None or goal and v != self.target[e]:
                self.steps += cost
                return None, cost
            out.append(v)
        self.steps += cost
        if self.steps > STEPS:
            raise Stop("out_of_budget: steps")
        return tuple(out), cost


def search(sp, arm, max_calls):
    """By number of applications; the last level is only compared with the target, so nothing is stored for it."""
    seen = {}
    levels = [[]]
    for v, t in sp.leaves:
        if arm == "tree" or v not in seen:
            seen[v] = 1
            levels[0].append((v, t))
    stats = []
    if arm == "cost":
        return by_cost(sp, max_calls)
    for n in range(1, max_calls + 1):
        new, c0 = [], sp.choices
        goal = n == max_calls
        for op, k in sp.ops:
            for sizes in itertools.product(range(n), repeat=k):
                if sum(sizes) != n - 1:
                    continue
                for args in itertools.product(*(levels[s] for s in sizes)):
                    v, _ = sp.apply(op, [a[0] for a in args], goal)
                    if v is None:
                        continue
                    term = (op if isinstance(op, str) else op["name"], *(a[1] for a in args))
                    if v == sp.target:
                        stats.append(dict(calls=n, choices=sp.choices - c0, kept=len(new), status="found"))
                        return term, stats
                    if goal:
                        continue
                    if arm == "dedup":
                        if v in seen:
                            continue
                        seen[v] = 1
                    new.append((v, term))
                    if sum(map(len, levels)) + len(new) > KEEP:
                        raise Stop("out_of_budget: terms kept")
        levels.append(new)
        stats.append(dict(calls=n, choices=sp.choices - c0, kept=len(new), status="exhausted"))
    return None, stats


def by_cost(sp, max_calls):
    """Cheapest charged steps first (a term costs its own application and those of its parts); at most max_calls applications."""
    done, seen, heap, tick = [], set(), [], itertools.count()
    for v, t in sp.leaves:
        heapq.heappush(heap, (0, next(tick), v, t, 0))
    while heap:
        cost, _, v, t, calls = heapq.heappop(heap)
        if v in seen:
            continue
        seen.add(v)
        if v == sp.target:
            return t, [dict(calls=calls, kept=len(done), status="found")]
        done.append((v, t, calls, cost))
        if len(seen) + len(heap) > KEEP:
            raise Stop("out_of_budget: terms kept")
        i = len(done) - 1
        for op, k in sp.ops:
            for pos in range(k):                       # the new term at `pos`, older ones before it, any after it
                pools = [range(i) if j < pos else [i] if j == pos else range(i + 1) for j in range(k)]
                for ix in itertools.product(*pools):
                    a = [done[j] for j in ix]
                    calls2 = 1 + sum(x[2] for x in a)
                    if calls2 > max_calls:
                        continue
                    w, s = sp.apply(op, [x[0] for x in a], calls2 == max_calls)
                    if w is not None and w not in seen:
                        heapq.heappush(heap, (s + sum(x[3] for x in a), next(tick), w, (op if isinstance(op, str) else op["name"], *(x[1] for x in a)), calls2))
    return None, [dict(kept=len(done), status="exhausted")]


def program(term, caps):
    """The term as a program graph with enough registers, for the engine-independent judge and its per-operation ablation."""
    names, nodes, ops = [c["name"] for c in caps], [], []

    def calls(t):
        return 0 if t[0] in ("in", "const") else 1 + sum(map(calls, t[1:]))
    total = calls(term)
    data = 4 + total                                   # registers: answer 0, inputs 1..3, one per call
    used, reg = [], itertools.count(4)

    def emit(t, last=False):
        if t[0] == "in":
            return t[1]
        if t[0] == "const":
            return data + t[1]
        a = [emit(x) for x in t[1:]]
        r = 0 if last else next(reg)
        if t[0] in ("ADD", "SUB"):
            nodes.append([t[0], r, a[0], a[1]])
        elif t[0] == "LOAD":
            nodes.append(["LOAD", r, a[0], None])
        else:
            if t[0] not in used:
                used.append(t[0])
            nodes.append([f"L{used.index(t[0])}", r, a, None])
        return r
    emit(term, True)
    by = dict(zip(names, caps))
    return dict(frame=dict(data=data, constants=M.CONST), nodes=[[*n, data, data, [i + 1] * 3] for i, n in enumerate(nodes)], operations=[by[n]["op"] for n in used]), used


def one(task, seed, caps, arm, size):
    sp, t0 = Space(A.pool_of(task, seed), caps), time.time()
    row = dict(task=task, seed=seed, size=size, arm=arm, offered=[c["name"] for c in caps], max_calls=MAX_CALLS)
    try:
        term, st = search(sp, arm, MAX_CALLS)
        row.update(found=term is not None, status="found" if term else "exhausted", levels=st, term=repr(term))
    except Stop as s:
        term = None
        row.update(found=False, status=str(s), levels=None)
    row.update(choices=sp.choices, steps=sp.steps, secs=round(time.time() - t0, 1))
    if term and term[0] not in ("in", "const"):
        p, used = program(term, caps)
        g = M.judge(task, p, f"held:{seed}")
        row.update(judged=g, success=g["exact"] == g["held"], used=used)
    return row


def main():
    out, seed, size, arms, tasks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(","), (sys.argv[5].split(",") if len(sys.argv) > 5 else DEV)
    res, lock = dict(argv=sys.argv, budget=dict(choices=CHOICES, steps=STEPS, secs=SECS, calls=MAX_CALLS), libraries=[], rows=[]), threading.Lock()
    names = list(A.DISTRACT)
    random.Random(f"a001:lib:{seed}").shuffle(names)
    lib = A.build(seed, A.RELEVANT + names[:max(0, size - 5)], res, lock)
    rel = [c for c in lib if c["name"] in A.RELEVANT]
    lib = rel + [c for c in lib if c not in rel][:max(0, size - len(rel))]
    for task in tasks:
        need = A.TASKDEF[task][0]
        for arm in arms:
            base, _, which = arm.partition("+")
            caps = [c for c in lib if c["name"] in need] if which != "all" else lib
            r = one(task, seed, caps, base, len(caps))
            r["arm"] = arm
            res["rows"].append(r)
            print({k: v for k, v in r.items() if k not in ("offered",)}, flush=True)
            json.dump(res, open(out, "w"))


main()
