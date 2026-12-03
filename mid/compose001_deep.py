"""MID-COMPOSE-001 development, fresh formulas: three, four and five applications, and tasks needing loops or conditions.
The tasks and the limits below were fixed before any of them was run. One budget for every arm: 30M choices, 10^10 steps, SECS.
Arms: topdown (nothing kept), tree, dedup (compose001.py, at most 5 applications); growing (dedup on 4 examples; when a term
fits them but not the rest, the first example it misses is ADDED and the search starts again from the leaves, so terms dropped
as equal are reconsidered; one budget over all restarts); native (the engine, 4 nodes for <=4 applications, else 5; its budget is per query).
Hybrid: growing with 1/3 of the budget, then native with 2/3; reported from its two parts. The reference term is used
only to check that the task is feasible with the acquired operations; no search sees it.
    QLM_SYNTH=... python3 mid/compose001_deep.py OUT.json seed arm,... task,... [rel|all]
"""
import itertools, json, os, sys, threading, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import address001 as A
M, N, HERE = A.M, A.num, __file__.rsplit("/", 1)[0]
G = dict(__file__=__file__, __name__="c")
exec(compile(open(HERE + "/compose001.py").read().rsplit("\nmain()", 1)[0], "compose001.py", "exec"), G)
G["KEEP"] = 3_000_000
SECS, CAP = int(os.environ.get("DEEP_SECS", "300")), 5
tri, hop = lambda n: n * (n + 1) // 2, A.hop
I = lambda r: ("in", r)
abc = lambda la, lb, lc, x=20, y=20, z=10: (lambda r, b, m: (N(r, b, 0, la, x), N(r, b, 0, lb, y), N(r, b, 1, lc, z)))
sab = lambda x=5: (lambda r, b, m: (r.randrange(len(m)), N(r, b, 0, x, 15), N(r, b, 0, x, 15)))


def gcd(a, b):
    return a if not b else gcd(b, a % b)


# name: (depth, relevant, draw, function(m, a, b, c), reference term or None)
D = {
    "d3a": (3, ["rem"], abc(9, 9, 4, 60, 60, 20), lambda m, a, b, c: a % c + b % c, ("ADD", ("rem", I(1), I(3)), ("rem", I(2), I(3)))),
    "d3b": (3, ["tri", "mul", "absdiff"], abc(5, 5, 5), lambda m, a, b, c: abs(tri(a) - b * c), ("absdiff", ("tri", I(1)), ("mul", I(2), I(3)))),
    "d3c": (3, ["max2", "tri", "mul"], abc(5, 5, 4), lambda m, a, b, c: max(a, b) * tri(c), ("mul", ("max2", I(1), I(2)), ("tri", I(3)))),
    "d4a": (4, ["mul", "tri", "rem"], abc(4, 5, 5), lambda m, a, b, c: (a * b + tri(a)) % c, ("rem", ("ADD", ("mul", I(1), I(2)), ("tri", I(1))), I(3))),
    "d4b": (4, ["hop", "max2", "mul"], sab(), lambda m, s, a, b: max(hop(m, s, a), hop(m, s, b)) * a, ("mul", ("max2", ("hop", I(1), I(2)), ("hop", I(1), I(3))), I(2))),
    "d4c": (4, ["absdiff", "tri", "mul"], abc(5, 5, 4), lambda m, a, b, c: tri(abs(a - b)) + a * c, ("ADD", ("tri", ("absdiff", I(1), I(2))), ("mul", I(1), I(3)))),
    "d4d": (4, ["rem", "absdiff", "mul"], abc(9, 9, 4, 60, 60, 20), lambda m, a, b, c: (a % c) * abs(b - c) + a, ("ADD", ("mul", ("rem", I(1), I(3)), ("absdiff", I(2), I(3))), I(1))),
    "d5a": (5, ["rem", "mul", "max2"], abc(9, 9, 4, 60, 60, 20), lambda m, a, b, c: (a % c) * (b % c) + max(a, b), ("ADD", ("mul", ("rem", I(1), I(3)), ("rem", I(2), I(3))), ("max2", I(1), I(2)))),
    "d5b": (5, ["tri", "absdiff", "max2", "mul"], abc(5, 5, 5), lambda m, a, b, c: abs(tri(a) - tri(b)) * max(a, c), ("mul", ("absdiff", ("tri", I(1)), ("tri", I(2))), ("max2", I(1), I(3)))),
    "d5c": (5, ["hop", "max2", "absdiff", "mul"], sab(), lambda m, s, a, b: max(hop(m, s, a), hop(m, s, b)) * abs(a - b), ("mul", ("max2", ("hop", I(1), I(2)), ("hop", I(1), I(3))), ("absdiff", I(2), I(3)))),
    "d5d": (5, ["tri", "mul", "absdiff"], abc(4, 4, 4, 12, 12, 10), lambda m, a, b, c: abs(tri(a) * b - c * c) + a, ("ADD", ("absdiff", ("mul", ("tri", I(1)), I(2)), ("mul", I(3), I(3))), I(1))),
    # a loop or a condition is needed (no straight-line reference)
    "hfact": (0, ["mul"], lambda r, b, m: (r.randint(6, 8) if b else r.randint(0, 5),), lambda m, n: __import__("math").factorial(n), None),
    "hpow": (0, ["mul"], lambda r, b, m: (N(r, b, 0, 4, 9), r.randint(5, 7) if b else r.randint(0, 4)), lambda m, a, n: a ** n, None),
    "hgcd": (0, ["rem"], lambda r, b, m: (N(r, b, 1, 12, 60), N(r, b, 1, 12, 60)), lambda m, a, b: gcd(a, b), None),
    "hcond": (0, ["mul", "tri"], abc(5, 5, 5), lambda m, a, b, c: a * c if a < b else tri(b), None),
    "hsumtri": (0, ["tri"], lambda r, b, m: (r.randint(8, 20) if b else r.randint(0, 7),), lambda m, n: sum(tri(i) for i in range(n + 1)), None),
    "hhopif": (0, ["hop"], sab(), lambda m, s, a, b: hop(m, s, a) if a < b else s + b, None)}
for n, (d, need, draw, f, ref) in D.items():
    def g(r, big, draw=draw, f=f):
        m = A.mem(r, big)
        a = draw(r, big, m)
        return a, m, f(m, *a)
    M.TASKS[n], A.TASKDEF[n] = (g, 4, True), (need, g)


TD = open(HERE + "/compose001_topdown.py").read()
exec(compile(TD[TD.index("def terms"):TD.index("out, seed =")], "topdown", "exec"), G)


def topdown(sp, n_terms):
    for n in range(1, CAP + 1):
        for t in G["terms"](sp, n):
            n_terms[0] += 1
            if n_terms[0] > G["CHOICES"]:
                raise G["Stop"]("out_of_budget: terms")
            if sp.steps > G["STEPS"]:
                raise G["Stop"]("out_of_budget: steps")
            if not n_terms[0] % 1024 and time.time() - sp.t0 > G["SECS"]:
                raise G["Stop"]("wall clock")
            if all(G["value"](sp, t, e) == sp.target[e] for e in range(sp.n)):
                return G["plain"](t)


def sub(full, idx, caps):
    sp = G["Space"]([full.ex[i] for i in idx], caps)
    sp.choices, sp.steps, sp.t0 = full.choices, full.steps, full.t0
    return sp


def growing(sp, caps, row):
    """Dedup over a growing set of examples; it starts with four, spread over the pool's sizes."""
    idx, n = [i * (sp.n - 1) // 3 for i in range(4)], 0
    by = {c["name"]: c for c in caps}

    def val(t, e):
        if t[0] == "in":
            return next(v for r, v in sp.ex[e]["inputs"] if r == t[1])
        if t[0] == "const":
            return t[1]
        a = tuple(val(x, e) for x in t[1:])
        if None in a:
            return None
        if t[0] == "ADD":
            return a[0] + a[1]
        if t[0] == "SUB":
            return a[0] - a[1]
        if t[0] == "LOAD":
            m = sp.ex[e]["memory"]
            return m[a[0]] if 0 <= a[0] < len(m) else None
        out, s = sp.call(by[t[0]], a, e)
        sp.steps += s
        return out
    while True:
        n += 1
        s = sub(sp, idx, caps)
        try:
            term, st = G["search"](s, "dedup", CAP)
        finally:
            sp.choices, sp.steps = s.choices, s.steps
            row["restarts"], row["examples"] = n - 1, len(idx)
        if term is None:
            row["levels"] = st
            return None
        bad = None
        for e in range(sp.n):
            sp.choices += 1
            if val(term, e) != sp.target[e]:
                bad = e
                break
        if bad is None:
            row["levels"] = st
            return term
        idx.append(bad)


def run(task, seed, caps, arm, frac=1.0):
    G["CHOICES"], G["STEPS"], G["SECS"] = int(30_000_000 * frac), int(1e10 * frac), SECS * frac
    sp, row, nt = G["Space"](A.pool_of(task, seed), caps), dict(task=task, depth=D[task][0], seed=seed, arm=arm, frac=frac, offered=len(caps)), [0]
    t0, term = time.time(), None
    if arm == "native":
        store = {}
        for c in caps:
            store.update(c["store"])
        M.SECS = SECS * frac if frac == 1 else int(SECS * frac)
        M.SECS = int(M.SECS)
        r = M.acquire(task, f"new:{seed}", store, [c["id"] for c in caps], 5 if D[task][0] == 5 else 4,
                      dict(max_steps_per_query=int(1e10 * frac), max_expansions_per_query=int(3e7 * frac)))
        row.update(found=r["found"], status="found" if r["found"] else (r.get("error") or [q["status"] for q in r["queries"]][-1]), cost=M.cost(r),
                   nodes=[(q["nodes"], q["status"]) for q in r["queries"]][-4:])
        if r["found"]:
            row["program"] = r["program"]["nodes"]
            g = M.judge(task, r["program"], f"held:{seed}")
            row.update(judged=g, success=g["exact"] == g["held"])
    else:
        try:
            if arm == "topdown":
                term = topdown(sp, nt)
            elif arm == "growing":
                term = growing(sp, caps, row)
            else:
                term, row["levels"] = G["search"](sp, arm, CAP)
            row.update(found=term is not None, status="found" if term else "exhausted")
        except G["Stop"] as e:
            row.update(found=False, status=str(e))
        row.update(choices=nt[0] if arm == "topdown" else sp.choices, applications=sp.choices, steps=sp.steps)
        if term and term[0] not in ("in", "const"):
            p, used = G["program"](term, caps)
            g = M.judge(task, p, f"held:{seed}")
            row.update(term=repr(term), judged=g, success=g["exact"] == g["held"], used=used, size=len(p["nodes"]))
    row["secs"] = round(time.time() - t0, 1)
    return row


def main():
    out, seed, arms = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
    tasks = list(D) if sys.argv[4] == "every" else sys.argv[4].split(",")
    everything = len(sys.argv) > 5 and sys.argv[5] == "all"
    res = dict(argv=sys.argv, secs=SECS, cap=CAP, libraries=[], rows=[], feasible={})
    names = list(A.DISTRACT)
    __import__("random").Random(f"a001:lib:{seed}").shuffle(names)
    lib = A.build(seed, A.RELEVANT + (names[:59] if everything else []), res, threading.Lock())
    missing = set(A.RELEVANT) - {c["name"] for c in lib}
    print("library", len(lib), "missing", missing, flush=True)
    for t in tasks:
        ref, caps = D[t][4], [c for c in lib if c["name"] in D[t][1]]
        if ref:
            p, _ = G["program"](ref, caps)
            train = M.draws(t, f"new:{seed}", 40)
            g = M.judge(t, p, f"held:{seed}")
            res["feasible"][t] = dict(train=sum(M.execute(p, e["inputs"], e["memory"], 4097, [0]) == e["output"] for e in train), held=g["exact"], of=g["held"])
            print("feasible", t, res["feasible"][t], flush=True)
    for t in tasks:
        for arm in arms:
            a, _, fr = arm.partition("@")
            r = run(t, seed, lib if everything else [c for c in lib if c["name"] in D[t][1]], a, dict(third=1 / 3, rest=2 / 3).get(fr, 1.0))
            r["arm"] = arm
            res["rows"].append(r)
            print(t, arm, r["status"], "exact", r.get("success"), (r.get("judged") or {}).get("exact"), "choices", r.get("choices", r.get("cost")), r["secs"], r.get("term"), r.get("restarts"), flush=True)
            json.dump(res, open(out, "w"))


main()
