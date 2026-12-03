"""MID-COMPOSE-001 control (development): terms by value WITHOUT keeping intermediate values: every term of exactly n calls is
built and evaluated from its leaves each time, on one training example after another, stopping at the first wrong one.
Same term language, operations, examples and budget as compose001's `tree`; only reuse differs.
    QLM_SYNTH=... python3 mid/compose001_topdown.py OUT.json seed"""
import itertools, json, sys, threading, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import address001 as A
src = open(__file__.rsplit("/", 1)[0] + "/compose001.py").read().rsplit("\nmain()", 1)[0]
G = dict(__file__=__file__, __name__="c")
exec(compile(src, "compose001.py", "exec"), G)
Space, Stop, STEPS, CHOICES, SECS = G["Space"], G["Stop"], G["STEPS"], G["CHOICES"], G["SECS"]


def terms(sp, n):
    """Every term of exactly n applications, as a generator; nothing evaluated."""
    if n == 0:
        for v, t in sp.leaves:
            yield t
        return
    for op, k in sp.ops:
        for sizes in itertools.product(range(n), repeat=k):
            if sum(sizes) == n - 1:
                for a in itertools.product(*[list(terms(sp, s)) if s == 0 else Lazy(sp, s) for s in sizes]):
                    yield (op, *a)


class Lazy:
    def __init__(self, sp, s):
        self.sp, self.s = sp, s

    def __iter__(self):
        return terms(self.sp, self.s)


def value(sp, t, e):
    if t[0] == "in":
        return next(v for r, v in sp.ex[e]["inputs"] if r == t[1])
    if t[0] == "const":
        return t[1]
    a = [value(sp, x, e) for x in t[1:]]
    if None in a:
        return None
    sp.choices += 1                                  # one application, charged every time it is executed
    sp.steps += 1
    if t[0] == "ADD":
        return a[0] + a[1]
    if t[0] == "SUB":
        return a[0] - a[1]
    if t[0] == "LOAD":
        m = sp.ex[e]["memory"]
        return m[a[0]] if 0 <= a[0] < len(m) else None
    v, s = sp.call(t[0], tuple(a), e)
    sp.steps += s
    return v


def plain(t):
    return t if t[0] in ("in", "const") else (t[0] if isinstance(t[0], str) else t[0]["name"], *map(plain, t[1:]))


out, seed = sys.argv[1], int(sys.argv[2])
res = dict(libraries=[], rows=[])
lib = A.build(seed, A.RELEVANT, res, threading.Lock())
for task in G["DEV"]:
    caps = [c for c in lib if c["name"] in A.TASKDEF[task][0]]
    sp, t0, n_terms = Space(A.pool_of(task, seed), caps), time.time(), 0
    row = dict(task=task, found=False, status="exhausted")
    try:
        for n in range(1, 5):
            for t in terms(sp, n):
                n_terms += 1
                # `terms` counts whole candidate programs: the native budget's unit nearest to a choice
                if n_terms > CHOICES:
                    raise Stop("out_of_budget: terms")
                if sp.steps > STEPS:
                    raise Stop("out_of_budget: steps")
                if not n_terms % 4096 and time.time() - t0 > SECS:
                    raise Stop("wall clock")
                if all(value(sp, t, e) == sp.target[e] for e in range(sp.n)):
                    p, used = G["program"](plain(t), caps)
                    g = G["M"].judge(task, p, f"held:{seed}")
                    row.update(found=True, status="found", calls=n, term=repr(plain(t)), judged=g, success=g["exact"] == g["held"])
                    raise Stop("found")
    except Stop as s:
        row["status"] = str(s)
    row.update(terms=n_terms, applications=sp.choices, steps=sp.steps, secs=round(time.time() - t0, 1))
    res["rows"].append(row)
    print(row, flush=True)
    json.dump(res, open(out, "w"), indent=1)
