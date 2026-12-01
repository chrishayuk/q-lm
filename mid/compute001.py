"""MID-COMPUTE-001: can one shared learned controller operate a minimal exact machine?

SUPPLIED (the machine): 8 integer registers R0..R7 (R6 = 0 and R7 = 1 are constant inputs, like a
zero and a one on the input tape), a read-only memory M, and exact operations
    ADD SUB MUL DIV(floor) MOD   dst <- a op b          (registers)
    LOAD                         dst <- M[a]
    HALT
plus a step budget. Nothing else: no loops, no conditionals, no algorithms, no task rules.

LEARNED (the controller): at every step, which action (op, dst, a, b) or HALT. One controller is
shared by all tasks; it sees a task id, its previous action, and one of three OBSERVATIONS (arms):
    cmp   the order relation (<, =, >) between every pair of registers (magnitude-free)
    raw   the register values themselves (log-scaled): a conventional learned controller
    prev  nothing about the registers (task id and previous action only): can only replay a
          memorised action sequence
Supervision: execution traces (behaviour cloning). Input/output-only learning is NOT done here.

Tasks (teacher traces exist only as training data; the controller is never given them as code):
    rep_add   R0 = n*k by repeated addition           train n 1-5        test n 100-1000
    fact      R0 = n!                                  train n 1-6        test n 20-100
    gcd       R0 = gcd(a, b) by Euclid's remainders     train a,b <= 30    test a,b up to 1e12
    max       R0 = max of a list in memory (branching)  train len 2-5      test len 100
    hop       R0 = node reached after k pointer hops    train k 1-3        test k 10-100

    python3 mid/compute001.py OUT.json
"""
import json, math, random, sys, time
from collections import Counter
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

OPS = ("ADD", "SUB", "MUL", "DIV", "MOD", "LOAD")
NR, Z, ONE = 8, 6, 7
TASKS = ("rep_add", "fact", "gcd", "max", "hop")
HALT = ("HALT", 0, 0, 0)


class Machine:
    def __init__(self, regs, mem=()):
        self.r = list(regs) + [0] * (NR - len(regs)); self.r[Z], self.r[ONE] = 0, 1
        self.m = list(mem)

    def step(self, act):
        op, d, a, b = act
        x, y = self.r[a], self.r[b]
        if op == "ADD": v = x + y
        elif op == "SUB": v = x - y
        elif op == "MUL": v = x * y
        elif op == "DIV": v = x // y if y else None
        elif op == "MOD": v = x % y if y else None
        elif op == "LOAD": v = self.m[x] if 0 <= x < len(self.m) else None
        else: raise ValueError(op)
        if v is None:
            raise ArithmeticError(op)
        if d not in (Z, ONE):
            self.r[d] = v


# ------------------------------------------------------------------ tasks: inputs, answers, teacher traces
def make(task, rng, lo, hi):
    if task == "rep_add":
        n, k = rng.randint(lo, hi), rng.randint(1, 9)
        return dict(regs=[0, n, k], mem=[], ans=n * k)
    if task == "fact":
        n = rng.randint(lo, hi)
        return dict(regs=[1, n], mem=[], ans=math.factorial(n))
    if task == "gcd":
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        return dict(regs=[a, b], mem=[], ans=math.gcd(a, b))
    if task == "max":
        L = rng.randint(lo, hi); xs = [rng.randint(1, 99) for _ in range(L)]
        return dict(regs=[0, 0, L], mem=xs, ans=max(xs))
    if task == "hop":
        k = rng.randint(lo, hi); N = max(8, 2 * k); nxt = list(range(N)); rng.shuffle(nxt)
        s = rng.randrange(N); v = s
        for _ in range(k):
            v = nxt[v]
        return dict(regs=[s, k], mem=nxt, ans=v)


def teacher(task, M):
    """Yields the teacher's action for the machine's current state (training data only)."""
    r = M.r
    prev = None
    while True:
        if task == "rep_add":
            a = HALT if r[1] == 0 and prev != ("ADD", 0, 0, 2) else ("ADD", 0, 0, 2) if prev in (None, ("SUB", 1, 1, ONE)) else ("SUB", 1, 1, ONE)
        elif task == "fact":
            a = HALT if r[1] == 0 and prev != ("MUL", 0, 0, 1) else ("MUL", 0, 0, 1) if prev in (None, ("SUB", 1, 1, ONE)) else ("SUB", 1, 1, ONE)
        elif task == "gcd":
            if prev in (None, ("ADD", 1, 2, Z)):
                a = HALT if r[1] == 0 else ("MOD", 2, 0, 1)
            elif prev == ("MOD", 2, 0, 1):
                a = ("ADD", 0, 1, Z)
            else:
                a = ("ADD", 1, 2, Z)
        elif task == "max":
            if prev in (None, ("ADD", 1, 1, ONE)):
                a = HALT if r[1] == r[2] else ("LOAD", 3, 1, 0)
            elif prev == ("LOAD", 3, 1, 0):
                a = ("ADD", 0, 3, Z) if r[3] > r[0] else ("ADD", 1, 1, ONE)
            else:
                a = ("ADD", 1, 1, ONE)
        elif task == "hop":
            a = HALT if r[1] == 0 and prev != ("LOAD", 0, 0, 0) else ("LOAD", 0, 0, 0) if prev in (None, ("SUB", 1, 1, ONE)) else ("SUB", 1, 1, ONE)
        yield a
        if a == HALT:
            return
        prev = a


# ------------------------------------------------------------------ controller observations (generic)
def obs(kind, task, r, prev):
    f = {f"task={task}": 1, f"prev={prev}": 1}
    if kind == "cmp":
        for i in range(NR):
            for j in range(i + 1, NR):
                f[f"{i}{'<' if r[i] < r[j] else '=' if r[i] == r[j] else '>'}{j}"] = 1
    elif kind == "raw":
        for i in range(NR):
            f[f"r{i}"] = math.copysign(math.log1p(abs(r[i])), r[i]) if r[i] else 0.0
    return f


def act_key(a):
    return "|".join(map(str, a))


def unkey(s):
    op, d, a, b = s.split("|"); return (op, int(d), int(a), int(b))


def traces(rng, ranges, n_per):
    X, y = [], []
    for task in TASKS:
        lo, hi = ranges[task]
        for _ in range(n_per):
            ex = make(task, rng, lo, hi); M = Machine(ex["regs"], ex["mem"]); prev = None
            for a in teacher(task, M):
                X.append((task, list(M.r), prev)); y.append(act_key(a))
                if a == HALT:
                    break
                M.step(a); prev = act_key(a)
            assert M.r[0] == ex["ans"], (task, ex)
    return X, y


def teacher_steps(task, ex):
    M = Machine(ex["regs"], ex["mem"]); n = 0
    for a in teacher(task, M):
        n += 1
        if a == HALT:
            return n
        M.step(a)


class Controller:
    def __init__(self, kind, model):
        self.kind, self.model = kind, model

    def fit(self, X, y):
        self.dv = DictVectorizer()
        F = self.dv.fit_transform([obs(self.kind, t, r, p) for t, r, p in X])
        self.clf = (LogisticRegression(C=10.0, max_iter=3000) if self.model == "lr" else
                    MLPClassifier(hidden_layer_sizes=(64,), max_iter=800, random_state=0)).fit(F, y)
        self.cache = {}
        return self

    def act(self, task, r, prev):
        f = obs(self.kind, task, r, prev)
        key = (task, prev, tuple(sorted(f.items()))) if self.kind != "raw" else None
        if key is not None and key in self.cache:
            return self.cache[key]
        a = unkey(self.clf.predict(self.dv.transform([f]))[0])
        if key is not None:
            self.cache[key] = a
        return a

    def run(self, task, ex, budget):
        M = Machine(ex["regs"], ex["mem"]); prev = None
        for t in range(budget):
            a = self.act(task, M.r, prev)
            if a == HALT:
                return dict(ans=M.r[0], steps=t + 1, halted=True)
            try:
                M.step(a)
            except ArithmeticError:
                return dict(ans=None, steps=t + 1, halted=False, error="arith")
            prev = act_key(a)
        return dict(ans=M.r[0], steps=budget, halted=False, error="budget")


TRAIN = dict(rep_add=(1, 5), fact=(1, 6), gcd=(1, 30), max=(2, 5), hop=(1, 3))
TESTS = dict(rep_add=[("train-range", 1, 5), ("100-1000", 100, 1000)],
             fact=[("train-range", 1, 6), ("20-100", 20, 100)],
             gcd=[("train-range", 1, 30), ("1e3-1e6", 10**3, 10**6), ("1e9-1e12", 10**9, 10**12)],
             max=[("train-range", 2, 5), ("len 20", 20, 20), ("len 100", 100, 100)],
             hop=[("train-range", 1, 3), ("10-100", 10, 100)])


def main():
    out = sys.argv[1]
    res = dict(argv=sys.argv, rows=[], train=TRAIN)
    arms = [("cmp", "lr"), ("cmp", "mlp"), ("raw", "lr"), ("raw", "mlp"), ("prev", "lr")]
    t0 = time.time()
    for seed in range(3):
        X, y = traces(random.Random(f"c001-train:{seed}"), TRAIN, 40)
        for kind, model in arms:
            C = Controller(kind, model).fit(X, y)
            for task in TASKS:
                for name, lo, hi in TESTS[task]:
                    rng = random.Random(f"c001-test:{seed}:{task}:{name}")
                    c = Counter(); n = 20
                    for _ in range(n):
                        ex = make(task, rng, lo, hi)
                        ts = teacher_steps(task, ex)
                        r = C.run(task, ex, budget=4 * ts + 20)
                        c["exact"] += r["ans"] == ex["ans"] and r["halted"]
                        c["halted"] += r["halted"]
                        c["halt_on_time"] += r["halted"] and r["steps"] == ts
                        c[r.get("error", "ok")] += 1
                    res["rows"].append(dict(seed=seed, obs=kind, model=model, task=task, test=name,
                                            **{k: v / n for k, v in c.items()}))
            print(f"seed {seed} {kind}-{model} {time.time() - t0:.0f}s", flush=True)
            json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
