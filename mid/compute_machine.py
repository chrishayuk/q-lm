"""MID-COMPUTE machine, tasks and teacher traces: no learner and no learning library here.

Shared by the primary arm (mid/compute_rules.py: rules acquired by counting and search) and the
comparator arms (mid/compute001.py). See compute001.py's docstring for the machine and the tasks.
"""
import json, math, random, sys, time
from collections import Counter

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
        elif op == "DIV": v = (x - x % abs(y)) // y if y else None        # Euclidean (standard of 2026-12-06): x = q*y + r, 0 <= r < |y|
        elif op == "MOD": v = x % abs(y) if y else None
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



TRAIN = dict(rep_add=(1, 5), fact=(1, 6), gcd=(1, 30), max=(2, 5), hop=(1, 3))
TESTS = dict(rep_add=[("train-range", 1, 5), ("100-1000", 100, 1000)],
             fact=[("train-range", 1, 6), ("20-100", 20, 100)],
             gcd=[("train-range", 1, 30), ("1e3-1e6", 10**3, 10**6), ("1e9-1e12", 10**9, 10**12)],
             max=[("train-range", 2, 5), ("len 20", 20, 20), ("len 100", 100, 100)],
             hop=[("train-range", 1, 3), ("10-100", 10, 100)])


