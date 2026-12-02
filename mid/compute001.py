"""MID-COMPUTE-001: can one shared learned controller operate a minimal exact machine?

SUPPLIED (the machine): 8 integer registers R0..R7 (R6 = 0 and R7 = 1 are constant inputs, like a
zero and a one on the input tape), a read-only memory M, and exact operations
    ADD SUB MUL DIV(floor) MOD   dst <- a op b          (registers)
    LOAD                         dst <- M[a]
    HALT
plus a step budget. Nothing else: no loops, no conditionals, no algorithms, no task rules.

LEARNED (the controller): at every step, which action (op, dst, a, b) or HALT. One controller is
shared by all tasks; it sees a task id, its previous action, and one of three OBSERVATIONS (arms):
COMPARATOR ARMS (AGENTS.md): the classifier controllers here are labelled experimental comparators
for the primary arm (mid/compute_rules.py). The MLP arms ("cmp-mlp", "raw-mlp") are neural
comparators, excluded from the Q-LM architecture; they never feed a Q-LM model. The logistic arms
are log-linear (permitted mechanisms) but are still comparators here.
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

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier  # neural COMPARATOR only (AGENTS.md)

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from compute_machine import (HALT, NR, ONE, TASKS, TESTS, TRAIN, Z, Machine, act_key, make,  # noqa: E402,F401
                             obs, teacher, teacher_steps, traces, unkey)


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
