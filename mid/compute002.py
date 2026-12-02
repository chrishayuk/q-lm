"""MID-COMPUTE-002: rules that survive counterfactual register states.

MID-COMPUTE-001's rule learner accepted coincidental conditions: halt tests such as "R1 = R2"
(R2 unused, always 0) instead of "R1 = 0" (the constant register R6). They are right on every
example in which unused registers are 0, and wrong otherwise.

Here every register a task's teacher never reads or writes (other than the constants R6 = 0 and
R7 = 1) starts at a random value, in the fitting traces (domain-preserving: the teacher's
computation is unchanged) and in a counterfactual test set. The learner is unchanged
(mid/compute_rules.py: counting and search, held-back acceptance). Compared:
    rules-001   rules induced from MID-COMPUTE-001's traces (unused registers 0)
    rules-002   rules induced from counterfactual traces
each tested on the standard tests (unused registers 0) and on counterfactual tests (unused
registers random in [-RANGE, RANGE], a different seed from training).

    python3 mid/compute002.py OUT.json
"""
import json, random, sys, time
from collections import Counter

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from compute_machine import (HALT, NR, ONE, TASKS, TESTS, TRAIN, Z, Machine, act_key, make,  # noqa: E402
                             teacher, teacher_steps, traces, unkey)
from compute_rules import Rules  # noqa: E402

RANGE = 50


def used_registers(task):
    """Registers the task's teacher reads or writes, from its traces on training-range inputs."""
    used = set()
    rng = random.Random(f"used:{task}")
    lo, hi = TRAIN[task]
    for _ in range(40):
        ex = make(task, rng, lo, hi)
        M = Machine(ex["regs"], ex["mem"])
        used |= set(range(len(ex["regs"])))  # inputs
        for a in teacher(task, M):
            if a == HALT:
                break
            op, d, x, y = a
            used |= {d, x} | ({y} if op != "LOAD" else set())
            M.step(a)
    return used - {Z, ONE}


USED = {t: used_registers(t) for t in TASKS}


def counterfactual(task, ex, rng):
    regs = list(ex["regs"]) + [0] * (NR - len(ex["regs"]))
    for i in range(NR):
        if i not in USED[task] and i not in (Z, ONE):
            regs[i] = rng.randint(-RANGE, RANGE)
    return dict(ex, regs=regs)


def cf_traces(rng, ranges, n_per):
    """As compute_machine.traces, but with unused registers randomised (teacher unchanged)."""
    X, y = [], []
    for task in TASKS:
        lo, hi = ranges[task]
        for _ in range(n_per):
            ex = counterfactual(task, make(task, rng, lo, hi), rng)
            M = Machine(ex["regs"], ex["mem"]); prev = None
            for a in teacher(task, M):
                X.append((task, list(M.r), prev)); y.append(act_key(a))
                if a == HALT:
                    break
                M.step(a); prev = act_key(a)
            assert M.r[0] == ex["ans"], (task, ex)
    return X, y


def evaluate(R, seed, cf):
    rows = []
    for task in TASKS:
        for name, lo, hi in TESTS[task]:
            rng = random.Random(f"c001-test:{seed}:{task}:{name}")
            crng = random.Random(f"c002-cf-test:{seed}:{task}:{name}")
            c = Counter(); n = 20
            for _ in range(n):
                ex = make(task, rng, lo, hi)
                ts = teacher_steps(task, ex)
                if cf:
                    ex = counterfactual(task, ex, crng)
                r = R.run(task, ex, budget=4 * ts + 20)
                c["exact"] += r["ans"] == ex["ans"] and r["halted"]
                c[r.get("error", "ok")] += 1
            rows.append(dict(task=task, test=name, **{k: v / n for k, v in c.items()}))
    return rows


def main():
    out = sys.argv[1]
    res = dict(argv=sys.argv, used={t: sorted(v) for t, v in USED.items()}, range=RANGE, rows=[], rules={})
    t0 = time.time()
    for seed in range(3):
        arms = {
            "rules-001": Rules().fit(*traces(random.Random(f"c001-train:{seed}"), TRAIN, 40)),
            "rules-002": Rules().fit(*cf_traces(random.Random(f"c002-train:{seed}"), TRAIN, 40)),
        }
        for name, R in arms.items():
            res["rules"][f"{name}:{seed}"] = R.report
            for cf in (False, True):
                for row in evaluate(R, seed, cf):
                    res["rows"].append(dict(seed=seed, arm=name, tests="counterfactual" if cf else "standard", **row))
        print(f"seed {seed} {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
