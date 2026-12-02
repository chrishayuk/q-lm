"""MID-COMPUTE-001, primary arm: transition rules acquired by counting and search (no neural network,
no gradient), in the manner of Q-LM v3.3/v3.4 (v3/policy.py), on the exact machine of compute001.py.

The v3.3 policy was: a CONDITION (a learned relation with few values) and a TABLE from each value to
an action, chosen by exhaustive search, ranked by training examples reproduced, accepted on a
held-back tenth. Here:
- a condition is the order relation between two registers (values <, =, >), or a pair of them
  (9 values) when no single one reproduces every fitting transition;
- a table maps each condition value to a machine action (op, dst, a, b) or HALT; each entry is the
  action most often taken in that cell (counting);
- one rule is induced per (task, control state), where the control state is the previous action
  (the machine's last instruction: SUPPLIED, like a program counter);
- the best rule reproduces most fitting transitions, then uses the fewest table entries, then the
  simplest condition; it is ACCEPTED only if it reproduces every held-back transition, else the
  context has no rule and the machine halts there (counted as a failure, not hidden).
The rules are printed: the learned program is the rule set, inspectable and editable.

    python3 mid/compute_rules.py OUT.json
"""
import itertools, json, random, sys, time
from collections import Counter, defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from compute_machine import (HALT, NR, ONE, TASKS, TESTS, TRAIN, Z, Machine, act_key, make,  # noqa: E402
                        teacher_steps, traces, unkey)

PAIRS = [(i, j) for i in range(NR) for j in range(i + 1, NR)]
NAMES = {Z: "0", ONE: "1"}


def rel(r, i, j):
    return "<" if r[i] < r[j] else "=" if r[i] == r[j] else ">"


def rname(i):
    return NAMES.get(i, f"R{i}")


def fit_table(exs, cond):
    cells = defaultdict(Counter)
    for r, a in exs:
        cells[tuple(rel(r, i, j) for i, j in cond)][a] += 1
    table = {k: c.most_common(1)[0][0] for k, c in cells.items()}
    ok = sum(c[table[k]] for k, c in cells.items())
    return table, ok


def induce(exs):
    """exs: [(registers, action_key)]. Returns (cond, table, fit_ok, n_fit, held_ok, n_held)."""
    idx = list(range(len(exs)))
    held = set(idx[::10])
    fit = [exs[i] for i in idx if i not in held]
    hold = [exs[i] for i in idx if i in held]
    if len({a for _, a in exs}) == 1:  # one action whatever the state: no condition needed
        return (), {(): exs[0][1]}, len(fit), len(fit), len(hold), len(hold)
    best = None
    for size in (1, 2):
        for cond in itertools.combinations(PAIRS, size):
            table, ok = fit_table(fit, cond)
            key = (ok, -len(set(table.values())), -len(table), -size)
            if best is None or key > best[0]:
                best = (key, cond, table, ok)
        if best[3] == len(fit):
            break  # a smaller condition reproducing everything wins
    _, cond, table, ok = best
    hok = sum(table.get(tuple(rel(r, i, j) for i, j in cond)) == a for r, a in hold)
    return cond, table, ok, len(fit), hok, len(hold)


def show(task, prev, cond, table):
    lines = []
    for vals, a in sorted(table.items()):
        c = " and ".join(f"{rname(i)} {v} {rname(j)}" for (i, j), v in zip(cond, vals)) or "always"
        op, d, x, y = unkey(a)
        act = "HALT" if op == "HALT" else (f"R{d} := M[{rname(x)}]" if op == "LOAD" else f"R{d} := {op}({rname(x)}, {rname(y)})")
        lines.append(f"  [{task}] after {prev or 'start'}: if {c}: {act}")
    return lines


class Rules:
    def fit(self, X, y):
        groups = defaultdict(list)
        for (task, r, prev), a in zip(X, y):
            groups[(task, prev)].append((r, a))
        self.rules, self.report = {}, []
        for (task, prev), exs in sorted(groups.items(), key=lambda t: (t[0][0], str(t[0][1]))):
            cond, table, ok, n, hok, hn = induce(exs)
            accepted = hok == hn
            self.report.append(dict(task=task, prev=prev, cond=[[rname(i), rname(j)] for i, j in cond],
                                    fit=f"{ok}/{n}", held=f"{hok}/{hn}", accepted=accepted,
                                    text=show(task, prev, cond, table)))
            if accepted:
                self.rules[(task, prev)] = (cond, table)
        return self

    def run(self, task, ex, budget, on_step=None):
        """on_step(registers) is called after every executed action, HALT included (observation
        only: it cannot change the run)."""
        M = Machine(ex["regs"], ex["mem"]); prev = None
        for t in range(budget):
            rule = self.rules.get((task, prev))
            if rule is None:
                return dict(ans=None, steps=t + 1, halted=False, error="no-rule")
            cond, table = rule
            a = table.get(tuple(rel(M.r, i, j) for i, j in cond))
            if a is None:
                return dict(ans=None, steps=t + 1, halted=False, error="unseen-cell")
            a = unkey(a)
            if a == HALT:
                if on_step:
                    on_step(list(M.r))
                return dict(ans=M.r[0], steps=t + 1, halted=True)
            try:
                M.step(a)
            except ArithmeticError:
                return dict(ans=None, steps=t + 1, halted=False, error="arith")
            if on_step:
                on_step(list(M.r))
            prev = act_key(a)
        return dict(ans=M.r[0], steps=budget, halted=False, error="budget")


def main():
    out = sys.argv[1]
    res = dict(argv=sys.argv, rows=[], rules=[])
    t0 = time.time()
    for seed in range(3):
        X, y = traces(random.Random(f"c001-train:{seed}"), TRAIN, 40)  # the same traces as the baselines
        R = Rules().fit(X, y)
        res["rules"].append(R.report)
        for task in TASKS:
            for name, lo, hi in TESTS[task]:
                rng = random.Random(f"c001-test:{seed}:{task}:{name}")
                c = Counter(); n = 20
                for _ in range(n):
                    ex = make(task, rng, lo, hi)
                    ts = teacher_steps(task, ex)
                    r = R.run(task, ex, budget=4 * ts + 20)
                    c["exact"] += r["ans"] == ex["ans"] and r["halted"]
                    c["halted"] += r["halted"]
                    c["halt_on_time"] += r["halted"] and r["steps"] == ts
                    c[r.get("error", "ok")] += 1
                res["rows"].append(dict(seed=seed, obs="rules", model="induced", task=task, test=name,
                                        **{k: v / n for k, v in c.items()}))
        print(f"seed {seed} {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(out, "w"), indent=0)
    for rep in res["rules"][0]:
        print(f"{rep['task']:8s} after {str(rep['prev']):16s} fit {rep['fit']:>8s} held {rep['held']:>6s} {'ACCEPTED' if rep['accepted'] else 'rejected'}")
        print("\n".join(rep["text"]))


if __name__ == "__main__":
    main()
