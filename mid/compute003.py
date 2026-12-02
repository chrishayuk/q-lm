"""MID-COMPUTE-003: generalising acquired rules to condition cases never observed, by competing
hypotheses and discriminating examples (no special case for any task, no neural network).

The rule learner of compute_rules.py fills a rule's table only with cells it has observed. A cell
never observed (e.g. "loaded value = current maximum") has no action, and execution stops there.

GENERALISATION (generic): for every accepted rule with unobserved cells, the candidate fills give
each unobserved cell the action of one of that rule's OBSERVED cells (no new actions are invented).
A hypothesis is one choice per unobserved cell, across all rules of the task.

Arms (same induced rules, same tests):
    none        unobserved cells stay empty (MID-COMPUTE-001/002 behaviour)
    merge       indiscriminate merging: each unobserved cell takes the action of its most frequently
                observed neighbour in the order < = > (no evidence consulted)
    active      keep all hypotheses; sample inputs from the task's input domain (the learner's own
                small inputs, equality allowed); run every surviving hypothesis; only when they
                DISAGREE on the output, query the oracle for that input's correct final answer
                (input/output only, counted) and eliminate inconsistent hypotheses. Stop when one
                survives, or when survivors agree on STOP_AGREE consecutive inputs (empirically
                equivalent on the sampled domain: either is kept), or when none survives (the cell
                stays empty: an unsupported generalisation is rejected).
    random      control: the same oracle, queried on randomly sampled inputs whether or not the
                hypotheses disagree, until one hypothesis survives or every survivor is consistent
                with QUERY_CAP queries; reports the queries spent.
The oracle is the task's reference input/output function (the teacher's final answer only, never
its trace). Its use is counted per arm.

Tasks: MID-COMPUTE-001's list maximum, plus three list tasks where training never shows the
"equal" case and where merging is NOT harmless:
    count_ge   R0 := #{x in list : x >= t}   ("=" must behave like ">")
    count_gt   R0 := #{x in list : x > t}    ("=" must behave like "<")
    count_eq   R0 := #{x in list : x == t}   ("=" needs an action no observed cell has: abstain)
Fitting traces use MID-COMPUTE-002's counterfactual unused registers. Validation is held back by
whole traces (every 10th trace), not by transitions.

    python3 mid/compute003.py OUT.json [boosted|natural]   (the learner's own input domain)
"""
import itertools, json, random, sys, time
from collections import Counter, defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from compute_machine import HALT, NR, ONE, Z, Machine, act_key, unkey  # noqa: E402
from compute_rules import fit_table, rel, show  # noqa: E402

RANGE = 50
VERIFY_N = 10
STOP_AGREE = 200
QUERY_CAP = 200
ORDER = ("<", "=", ">")
TASKS3 = ("max", "count_ge", "count_gt", "count_eq")
USED = {"max": {0, 1, 2, 3}, "count_ge": {0, 1, 2, 3, 4}, "count_gt": {0, 1, 2, 3, 4}, "count_eq": {0, 1, 2, 3, 4}}
COND = {"count_ge": lambda x, t: x >= t, "count_gt": lambda x, t: x > t, "count_eq": lambda x, t: x == t}


# The learner's own input domain: "natural" draws values uniformly (equality with the threshold or
# running maximum is rare); "boosted" plants an equality in half the inputs. Tests always use
# boosted inputs so the equal case is exercised.
LEARNER_DOMAIN = "boosted"


def make3(task, rng, L, allow_equal, boost=True):
    t = rng.randint(20, 80)
    xs = []
    while len(xs) < L:
        x = rng.randint(1, 99)
        if allow_equal or x != t:
            xs.append(x)
    if allow_equal and boost and xs and rng.random() < 0.5:
        xs[rng.randrange(L)] = t  # make equality reasonably frequent in the domain
    if task == "max":
        regs, ans = [0, 0, L], max(xs)
        if not allow_equal:  # keep "loaded == current max" out of training: distinct, no repeats of the max
            pass
    else:
        regs, ans = [0, 0, L, 0, t], sum(COND[task](x, t) for x in xs)
    regs = regs + [0] * (NR - len(regs))
    regs[Z], regs[ONE] = 0, 1
    for i in range(NR):
        if i not in USED[task] and i not in (Z, ONE):
            regs[i] = rng.randint(-RANGE, RANGE)
    return dict(regs=regs, mem=xs, ans=ans)


def teacher3(task, M):
    r, prev = M.r, None
    while True:
        if prev in (None, ("ADD", 1, 1, ONE)):
            a = HALT if r[1] == r[2] else ("LOAD", 3, 1, 0)
        elif prev == ("LOAD", 3, 1, 0):
            if task == "max":
                a = ("ADD", 0, 3, Z) if r[3] > r[0] else ("ADD", 1, 1, ONE)
            else:
                a = ("ADD", 0, 0, ONE) if COND[task](r[3], r[4]) else ("ADD", 1, 1, ONE)
        else:
            a = ("ADD", 1, 1, ONE)
        yield a
        if a == HALT:
            return
        prev = a


def oracle(task, ex):
    """Final answer only (input/output), from the reference function."""
    return ex["ans"]


def traces3(rng, task, n, L_range, allow_equal):
    out = []
    for _ in range(n):
        ex = make3(task, rng, rng.randint(*L_range), allow_equal)
        if task == "max" and not allow_equal:
            # training for max: no element equal to the running maximum when loaded
            m, ok = 0, True
            for x in ex["mem"]:
                ok &= x != m
                m = max(m, x)
            if not ok:
                continue
        M = Machine(ex["regs"], ex["mem"]); prev = None; tr = []
        for a in teacher3(task, M):
            tr.append(((task, list(M.r), prev), act_key(a)))
            if a == HALT:
                break
            M.step(a); prev = act_key(a)
        assert M.r[0] == ex["ans"]
        out.append(tr)
    return out


def induce_by_trace(task_traces):
    """compute_rules.induce, but holding back whole traces (every 10th) rather than transitions."""
    fit = [t for i, t in enumerate(task_traces) if i % 10]
    hold = [t for i, t in enumerate(task_traces) if not i % 10]
    groups = defaultdict(lambda: ([], []))
    for part, ts in ((0, fit), (1, hold)):
        for tr in ts:
            for (task, r, prev), a in tr:
                groups[(task, prev)][part].append((r, a))
    from compute_rules import PAIRS
    rules, report = {}, []
    for key, (f, h) in sorted(groups.items(), key=lambda t: (t[0][0], str(t[0][1]))):
        if not f:
            continue
        if len({a for _, a in f}) == 1:
            cond, table = (), {(): f[0][1]}
        else:
            best = None
            for size in (1, 2):
                for cond in itertools.combinations(PAIRS, size):
                    tab, ok = fit_table(f, cond)
                    k = (ok, -len(set(tab.values())), -len(tab), -size)
                    if best is None or k > best[0]:
                        best = (k, cond, tab, ok)
                if best[3] == len(f):
                    break
            _, cond, table, _ = best
        hok = sum(table.get(tuple(rel(r, i, j) for i, j in cond)) == a for r, a in h)
        acc = hok == len(h)
        report.append(dict(task=key[0], prev=key[1], held=f"{hok}/{len(h)}", accepted=acc, text=show(key[0], key[1], cond, table)))
        if acc:
            rules[key] = (cond, table)
    return rules, report


def run(rules, task, ex, budget):
    M = Machine(ex["regs"], ex["mem"]); prev = None
    for t in range(budget):
        rule = rules.get((task, prev))
        if rule is None:
            return None, "no-rule"
        cond, table = rule
        a = table.get(tuple(rel(M.r, i, j) for i, j in cond))
        if a is None:
            return None, "unseen-cell"
        a = unkey(a)
        if a == HALT:
            return M.r[0], "ok"
        try:
            M.step(a)
        except ArithmeticError:
            return None, "arith"
        prev = act_key(a)
    return None, "budget"


def holes(rules):
    """[(rule key, missing cell, candidate actions)] for every unobserved cell of every rule."""
    out = []
    for key, (cond, table) in sorted(rules.items(), key=lambda t: str(t[0])):
        if not cond:
            continue
        cands = sorted(set(table.values()))
        for cell in itertools.product(ORDER, repeat=len(cond)):
            if cell not in table:
                out.append((key, cell, cands))
    return out


def fill(rules, hs, choice):
    new = {k: (c, dict(t)) for k, (c, t) in rules.items()}
    for (key, cell, _), a in zip(hs, choice):
        new[key][1][cell] = a
    return new


def merge_fill(rules, hs, counts):
    """Indiscriminate: the action of the most frequently observed neighbour cell (order < = >)."""
    choice = []
    for key, cell, cands in hs:
        cond, table = rules[key]
        best = None
        for j, v in enumerate(cell):
            i = ORDER.index(v)
            for n in (i - 1, i + 1):
                if 0 <= n < 3:
                    nb = cell[:j] + (ORDER[n],) + cell[j + 1:]
                    if nb in table:
                        k = (counts[key].get(nb, 0), table[nb])
                        if best is None or k > best:
                            best = k
        choice.append(best[1] if best else cands[0])
    return fill(rules, hs, choice)


def budget_for(L):
    return 8 * L + 20  # independent of any teacher: 4 actions per element at most, doubled


def outputs(H, task, ex):
    return [run(h, task, ex, budget_for(len(ex["mem"])))[0] for h in H]


def agree_on_probes(H, task, probes):
    """Free (no oracle): do all hypotheses give the same output on every probe input?"""
    return all(len(set(outputs(H, task, ex))) == 1 for ex in probes)


def discriminate(H, task, rng, asked):
    """Query the oracle only on inputs where the hypotheses disagree."""
    queries, agree = 0, 0
    while len(H) > 1 and agree < STOP_AGREE and queries < QUERY_CAP:
        ex = make3(task, rng, rng.randint(2, 6), allow_equal=True, boost=LEARNER_DOMAIN == "boosted")
        outs = outputs(H, task, ex)
        if len(set(outs)) == 1:
            agree += 1
            continue
        agree = 0
        queries += 1
        y = oracle(task, ex)
        asked.append((ex, y))
        H = [h for h, o in zip(H, outs) if o == y]
    return H, queries


def random_queries(H, task, rng, probes, asked):
    """Control: oracle queries on random inputs until the survivors agree on the probe set."""
    queries = 0
    while H and not agree_on_probes(H, task, probes) and queries < QUERY_CAP:
        ex = make3(task, rng, rng.randint(2, 6), allow_equal=True, boost=LEARNER_DOMAIN == "boosted")
        queries += 1
        y = oracle(task, ex)
        asked.append((ex, y))
        H = [h for h, o in zip(H, outputs(H, task, ex)) if o == y]
    return H, queries


def consistent_with_traces(rules, trs):
    for tr in trs:
        for (task, r, prev), a in tr:
            rule = rules.get((task, prev))
            if rule is None:
                continue
            cond, table = rule
            if table.get(tuple(rel(r, i, j) for i, j in cond)) != a:
                return False
    return True


def refinements(rules, task, trs, asked):
    """Counterexample-guided refinement: split one rule on one more comparison (any register pair,
    any of < = >), giving that new case an action already used somewhere in the task's rules.
    Keep candidates consistent with every fitting trace and every oracle answer obtained so far."""
    from compute_rules import PAIRS
    actions = sorted({a for _, (_, t) in rules.items() for a in t.values()})
    out = []
    for key, (cond, table) in sorted(rules.items(), key=lambda t: str(t[0])):
        for pair in PAIRS:
            if pair in cond:
                continue
            for v in ORDER:
                for a in actions:
                    new_cond = cond + (pair,)
                    new_table = {}
                    for cell in itertools.product(ORDER, repeat=len(new_cond)):
                        base = table.get(cell[:-1])
                        new_table[cell] = a if cell[-1] == v else base
                    new_table = {k: x for k, x in new_table.items() if x is not None}
                    cand = dict(rules)
                    cand[key] = (new_cond, new_table)
                    if not consistent_with_traces(cand, trs):
                        continue
                    if all(run(cand, task, ex, budget_for(len(ex["mem"])))[0] == y for ex, y in asked):
                        out.append(cand)
    return out


def verify(h, task, rng, n, asked):
    """Spend n oracle queries on random inputs; any mismatch falsifies h."""
    bad = 0
    for _ in range(n):
        ex = make3(task, rng, rng.randint(2, 6), allow_equal=True, boost=LEARNER_DOMAIN == "boosted")
        y = oracle(task, ex)
        asked.append((ex, y))
        bad += run(h, task, ex, budget_for(len(ex["mem"])))[0] != y
    return bad == 0, n


def learn_active(rules, hs, task, trs, rng, probes, mode):
    """mode: 'active' (discriminate only), 'verify' (+ verification), 'refine' (+ refinement on
    falsification), 'random' (control)."""
    H = [fill(rules, hs, c) for c in itertools.product(*[cands for _, _, cands in hs])]
    asked, stats = [], Counter()
    if mode == "random":
        H, q = random_queries(H, task, rng, probes, asked)
        stats["queries"] += q
        return (H[0] if H else None), dict(stats, survivors=len(H), rejected=not H)
    H, q = discriminate(H, task, rng, asked)
    stats["queries"] += q
    if mode == "active" or not H:
        return (H[0] if H else None), dict(stats, survivors=len(H), rejected=not H)
    ok, q = verify(H[0], task, rng, VERIFY_N, asked)
    stats["queries"] += q
    if ok:
        return H[0], dict(stats, survivors=len(H), falsified=False)
    if mode == "verify":
        return None, dict(stats, falsified=True, rejected=True)
    # refine the falsified hypothesis against everything known, then discriminate the refinements
    R = refinements(H[0], task, trs, asked)
    stats["refinement_candidates"] = len(R)
    if not R:
        return None, dict(stats, falsified=True, rejected=True)
    R, q = discriminate(R, task, rng, asked)
    stats["queries"] += q
    if not R:
        return None, dict(stats, falsified=True, rejected=True)
    ok, q = verify(R[0], task, rng, VERIFY_N, asked)
    stats["queries"] += q
    return (R[0] if ok else None), dict(stats, falsified=True, refined=ok, rejected=not ok)


def evaluate(rules, task, seed):
    rows = {}
    for name, L in (("len 2-5", (2, 5)), ("len 20", (20, 20)), ("len 100", (100, 100))):
        rng = random.Random(f"c003-test:{seed}:{task}:{name}")
        c = Counter(); n = 40
        for _ in range(n):
            ex = make3(task, rng, rng.randint(*L), allow_equal=True)
            if rules is None:
                c["abstain"] += 1
                continue
            out, err = run(rules, task, ex, budget_for(len(ex["mem"])))
            c["exact"] += out == ex["ans"]
            c[err] += 1
        rows[name] = {k: v / n for k, v in c.items()}
    return rows


def main():
    global LEARNER_DOMAIN
    out = sys.argv[1]
    if len(sys.argv) > 2:
        LEARNER_DOMAIN = sys.argv[2]
    res = dict(argv=sys.argv, learner_domain=LEARNER_DOMAIN, rows=[], rules={})
    t0 = time.time()
    for seed in range(5):
        for task in TASKS3:
            trs = traces3(random.Random(f"c003-train:{seed}:{task}"), task, 40, (2, 5), allow_equal=False)
            rules, report = induce_by_trace(trs)
            res["rules"][f"{task}:{seed}"] = report
            counts = defaultdict(Counter)
            for tr in trs:
                for (tk, r, prev), a in tr:
                    if (tk, prev) in rules:
                        cond = rules[(tk, prev)][0]
                        counts[(tk, prev)][tuple(rel(r, i, j) for i, j in cond)] += 1
            hs = holes(rules)
            arms = {"none": (rules, {}), "merge": (merge_fill(rules, hs, counts), {})}
            probes = [make3(task, random.Random(f"c003-probe:{seed}:{task}:{k}"), 2 + k % 5, True) for k in range(300)]
            for name in ("active", "verify", "refine", "random"):
                h, stats = learn_active(rules, hs, task, trs, random.Random(f"c003-{name}:{seed}:{task}"), probes, name)
                # a rejected generalisation leaves the unfilled rules, but marks the task as abstaining
                arms[name] = (h, stats) if h is not None else (None, stats)
            for name, (R, stats) in arms.items():
                res["rows"].append(dict(seed=seed, task=task, arm=name, holes=len(hs), stats=stats, tests=evaluate(R, task, seed)))
        print(f"seed {seed} {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
