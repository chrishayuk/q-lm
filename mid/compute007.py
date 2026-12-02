"""MID-COMPUTE-007: abstractions discovered by counting recurring structure in acquired programs,
and whether reusing one speeds up acquiring an unseen program.

1. MINING (counting, no supplied templates). Every node of every program acquired from
   input/output examples in MID-COMPUTE-004 is normalised: data registers renamed by order of
   first appearance (x0, x1, ...), constants kept, and its 3-cell table reduced to its pattern of
   targets (HALT, "self", or which cells share a target). Normalised nodes occurring in programs of
   at least two different tasks are abstractions; the most widespread is used.
2. REUSE. Unseen tasks are acquired by MID-COMPUTE-004's search, with and without the constraint
   "some node of the program is an instance of the abstraction" (its registers free). Control:
   the same constraint built from a node pattern that occurs in only one acquired program.
   Costs: solver seconds, counterexample rounds, examples; and whether the task is solved.

    python3 mid/compute007.py C004_RESULTS.json [...] OUT.json
"""
import json, random, sys, time
from collections import Counter, defaultdict

import z3

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import compute004 as C  # noqa: E402


def t_tri(rng, size):
    n = rng.randint(0, size)
    return dict(inputs={1: n}, mem=[], out=n * (n + 1) // 2, size=n)


def t_sum_plus(rng, size):
    L = rng.randint(1, max(1, size)); xs = [rng.randint(1, 9) for _ in range(L)]
    return dict(inputs={2: L}, mem=xs, out=sum(x + 1 for x in xs), size=L)


def t_pow2(rng, size):
    n = rng.randint(0, size)
    return dict(inputs={1: n}, mem=[], out=2 ** n, size=n)


def t_square(rng, size):
    n = rng.randint(0, size)
    return dict(inputs={1: n}, mem=[], out=n * n, size=n)


C.TASKS["pow2"] = (t_pow2, 3, ("ADD", "SUB"), False, 4, 7, [30, 200])
C.TASKS["square"] = (t_square, 3, ("ADD", "SUB"), False, 4, 7, [100, 1000])
C.TASKS["tri"] = (t_tri, 3, ("ADD", "SUB"), False, 4, 7, [100, 1000])
C.TASKS["sum_plus"] = (t_sum_plus, 3, ("ADD", "SUB"), True, 3, 6, [100, 1000])


def normalise(node, D, k):
    op, dst, a, b, p, q, nxt = node
    names = {}

    def nm(r):
        if r >= D:
            return "0" if r == D else "1"
        names.setdefault(r, f"x{len(names)}")
        return names[r]
    ins = (op, nm(dst), nm(a), "-" if op == "LOAD" else nm(b))
    test = (nm(p), nm(q))
    tgt = []
    for t in nxt:
        tgt.append("HALT" if t == k else "same" if False else f"t{t}")
    # targets up to relabelling: HALT kept, others by first appearance
    lab, pat = {}, []
    for t in tgt:
        if t == "HALT":
            pat.append("HALT")
        else:
            lab.setdefault(t, f"y{len(lab)}")
            pat.append(lab[t])
    # an unconditional node's test is irrelevant
    if len(set(pat)) == 1:
        test = ("*", "*")
    return ins + test + tuple(pat)


def mine(paths):
    occ = defaultdict(set)
    for p in paths:
        for r in json.load(open(p))["rows"]:
            if not r.get("solved"):
                continue
            D = C.TASKS[r["task"]][1]
            prog = [tuple(n[:6]) + (list(n[6]),) for n in r["raw"]]
            for node in prog:
                occ[normalise(node, D, len(prog))].add(r["task"])
    return occ


def constraint_for(pattern):
    """'Some node is an instance of pattern', over compute004.synthesise's choice variables."""
    op_, d_, a_, b_, p_, q_, c0, c1, c2 = pattern

    def add(s, v):
        k, D, ops, pairs = v["k"], v["D"], v["ops"], v["pairs"]
        if op_ not in ops:
            s.add(z3.BoolVal(False)); return
        opi = ops.index(op_)
        alts = []
        import itertools
        vars_ = sorted({n for n in (d_, a_, b_, p_, q_) if n.startswith("x")})
        for i in range(k):
            for regs in itertools.permutations(range(D), len(vars_)):
                env = dict(zip(vars_, regs)) | {"0": D, "1": D + 1}
                if True:
                    conds = [v["op"][i] == opi, v["dst"][i] == env[d_], v["a"][i] == env[a_]]
                    if b_ != "-":
                        conds.append(v["b"][i] == env[b_])
                    if p_ != "*":
                        pq = (env[p_], env[q_])
                        if pq not in pairs:
                            continue
                        conds.append(v["pr"][i] == pairs.index(pq))
                    cells = (c0, c1, c2)
                    for c, pat in enumerate(cells):
                        if pat == "HALT":
                            conds.append(v["nx"][i][c] == v["HALT"])
                        else:
                            conds.append(v["nx"][i][c] != v["HALT"])
                    for c in range(3):
                        for c2_ in range(c + 1, 3):
                            if cells[c] != "HALT" and cells[c2_] != "HALT":
                                conds.append((v["nx"][i][c] == v["nx"][i][c2_]) if cells[c] == cells[c2_] else (v["nx"][i][c] != v["nx"][i][c2_]))
                    alts.append(z3.And(conds))
        s.add(z3.Or(alts) if alts else z3.BoolVal(False))
    return add


def learn_with(task, seed, extra, kmax=4, rounds=10, timeout_ms=300_000):
    gen, D, ops, mem_ok, tr_size, va_size, ex_sizes = C.TASKS[task]
    rng = random.Random(f"c007:{task}:{seed}")
    pool = sorted([gen(rng, tr_size) for _ in range(60)], key=lambda e: e["size"])
    by = {}
    for e in pool:
        by.setdefault(e["size"], e)
    synth = list(by.values())[:4]
    valid = [gen(random.Random(f"c007-val:{task}:{seed}:{j}"), va_size) for j in range(30)]
    t0, solver_s, k, log = time.time(), 0.0, 1, []
    for rnd in range(rounds):
        prog = None
        while k <= kmax:
            t1 = time.time()
            prog, status, _ = C.synthesise(task, k, synth, timeout_ms, extra=extra)
            solver_s += time.time() - t1
            log.append(dict(round=rnd, k=k, examples=len(synth), status=status, secs=round(time.time() - t1, 2)))
            if prog is not None:
                break
            k += 1
        if prog is None:
            return dict(solved=False, log=log, solver_secs=round(solver_s, 1))
        bad = [ex for ex in pool + valid if C.execute(prog, ex, D, 4 * C.steps_bound(ex["size"]) + 20)[0] != ex["out"]]
        if not bad:
            break
        synth.append(min(bad, key=lambda e: e["size"]))
    else:
        return dict(solved=False, log=log, solver_secs=round(solver_s, 1))
    tests = {}
    for size in ex_sizes:
        trng = random.Random(f"c007-test:{task}:{seed}:{size}")
        exs = [gen(trng, size) for _ in range(20)]
        tests[f"size {size}"] = sum(C.execute(prog, ex, D, 4 * C.steps_bound(ex["size"]) + 20)[0] == ex["out"] for ex in exs) / 20
    return dict(solved=True, k=len(prog), examples_used=len(synth), rounds=rnd + 1, program=C.show(prog, D), tests=tests, log=log, solver_secs=round(solver_s, 1))


def main():
    *inputs, out = sys.argv[1:]
    occ = mine(inputs)
    ranked = sorted(occ.items(), key=lambda t: (-len(t[1]), str(t[0])))
    shared = [(p, sorted(t)) for p, t in ranked if len(t) >= 2]
    single = [(p, sorted(t)) for p, t in ranked if len(t) == 1]
    print("abstractions (patterns in >= 2 tasks):", flush=True)
    for p, t in shared:
        print("   ", p, t, flush=True)
    res = dict(argv=sys.argv, shared=[[list(p), t] for p, t in shared], n_patterns=len(occ), rows=[])
    if not shared:
        json.dump(res, open(out, "w"), indent=0); return
    abstraction = shared[0][0]
    # control: a single-task pattern with a loop-free, non-halting shape comparable in size
    control = next((p for p, t in single if p[0] in ("ADD", "SUB") and "HALT" not in p[6:]), single[0][0])
    res["abstraction"], res["control"] = list(abstraction), list(control)
    arms = {"none": None, "abstraction": constraint_for(abstraction), "control": constraint_for(control)}
    tasks = __import__("os").environ.get("C007_TASKS", "tri,sum_plus").split(",")
    for task in tasks:
        for seed in tuple(int(x) for x in __import__("os").environ.get("C007_SEEDS", "0").split(",")):
            for arm, extra in arms.items():
                r = learn_with(task, seed, extra)
                r.update(task=task, seed=seed, arm=arm)
                res["rows"].append(r)
                print(task, seed, arm, "solved" if r["solved"] else "UNSOLVED", r.get("k"), r.get("tests"), f"solver {r['solver_secs']}s", flush=True)
                for line in r.get("program", []):
                    print("    ", line, flush=True)
                json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
