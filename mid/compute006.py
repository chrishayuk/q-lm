"""MID-COMPUTE-006: does a library of previously ACQUIRED programs make acquiring a new one cheaper?

Library entries are programs acquired from input/output examples by MID-COMPUTE-004 (read from its
results file), stored under opaque identifiers L0, L1, ... with a two-argument interface
(dst := Lj(a, b)). The synthesiser does not see their code or what they compute: each is an
uninterpreted function to the solver, constrained only at points where the real acquired program
has actually been executed (compute004.synthesise, lazy refinement). Execution is exact.

Targets: tasks whose operation set lacks MUL (only ADD and SUB are primitive), so a direct
solution needs a loop inside a loop, but a solution with a multiplication-like library entry is
a single loop:
    pow_noMUL    b ** e
    fact_noMUL   n!
Arms, each the same counterexample-guided search (k <= KMAX nodes, same budgets and examples):
    none         primitives only
    relevant     library of 3 acquired programs that includes the acquired multiplication
    irrelevant   library of 3 acquired programs, the multiplication replaced by another acquired
                 program (same size, same interface)
Costs: solver seconds, counterexample rounds, examples used, library points evaluated. The cost of
acquiring the library itself (from MID-COMPUTE-004's results) is reported for cumulative totals.

    python3 mid/compute006.py C004_RESULTS.json [C004_RESULTS2.json ...] OUT.json
"""
import json, random, sys, time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import compute004 as C  # noqa: E402

KMAX = 4
def t_pow_small(rng, size):
    """b ** e with b in 1..3 (small synthesis values; tests go far beyond)."""
    b, e = rng.randint(1, 3), rng.randint(0, size)
    return dict(inputs={1: b, 2: e}, mem=[], out=b ** e, size=e)


C.TASKS["pow_noMUL"] = (t_pow_small, 3, ("ADD", "SUB"), False, 3, 6, [30, 200])
C.TASKS["fact_noMUL"] = (C.t_fact, 3, ("ADD", "SUB"), False, 4, 6, [20, 100])
INPUT_REGS = {"mul_by_add": (1, 2), "expr": (1, 2), "gcd": (1, 2), "fact": (1,), "pow": (1, 2),
              "inc_sum": (1, 2), "double_diff": (1, 2)}


def acquired(paths):
    """The first solved seed of each task in the MID-COMPUTE-004 results, with its acquisition cost."""
    lib = {}
    for p in paths:
        for r in json.load(open(p))["rows"]:
            if r.get("solved") and r["task"] not in lib and r["task"] in INPUT_REGS:
                prog = [tuple(n[:6]) + (list(n[6]),) for n in r["raw"]]
                lib[r["task"]] = dict(entry=(prog, C.TASKS[r["task"]][1], INPUT_REGS[r["task"]]),
                                      solver_secs=r["solver_secs"], examples=r["examples_used"], program=r["program"])
    return lib


def learn_with(task, seed, library, rounds=10, timeout_ms=120_000):
    gen, D, ops, mem_ok, tr_size, va_size, ex_sizes = C.TASKS[task]
    rng = random.Random(f"c006:{task}:{seed}")
    pool = sorted([gen(rng, tr_size) for _ in range(60)], key=lambda e: e["size"])
    synth = pool[:5]
    valid = [gen(random.Random(f"c006-val:{task}:{seed}:{j}"), va_size) for j in range(30)]
    t0, solver_s, k, log, points = time.time(), 0.0, 1, [], 0
    for rnd in range(rounds):
        prog = None
        while k <= KMAX:
            t1 = time.time()
            prog, status, st = C.synthesise(task, k, synth, timeout_ms, library=library, max_refine=100)
            solver_s += time.time() - t1
            print(f"   [{task} k={k} ex={len(synth)}] {status} {time.time() - t1:.1f}s refinements={st['refinements']} points={st['library_points']}", flush=True)
            points += st["library_points"]
            log.append(dict(round=rnd, k=k, examples=len(synth), status=status, secs=round(time.time() - t1, 2), **st))
            if prog is not None:
                break
            k += 1
        if prog is None:
            return dict(solved=False, log=log, solver_secs=round(solver_s, 1), secs=round(time.time() - t0, 1), library_points=points)
        bad = [ex for ex in pool + valid if C.execute(prog, ex, D, 4 * C.steps_bound(ex["size"]) + 20, library)[0] != ex["out"]]
        if not bad:
            break
        synth.append(min(bad, key=lambda e: e["size"]))
    else:
        return dict(solved=False, log=log, solver_secs=round(solver_s, 1), secs=round(time.time() - t0, 1), library_points=points)
    tests = {}
    for size in ex_sizes:
        trng = random.Random(f"c006-test:{task}:{seed}:{size}")
        exs = [gen(trng, size) for _ in range(20)]
        tests[f"size {size}"] = sum(C.execute(prog, ex, D, 4 * C.steps_bound(ex["size"]) + 20, library)[0] == ex["out"] for ex in exs) / 20
    return dict(solved=True, k=len(prog), examples_used=len(synth), rounds=rnd + 1, program=C.show(prog, D), tests=tests,
                log=log, solver_secs=round(solver_s, 1), secs=round(time.time() - t0, 1), library_points=points)


def main():
    *inputs, out = sys.argv[1:]
    lib = acquired(inputs)
    print("acquired library candidates:", {k: v["solver_secs"] for k, v in lib.items()}, flush=True)
    others = [t for t in ("expr", "inc_sum", "double_diff", "gcd") if t in lib]
    if "mul_by_add" not in lib or len(others) < 3:
        print("not enough acquired programs for matched libraries", flush=True)
        return
    relevant = ["mul_by_add"] + others[:2]
    irrelevant = others[:3]
    arms = {"none": [], "relevant": relevant, "irrelevant": irrelevant}
    res = dict(argv=sys.argv, library={k: dict(solver_secs=v["solver_secs"], program=v["program"]) for k, v in lib.items()},
               arms={a: v for a, v in arms.items()}, rows=[])
    for task in __import__("os").environ.get("C006_TASKS", "pow_noMUL,fact_noMUL").split(","):
        for seed in tuple(int(x) for x in __import__("os").environ.get("C006_SEEDS", "0").split(",")):
            skip = __import__("os").environ.get("C006_SKIP", "").split(",")
            only = __import__("os").environ.get("C006_ARMS", "")
            for arm, names in arms.items():
                if f"{task}:{arm}" in skip or (only and arm not in only.split(",")):
                    continue
                # opaque identifiers: entries are shuffled so position carries no information
                names = list(names); random.Random(f"order:{task}:{seed}:{arm}").shuffle(names)
                library = [lib[n]["entry"] for n in names]
                r = learn_with(task, seed, library)
                r.update(task=task, seed=seed, arm=arm, library_order=names,
                         library_cost=round(sum(lib[n]["solver_secs"] for n in names), 1))
                res["rows"].append(r)
                print(task, seed, arm, "solved" if r["solved"] else "UNSOLVED", r.get("k"), r.get("tests"),
                      f"solver {r['solver_secs']}s", f"lib cost {r['library_cost']}s", flush=True)
                for line in r.get("program", []):
                    print("    ", line, flush=True)
                json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
