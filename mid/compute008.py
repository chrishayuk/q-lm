"""MID-COMPUTE-008: hierarchical acquisition by STRUCTURAL COMPOSITION. Is a harder program acquired
by splicing a previously acquired program's graph into the search, rather than calling it as an
opaque function (MID-COMPUTE-006, where uninterpreted calls made each query 10-100x slower)?

Mechanism (no neural network, no gradient; search only, MID-COMPUTE-004's solver and CEGIS loop):
- A library entry is an acquired program's GRAPH (its nodes, as acquired from input/output in
  MID-COMPUTE-004, read from the results file; no code is written by hand).
- The candidate program is k nodes: k - L free nodes, exactly as in MID-COMPUTE-004, plus one copy
  of the L-node library subgraph placed after them. The copy keeps its instructions, tests and
  internal edges, but:
    * its data registers are RE-BOUND by free choice variables (an injective map from the
      subgraph's data registers to the machine's; constants map to constants), as in
      MID-COMPUTE-005's role binding, but chosen by the search;
    * its HALT exits are redirected to a free choice variable (one of the free nodes, or HALT);
    * it is entered wherever a free node's table points at its first node.
  So the solver chooses where to use the subgraph, which registers play which role, and what to do
  around it. It is not told what the subgraph computes.
- Search order and acceptance as MID-COMPUTE-004/007: fewest nodes first, counterexample-guided
  rounds, validation on 90 held-back inputs, then extrapolation tests.

Targets (only ADD and SUB primitive, no MUL; D = 4 data registers):
    fact_c    n!          inputs R1 = n
    pow_c     b ** e      inputs R1 = b (1..3), R2 = e
Arms:
    compose   library = the acquired multiplication (2 nodes, from MID-COMPUTE-004)
    control   library = the acquired triangular-number program (2 nodes, also a loop with an exit,
              from MID-COMPUTE-007), the same size and shape, irrelevant to the target
Step bound (supplied, generic, the same for every task here): these programs take time
proportional to their OUTPUT, so an example's work size is input size + |output|, and the
unrolling bound is MID-COMPUTE-004's 4 * size + 6 of it.

    C008_TASKS=pow_c,fact_c C008_ARMS=compose,control python3 mid/compute008.py C004.json C007.json OUT.json
"""
import json, os, random, sys, time

import z3

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import compute004 as C  # noqa: E402
import compute007  # noqa: E402,F401


def t_fact_c(rng, size):
    n = rng.randint(0, size)
    out = 1
    for i in range(2, n + 1):
        out *= i
    return dict(inputs={1: n}, mem=[], out=out, size=n + out)


def t_pow_c(rng, size):
    b, e = rng.randint(1, 3), rng.randint(0, size)
    return dict(inputs={1: b, 2: e}, mem=[], out=b ** e, size=e + b ** e)


#                 gen       D  ops            mem   train  valid  test sizes (generator ranges)
C.TASKS["fact_c"] = (t_fact_c, 4, ("ADD", "SUB"), False, 4, 5, [7, 9])
C.TASKS["pow_c"] = (t_pow_c, 4, ("ADD", "SUB"), False, 3, 4, [7, 10])


def library_graph(paths, task, seed=0):
    """The acquired program of `task` (raw nodes, its own register frame) from results files."""
    for p in paths:
        for r in json.load(open(p))["rows"]:
            if r["task"] == task and r.get("solved") and r.get("seed", 0) == seed and r.get("arm") in (None, "none"):
                D2 = C.TASKS[task][1]
                if "raw" in r:
                    prog = [tuple(n[:6]) + (list(n[6]),) for n in r["raw"]]
                else:
                    sys.path.insert(0, __file__.rsplit("/", 1)[0])
                    from export_rust_c004 import parse_show
                    prog = parse_show(r["program"], D2)
                return prog, D2
    raise KeyError(task)


def splice(lib):
    """extra-constraint hook for compute004.synthesise: the last L nodes are a re-bound copy of lib."""
    prog, D2 = lib
    L = len(prog)

    def add(s, v):
        k, D, M, ops, pairs = v["k"], v["D"], v["M"], v["ops"], v["pairs"]
        kn = k - L
        if kn < 1:
            s.add(z3.BoolVal(False))
            return
        CB = v["op"][0].size()
        beta = [z3.BitVec(f"bind{r}", CB) for r in range(D2)]
        for r in range(D2):
            s.add(z3.ULT(beta[r], D))
        s.add(z3.Distinct(beta))
        exit_ = z3.BitVec("exit", CB)
        s.add(z3.Or(z3.ULT(exit_, kn), exit_ == k))   # a free node, or HALT

        def reg(r):  # library register -> machine register (constants to constants)
            return beta[r] if r < D2 else z3.BitVecVal(D + (r - D2), CB)

        for j, (op, dst, a, b, p, q, nxt) in enumerate(prog):
            i = kn + j
            s.add(v["op"][i] == ops.index(op), v["dst"][i] == reg(dst))
            A, B = reg(a), reg(b)
            if op in ("ADD", "MUL"):   # the synthesiser's canonical operand order
                s.add(v["a"][i] == z3.If(z3.ULE(A, B), A, B), v["b"][i] == z3.If(z3.ULE(A, B), B, A))
            elif op == "LOAD":
                s.add(v["a"][i] == A, v["b"][i] == 0)
            else:
                s.add(v["a"][i] == A, v["b"][i] == B)
            P, Q = reg(p), reg(q)
            swapped = z3.UGT(P, Q)
            s.add(z3.Or([z3.And(v["pr"][i] == n, z3.Or(z3.And(P == pp, Q == qq), z3.And(P == qq, Q == pp)))
                         for n, (pp, qq) in enumerate(pairs)]))
            tgt = [exit_ if t == L else z3.BitVecVal(kn + t, CB) for t in nxt]
            for c in range(3):   # a swapped pair exchanges the < and > cells
                s.add(v["nx"][i][c] == z3.If(swapped, tgt[2 - c], tgt[c]))
    return add


def learn(task, seed, extra, kmax, rounds=10, timeout_ms=600_000):
    gen, D, ops, mem_ok, tr_size, va_size, ex_sizes = C.TASKS[task]
    rng = random.Random(f"c008:{task}:{seed}")
    pool = sorted([gen(rng, tr_size) for _ in range(60)], key=lambda e: e["size"])
    by = {}
    for e in pool:
        by.setdefault(e["size"], e)
    synth = list(by.values())[:4]
    valid = [gen(random.Random(f"c008-val:{task}:{seed}:{j}"), va_size) for j in range(30)]
    t0, solver_s, k, log = time.time(), 0.0, 3, []
    budget = lambda ex: 4 * C.steps_bound(ex["size"]) + 20
    for rnd in range(rounds):
        prog = None
        while k <= kmax:
            t1 = time.time()
            prog, status, _ = C.synthesise(task, k, synth, timeout_ms, extra=extra)
            solver_s += time.time() - t1
            log.append(dict(round=rnd, k=k, examples=len(synth), status=status, secs=round(time.time() - t1, 2)))
            print(f"   [{task} k={k} ex={len(synth)}] {status} {time.time() - t1:.1f}s", flush=True)
            if prog is not None:
                break
            k += 1
        if prog is None:
            return dict(solved=False, log=log, solver_secs=round(solver_s, 1))
        bad = [ex for ex in pool + valid if C.execute(prog, ex, D, budget(ex))[0] != ex["out"]]
        if not bad:
            break
        synth.append(min(bad, key=lambda e: e["size"]))
    else:
        return dict(solved=False, log=log, solver_secs=round(solver_s, 1), program=C.show(prog, D))
    tests = {}
    for size in ex_sizes:
        trng = random.Random(f"c008-test:{task}:{seed}:{size}")
        exs = [gen(trng, size) for _ in range(20)]
        tests[f"size {size}"] = sum(C.execute(prog, ex, D, budget(ex))[0] == ex["out"] for ex in exs) / 20
    return dict(solved=True, k=len(prog), examples_used=len(synth), rounds=rnd + 1, program=C.show(prog, D),
                raw=prog, tests=tests, log=log, solver_secs=round(solver_s, 1))


def main():
    *inputs, out = sys.argv[1:]
    libs = {"compose": library_graph(inputs, "mul_by_add"), "control": library_graph(inputs, "tri")}
    res = dict(argv=sys.argv, libraries={a: C.show(*l) for a, l in libs.items()}, rows=[])
    print(res["libraries"], flush=True)
    kmax = int(os.environ.get("C008_KMAX", "6"))
    for task in os.environ.get("C008_TASKS", "pow_c,fact_c").split(","):
        for seed in [int(x) for x in os.environ.get("C008_SEEDS", "0").split(",")]:
            for arm in os.environ.get("C008_ARMS", "compose,control").split(","):
                r = learn(task, seed, splice(libs[arm]), kmax)
                r.update(task=task, seed=seed, arm=arm)
                res["rows"].append(r)
                print(task, seed, arm, "solved" if r["solved"] else "UNSOLVED", r.get("k"), r.get("tests"),
                      f"solver {r['solver_secs']}s", flush=True)
                for line in r.get("program", []):
                    print("    ", line, flush=True)
                json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
