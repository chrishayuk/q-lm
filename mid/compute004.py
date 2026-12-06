"""MID-COMPUTE-004: acquiring programs from input/output examples alone (no teacher traces).

WHAT IS SEARCHED (the candidate language, the same for every task):
  A program is a graph of k nodes. Node i executes one machine instruction, then compares one pair
  of registers (< = >) and moves to the node (or HALT) that its 3-cell table gives for the outcome.
  Execution starts at node 0. Loops are cycles of the graph, branches are tables with different
  targets, termination is a table cell pointing at HALT; none is supplied as a construct.
  Instructions: dst := OP(a, b) with OP in the task's operation set (ADD SUB MUL QUOT MOD), and for
  tasks with memory dst := M[a]; dst is a data register, a and b are any register or the constants
  0 and 1. This is exactly the rule form of q-lm's qlm-rule engine: a node's table cell is the rule
  "IF after_i [p REL q] THEN <next node's instruction> GOTO after_next".

WHAT IS GIVEN PER TASK (the interface, recorded): which data registers hold the inputs (all others
start at 0), that the answer is read from R0, the memory contents for list tasks, the number of
data registers, and the operation set. Never an instruction sequence, a trace, or a skeleton.

HOW IT IS SEARCHED: an SMT solver (z3, bit-vectors) is used as a generic search engine over the
program's choice variables, with the examples' executions unrolled for T steps (T a generic bound
linear in the input size). Iterative deepening on k (fewest nodes first: an Occam preference).
Counterexample-guided: synthesise from a few small examples; run the candidate exactly (Python big
integers) on validation inputs; add the first failing input to the synthesis set; repeat.

Bit-vector values are constrained to stay far from overflow on the synthesis examples, QUOT and MOD
are only defined for non-negative dividends and positive divisors, and LOAD only for in-range
addresses: a program that needs anything else on an example is not a solution.

Neural-free: no network, no gradient. The solver replaces exhaustive enumeration; v3.2's exhaustive
search over programs ranked by examples reproduced is the precedent.

    python3 mid/compute004.py OUT.json [task ...]
"""
import json, math, os, random, sys, time

import z3

# QUOT and MOD: Euclidean for every non-zero divisor (x = q*y + r, 0 <= r < |y|), the engine's contract and the standard since
# 2026-12-06 (docs/mid/mod-quot-2026-12-06.md). C004_DIV=nonneg restores the contract of the recorded runs up to that date
# (defined only for x >= 0 and y > 0, where the two agree), for reproducing them.
DIV = os.environ.get("C004_DIV", "euclidean")
assert DIV in ("euclidean", "nonneg"), DIV


def z3_quot_rem(x, y):
    """(q, r) as signed bit-vector terms; meaningful where the validity constraint of the mode holds."""
    if DIV == "nonneg":
        return z3.UDiv(x, y), z3.URem(x, y)
    t = z3.SRem(x, y)                                # sign of the dividend
    r = z3.If(t < 0, t + z3.If(y < 0, -y, y), t)
    return (x - r) / y, r                          # `/` is signed division on bit-vectors; x - r is a multiple of y


W = 12                      # bit-vector width; reset per synthesis call from the examples' magnitudes
BOUND = 1 << (W - 3)        # values must stay within +-BOUND during synthesis (no wrap-around)
PROBE = 33                  # library entries are probed on arguments 0..PROBE-1 before search
OPS_ALL = ("ADD", "SUB", "MUL", "QUOT", "MOD")
REL = ("<", "=", ">")


# ------------------------------------------------------------------ tasks (interfaces + reference I/O)
def t_expr(rng, size):
    a, b = rng.randint(0, size), rng.randint(0, size)
    return dict(inputs={1: a, 2: b}, mem=[], out=3 * a + b + 1, size=1)


def t_inc_sum(rng, size):
    a, b = rng.randint(0, size), rng.randint(0, size)
    return dict(inputs={1: a, 2: b}, mem=[], out=a + b + 1, size=1)


def t_double_diff(rng, size):
    a, b = rng.randint(0, size), rng.randint(0, size)
    return dict(inputs={1: a, 2: b}, mem=[], out=2 * a - b, size=1)


def t_mul_by_add(rng, size):
    n, k = rng.randint(0, size), rng.randint(1, 9)
    return dict(inputs={1: n, 2: k}, mem=[], out=n * k, size=n)


def t_fact(rng, size):
    n = rng.randint(0, size)
    return dict(inputs={1: n}, mem=[], out=math.factorial(n), size=n)


def t_pow(rng, size):
    b, e = rng.randint(1, 4), rng.randint(0, size)
    return dict(inputs={1: b, 2: e}, mem=[], out=b ** e, size=e)


def t_gcd(rng, size):
    a, b = rng.randint(1, size), rng.randint(1, size)
    return dict(inputs={1: a, 2: b}, mem=[], out=math.gcd(a, b), size=int(math.log2(max(a, b)) + 1) * 2)


def t_sum(rng, size):
    L = rng.randint(1, max(1, size)); xs = [rng.randint(1, 9) for _ in range(L)]
    return dict(inputs={2: L}, mem=xs, out=sum(xs), size=L)


def t_max(rng, size):
    L = rng.randint(1, max(1, size)); xs = [rng.randint(1, 99) for _ in range(L)]
    return dict(inputs={2: L}, mem=xs, out=max(xs), size=L)


def t_hop(rng, size):
    k = rng.randint(0, size); N = max(6, 2 * k + 2); nxt = list(range(N)); rng.shuffle(nxt)
    s = rng.randrange(N); v = s
    for _ in range(k):
        v = nxt[v]
    return dict(inputs={1: s, 2: k}, mem=nxt, out=v, size=k)


# name: (generator, data registers, ops, uses memory, train size, validation size, extrapolation sizes)
TASKS = {
    "expr":       (t_expr, 3, ("ADD", "SUB", "MUL"), False, 5, 9, [10**6]),
    "inc_sum":    (t_inc_sum, 3, ("ADD", "SUB"), False, 5, 9, [10**6]),
    "double_diff": (t_double_diff, 3, ("ADD", "SUB"), False, 5, 9, [10**6]),
    "mul_by_add": (t_mul_by_add, 3, ("ADD", "SUB"), False, 3, 6, [100, 1000]),
    "fact":       (t_fact, 3, ("ADD", "SUB", "MUL"), False, 4, 6, [20, 100]),
    "pow":        (t_pow, 3, ("ADD", "SUB", "MUL"), False, 4, 6, [30, 200]),
    "gcd":        (t_gcd, 3, ("ADD", "SUB", "MOD"), False, 12, 40, [10**6, 10**12]),
    "sum":        (t_sum, 3, ("ADD", "SUB"), True, 3, 6, [100, 1000]),
    "max":        (t_max, 3, ("ADD", "SUB"), True, 3, 6, [100]),
    "hop":        (t_hop, 3, ("ADD", "SUB"), True, 3, 6, [100]),
}


def steps_bound(size):
    return 4 * size + 6      # generic: linear in the input size, the same for every task


# ------------------------------------------------------------------ exact execution (Python)
def call_library(lib, x, y, calls=None, j=None):
    """Runs an acquired program (lib = (program, D, input registers)) on arguments (x, y)."""
    prog, D2, ins = lib
    ex = dict(inputs={ins[0]: x, **({ins[1]: y} if len(ins) > 1 else {})}, mem=[])
    v, _ = execute(prog, ex, D2, 8 * (abs(x) + abs(y)) + 40)
    if calls is not None:
        calls.append((j, x, y, v))
    return v


def execute_reg(prog, ex, D, budget, out_reg):
    """execute, but the answer is read from register out_reg (layouts other than R0)."""
    return execute(prog, ex, D, budget, out_reg=out_reg)[0]


def execute(prog, ex, D, budget, library=(), calls=None, out_reg=0):
    """prog: list of nodes (op, dst, a, b, p, q, nxt[3]); registers 0..D-1 data, D = const 0,
    D+1 = const 1. Returns (R0, steps) or (None, reason)."""
    regs = [0] * D + [0, 1]
    for r, v in ex["inputs"].items():
        regs[r] = v
    mem, pc = ex["mem"], 0
    for t in range(budget):
        op, dst, a, b, p, q, nxt = prog[pc]
        x, y = regs[a], regs[b]
        if op == "LOAD":
            if not 0 <= x < len(mem):
                return None, "load"
            v = mem[x]
        elif op == "ADD": v = x + y
        elif op == "SUB": v = x - y
        elif op == "MUL": v = x * y
        elif op in ("QUOT", "MOD"):
            if y == 0 or (DIV == "nonneg" and (x < 0 or y < 0)):
                return None, "div"
            r_ = x % abs(y)                          # Euclidean: x = q*y + r, 0 <= r < |y|
            v = (x - r_) // y if op == "QUOT" else r_
        else:  # an acquired library program, executed exactly
            v = call_library(library[int(op[1:])], x, y, calls, int(op[1:]))
            if v is None:
                return None, "library"
        regs[dst] = v
        c = 0 if regs[p] < regs[q] else 1 if regs[p] == regs[q] else 2
        pc = nxt[c]
        if pc == len(prog):
            return regs[out_reg], t + 1
    return None, "budget"


# ------------------------------------------------------------------ synthesis
def width_for(examples):
    """Generic: enough bits that every input, memory value and output is within BOUND / 2."""
    big = max([abs(v) for ex in examples for v in list(ex["inputs"].values()) + ex["mem"] + [ex["out"]]] + [8])
    return max(10, big.bit_length() + 5)


def synthesise(task, k, examples, timeout_ms, library=(), ops_override=None, max_refine=40, extra=None):
    """library: acquired programs usable as one instruction dst := Lj(a, b). Their behaviour is NOT
    given to the solver: each is an uninterpreted function, constrained only at points where the
    real program has been executed (lazy refinement: solve, execute the candidate exactly, add the
    library values it actually needed, re-solve). Returns (program, status, stats)."""
    global W, BOUND
    W = width_for(examples)
    BOUND = 1 << (W - 3)
    gen, D, ops, mem_ok, *_ = TASKS[task]
    ops = list(ops_override if ops_override is not None else ops) + (["LOAD"] if mem_ok else [])
    ops += [f"L{j}" for j in range(len(library))]
    M = D + 2                                   # registers visible as operands
    pairs = [(p, q) for p in range(M) for q in range(p + 1, M)]
    s = z3.SolverFor("QF_BV")
    s.set("timeout", timeout_ms)
    CB = 6  # bit width of choice variables and the program counter (values < 64)
    bv = lambda v: z3.BitVecVal(v, W)
    F = [z3.Function(f"F{j}", z3.BitVecSort(W), z3.BitVecSort(W), z3.BitVecSort(W)) for j in range(len(library))]
    op = [z3.BitVec(f"op{i}", CB) for i in range(k)]
    dst = [z3.BitVec(f"dst{i}", CB) for i in range(k)]
    a = [z3.BitVec(f"a{i}", CB) for i in range(k)]
    b = [z3.BitVec(f"b{i}", CB) for i in range(k)]
    pr = [z3.BitVec(f"pr{i}", CB) for i in range(k)]
    nx = [[z3.BitVec(f"nx{i}_{c}", CB) for c in range(3)] for i in range(k)]
    for i in range(k):
        s.add(z3.ULT(op[i], len(ops)), z3.ULT(dst[i], D), z3.ULT(a[i], M), z3.ULT(b[i], M), z3.ULT(pr[i], len(pairs)))
        for c in range(3):
            s.add(z3.ULE(nx[i][c], k))
    # symmetry breaking: nodes numbered in order of discovery (node j > 0 is the target of some
    # earlier node), which removes relabellings of the same graph
    for j in range(1, k):
        s.add(z3.Or([nx[i][c] == j for i in range(j) for c in range(3)]))
    # canonical forms (symmetry breaking only): commutative operands ordered; LOAD ignores b.
    # Applied to EVERY node. (Before 2026-12-02 commit "compute004: canonical forms on every
    # node", a loop-variable slip applied them only to node k-1 and not at all for k = 1: less
    # symmetry removed, no solution excluded. All MID-COMPUTE-004..008 results were produced
    # before this fix.)
    for i in range(k):
        for oi, o in enumerate(ops):
            if o in ("ADD", "MUL"):
                s.add(z3.Implies(op[i] == oi, z3.ULE(a[i], b[i])))
            if o == "LOAD":
                s.add(z3.Implies(op[i] == oi, b[i] == 0))
    HALT = k
    if extra is not None:  # extra constraints over the program's choice variables (MID-COMPUTE-007)
        extra(s, dict(k=k, D=D, M=M, ops=ops, pairs=pairs, op=op, dst=dst, a=a, b=b, pr=pr, nx=nx, HALT=HALT))

    def sel(vals, idx, n):
        e = vals[n - 1]
        for j in range(n - 2, -1, -1):
            e = z3.If(idx == j, vals[j], e)
        return e

    for e_i, ex in enumerate(examples):
        T = steps_bound(ex["size"])
        regs = [bv(0)] * D + [bv(0), bv(1)]
        regs = [bv(ex["inputs"].get(r, 0)) if r < D else regs[r] for r in range(M)]
        pc = z3.BitVecVal(0, CB)
        mem = ex["mem"]
        for t in range(T):
            halted = pc == HALT
            o = sel(op, pc, k); d = sel(dst, pc, k); ai = sel(a, pc, k); bi = sel(b, pc, k)
            x = sel(regs, ai, M); y = sel(regs, bi, M)
            res = []
            for j, name in enumerate(ops):
                if name == "ADD": res.append(x + y)
                elif name == "SUB": res.append(x - y)
                elif name == "MUL": res.append(x * y)
                elif name == "QUOT": res.append(z3_quot_rem(x, y)[0])
                elif name == "MOD": res.append(z3_quot_rem(x, y)[1])
                elif name.startswith("L") and name != "LOAD":
                    res.append(F[int(name[1:])](x, y))
                elif name == "LOAD":
                    v = bv(mem[-1] if mem else 0)
                    for m in range(len(mem) - 2, -1, -1):
                        v = z3.If(x == bv(m), bv(mem[m]), v)
                    res.append(v)
            val = sel(res, o, len(ops))
            # validity of the executed instruction on this example
            for j, name in enumerate(ops):
                if name in ("QUOT", "MOD"):
                    s.add(z3.Implies(z3.And(z3.Not(halted), o == j), z3.And(x >= 0, y > 0) if DIV == "nonneg" else y != 0))
                if name == "LOAD":
                    s.add(z3.Implies(z3.And(z3.Not(halted), o == j), z3.And(x >= 0, x < bv(len(mem)))))
            s.add(z3.Implies(z3.Not(halted), z3.And(val < bv(BOUND), val > bv(-BOUND))))
            new = [z3.If(z3.And(z3.Not(halted), d == r), val, regs[r]) for r in range(D)] + regs[D:]
            pi = sel(pr, pc, k)
            pv = sel([new[p] for p, _ in pairs], pi, len(pairs))
            qv = sel([new[q] for _, q in pairs], pi, len(pairs))
            cell = z3.If(pv < qv, 0, z3.If(pv == qv, 1, 2))
            nxt_here = sel([sel(nx[i], cell, 3) for i in range(k)], pc, k)
            pc_new = z3.BitVec(f"pc_{e_i}_{t}", CB)
            s.add(pc_new == z3.If(halted, pc, nxt_here))
            regs_new = [z3.BitVec(f"r_{e_i}_{t}_{r}", W) for r in range(D)]
            for r in range(D):
                s.add(regs_new[r] == new[r])
            pc, regs = pc_new, regs_new + regs[D:]
        s.add(pc == HALT, regs[0] == bv(ex["out"]))
    stats = dict(refinements=0, library_points=0)
    known = set()
    # the learner probes its own library on small arguments first (values only; it owns these programs)
    for j, lib in enumerate(library):
        for x in range(PROBE):
            for y in range(PROBE):
                v = call_library(lib, x, y)
                # out-of-range or failed values become a sentinel that the overflow constraint
                # forbids, so no program can rely on them
                s.add(F[j](bv(x), bv(y)) == (bv(v) if v is not None and -BOUND < v < BOUND else bv(BOUND)))
                known.add((j, x, y))
    stats["probe_points"] = len(known)
    for _ in range(max_refine):
        r = s.check()
        if r != z3.sat:
            return None, str(r), stats
        m = s.model()
        gv = lambda v: m.eval(v, model_completion=True).as_long()
        prog = []
        for i in range(k):
            p, q = pairs[gv(pr[i])]
            prog.append((ops[gv(op[i])], gv(dst[i]), gv(a[i]), gv(b[i]), p, q, [gv(nx[i][c]) for c in range(3)]))
        if not library:
            return prog, "sat", stats
        calls = []
        ok = all(execute(prog, ex, D, steps_bound(ex["size"]), library, calls)[0] == ex["out"] for ex in examples)
        new = [(j, x, y, v) for j, x, y, v in calls if (j, x, y) not in known and -BOUND < x < BOUND and -BOUND < y < BOUND]
        if ok:
            return prog, "sat", stats
        if not new:
            return None, "refine-stuck", stats
        for j, x, y, v in new:
            known.add((j, x, y))
            s.add(F[j](bv(x), bv(y)) == (bv(v) if v is not None and -BOUND < v < BOUND else bv(BOUND)))
        stats["refinements"] += 1
        stats["library_points"] = len(known)
    return None, "refine-limit", stats


def show(prog, D):
    name = lambda r: f"R{r}" if r < D else ("0" if r == D else "1")
    lines = []
    for i, (op, dst, a, b, p, q, nxt) in enumerate(prog):
        ins = f"R{dst} := M[{name(a)}]" if op == "LOAD" else f"R{dst} := {op}({name(a)}, {name(b)})"
        tgt = ["HALT" if n == len(prog) else f"n{n}" for n in nxt]
        br = tgt[0] if len(set(tgt)) == 1 else f"{name(p)}<{name(q)}: {tgt[0]}; =: {tgt[1]}; >: {tgt[2]}"
        lines.append(f"n{i}: {ins}; then {br}")
    return lines


def learn(task, seed, kmax=4, rounds=10, timeout_ms=300_000):
    gen, D, ops, mem_ok, tr_size, va_size, ex_sizes = TASKS[task]
    rng = random.Random(f"c004:{task}:{seed}")
    pool = [gen(rng, tr_size) for _ in range(60)]
    pool.sort(key=lambda e: e["size"])
    by_size = {}
    for e in pool:
        by_size.setdefault(e["size"], e)
    synth = list(by_size.values())[:4]  # one example per distinct size, smallest sizes first
    valid = [gen(random.Random(f"c004-val:{task}:{seed}:{j}"), va_size) for j in range(30)]
    log, t0, solver_s = [], time.time(), 0.0
    k = 1
    for rnd in range(rounds):
        prog = None
        while k <= kmax:
            t1 = time.time()
            prog, status, _ = synthesise(task, k, synth, timeout_ms)
            solver_s += time.time() - t1
            log.append(dict(round=rnd, k=k, examples=len(synth), status=status, secs=round(time.time() - t1, 2)))
            if prog is not None:
                break
            k += 1
        if prog is None:
            return dict(task=task, seed=seed, solved=False, log=log, secs=round(time.time() - t0, 1), solver_secs=round(solver_s, 1))
        bad = [ex for ex in pool + valid if execute(prog, ex, D, 4 * steps_bound(ex["size"]) + 20)[0] != ex["out"]]
        if not bad:
            break
        synth.append(min(bad, key=lambda e: e["size"]))   # counterexample: the smallest failing input
    else:
        return dict(task=task, seed=seed, solved=False, log=log, program=show(prog, D), secs=round(time.time() - t0, 1), solver_secs=round(solver_s, 1))
    # extrapolation and counterfactual robustness, exact execution
    tests = {}
    for size in ex_sizes:
        trng = random.Random(f"c004-test:{task}:{seed}:{size}")
        ok = n = 0
        for _ in range(20):
            ex = gen(trng, size)
            n += 1
            ok += execute(prog, ex, D, 4 * steps_bound(ex["size"]) + 20)[0] == ex["out"]
        tests[f"size {size}"] = ok / n
    return dict(task=task, seed=seed, solved=True, k=len(prog), examples_used=len(synth), rounds=rnd + 1,
                program=show(prog, D), raw=prog, tests=tests, log=log, secs=round(time.time() - t0, 1),
                solver_secs=round(solver_s, 1))


def main():
    out = sys.argv[1]
    tasks = sys.argv[2:] or list(TASKS)
    res = dict(argv=sys.argv, W=W, rows=[])
    seeds = [int(x) for x in __import__("os").environ.get("C004_SEEDS", "0").split(",")]
    for task in tasks:
        for seed in seeds:
            r = learn(task, seed)
            res["rows"].append(r)
            print(task, seed, "solved" if r["solved"] else "UNSOLVED", r.get("k"), r.get("examples_used"), r.get("tests"), f"{r['secs']}s", flush=True)
            for line in r.get("program", []):
                print("    ", line, flush=True)
            json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
