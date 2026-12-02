"""ENGINE-PARITY-002 fixture: programs ACQUIRED FROM INPUT/OUTPUT ALONE (MID-COMPUTE-004 and -007),
written as qlm-rule text, with their reported extrapolation test problems and Python outcomes. The
Rust engine must execute the same acquired programs (nothing re-learned or corrected) and reproduce
every outcome and every intermediate register state.

    python3 mid/export_rust_c004.py OUT.txt C004_RESULTS.json [...] -- C007_RESULTS.json [...]

Sources:
- MID-COMPUTE-004 rows carry the raw program (op, dst, a, b, p, q, next[3]).
- MID-COMPUTE-007 rows carry only the printed program (compute004.show); it is parsed back, and the
  parse is checked by re-running the reported test sets and requiring the reported scores.

Mapping (k-node program -> rules):
- registers 0..D-1 data, D = constant 0, D+1 = constant 1 -> r0..r(D+1), the last two read-only;
- "start" runs node 0's instruction and goes to label n0;
- after node i, cell c in (<, =, >) of [r_p ? r_q] runs node next[c]'s instruction and goes to
  n<next[c]>, or HALTs. A node whose cells all agree becomes a single rule without a test;
- LOAD dst a -> READ r<dst> r<a>; ADD SUB MUL MOD -> APPLY.
Counting: the engine counts HALT as a step, compute004.execute does not; the reference below counts
actions the engine's way (instructions + HALT) under a budget of compute004's budget + 1, and is
asserted to agree with compute004.execute on every halted run.
Intermediate states: FNV-1a-64 over one line "v0,...,v(D+1)\\n" per action, HALT included.
"""
import json, random, re, sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import compute004 as C  # noqa: E402
import compute007  # noqa: E402,F401  (registers tri, square, pow2, sum_plus in C.TASKS)

REL = ["<", "=", ">"]


def fnv1a64(data: bytes) -> str:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def parse_show(lines, D):
    """Inverse of compute004.show. An unconditional node gets p = q = constant 0 (never read)."""
    reg = lambda s: D if s == "0" else D + 1 if s == "1" else int(s[1:])
    tgt = lambda s, k: k if s == "HALT" else int(s[1:])
    k, prog = len(lines), []
    for ln in lines:
        m = re.match(r"n\d+: R(\d+) := (?:M\[(\w+)\]|(\w+)\((\w+), (\w+)\)); then (.*)$", ln)
        assert m, ln
        dst = int(m.group(1))
        if m.group(2):
            op, a, b = "LOAD", reg(m.group(2)), D
        else:
            op, a, b = m.group(3), reg(m.group(4)), reg(m.group(5))
        br = m.group(6)
        m2 = re.match(r"(\w+)<(\w+): (\w+); =: (\w+); >: (\w+)$", br)
        if m2:
            p, q = reg(m2.group(1)), reg(m2.group(2))
            nxt = [tgt(m2.group(i), k) for i in (3, 4, 5)]
        else:
            p = q = D
            nxt = [tgt(br, k)] * 3
        prog.append((op, dst, a, b, p, q, nxt))
    return prog


def rules(prog, D):
    k = len(prog)

    def instr(j):
        if j == k:
            return "HALT GOTO halt"
        op, dst, a, b = prog[j][:4]
        assert dst < D, "an acquired program writes a constant register"
        body = f"READ r{dst} r{a}" if op == "LOAD" else f"APPLY {op} r{dst} r{a} r{b}"
        return f"{body} GOTO n{j}"
    out = [f"IF start THEN {instr(0)}"]
    for i, (op, dst, a, b, p, q, nxt) in enumerate(prog):
        if len(set(nxt)) == 1:
            out.append(f"IF n{i} THEN {instr(nxt[0])}")
        else:
            out += [f"IF n{i} [r{p} {REL[c]} r{q}] THEN {instr(nxt[c])}" for c in range(3)]
    return out


def reference(prog, ex, D, budget):
    """compute004.execute, counting actions as the engine does (HALT is an action)."""
    regs = [0] * D + [0, 1]
    for r, v in ex["inputs"].items():
        regs[r] = v
    mem, pc, states, k = ex["mem"], 0, [], len(prog)
    for t in range(budget + 1):
        if pc == k:
            states.append(",".join(map(str, regs)) + "\n")
            return f"ok {regs[0]} {t + 1}", states
        op, dst, a, b, p, q, nxt = prog[pc]
        x, y = regs[a], regs[b]
        if op == "LOAD":
            if not 0 <= x < len(mem):
                return f"load {t}", states
            v = mem[x]
        elif op == "ADD": v = x + y
        elif op == "SUB": v = x - y
        elif op == "MUL": v = x * y
        elif op == "MOD":
            if x < 0 or y <= 0:
                return f"div {t}", states
            v = x % y
        else:
            raise ValueError(op)
        regs[dst] = v
        states.append(",".join(map(str, regs)) + "\n")
        c = 0 if regs[p] < regs[q] else 1 if regs[p] == regs[q] else 2
        pc = nxt[c]
    return f"budget {budget + 1}", states


def programs(c004, c007):
    out = []
    for path in c004:
        for r in json.load(open(path))["rows"]:
            if r.get("solved"):
                D = C.TASKS[r["task"]][1]
                prog = [tuple(n[:6]) + (list(n[6]),) for n in r["raw"]]
                assert C.show(prog, D) == r["program"]
                out.append((f"c004:{r['task']}:{r['seed']}", r["task"], r["seed"], "c004-test", prog, r["tests"]))
    seen = set()
    for path in c007:
        for r in json.load(open(path))["rows"]:
            key = (r["task"], r["seed"], r["arm"])
            if r.get("solved") and key not in seen:
                seen.add(key)
                D = C.TASKS[r["task"]][1]
                prog = parse_show(r["program"], D)
                assert C.show(prog, D) == r["program"], (r["program"], C.show(prog, D))
                out.append((f"c007:{r['task']}:{r['seed']}:{r['arm']}", r["task"], r["seed"], "c007-test", prog, r["tests"]))
    return out


def main():
    args = sys.argv[1:]
    out, rest = args[0], args[1:]
    cut = rest.index("--") if "--" in rest else len(rest)
    progs = programs(rest[:cut], rest[cut + 1:])
    lines = ["-- ENGINE-PARITY-002 fixture: programs acquired from input/output (mid/export_rust_c004.py)"]
    n_prob = n_ok = 0
    for pid, task, seed, tseed, prog, reported in progs:
        gen, D, ops, mem_ok, tr_size, va_size, ex_sizes = C.TASKS[task]
        lines.append(f"PROGRAM {pid} {D + 2} {D} {D + 1}")
        lines += rules(prog, D)
        lines.append("END")
        sets = [(f"train{tr_size}", random.Random(f"parity:{pid}:train"), tr_size)]
        sets += [(f"size{size}", random.Random(f"{tseed}:{task}:{seed}:{size}"), size) for size in ex_sizes]
        for name, rng, size in sets:
            ok = 0
            for j in range(20):
                ex = gen(rng, size)
                budget = 4 * C.steps_bound(ex["size"]) + 20
                expect, states = reference(prog, ex, D, budget)
                py, steps = C.execute(prog, ex, D, budget)
                if expect.startswith("ok"):
                    assert expect == f"ok {py} {steps + 1}", (pid, expect, py, steps)
                else:
                    assert py is None
                ok += expect.startswith("ok") and int(expect.split()[1]) == ex["out"]
                regs = [0] * D + [0, 1]
                for r, v in ex["inputs"].items():
                    regs[r] = v
                lines.append(f"PROBLEM {pid} {name} {j} {budget + 1} {','.join(map(str, regs))} "
                             f"{','.join(map(str, ex['mem'])) or '-'} {fnv1a64(''.join(states).encode())} "
                             f"{len(states)} {ex['out']} {expect}")
                n_prob += 1
                n_ok += expect.startswith("ok")
            if name != f"train{tr_size}":
                assert ok / 20 == reported[f"size {size}"], (pid, name, ok / 20, reported)
            print(pid, name, ok / 20, flush=True)
    open(out, "w").write("\n".join(lines) + "\n")
    print(f"{len(progs)} programs, {n_prob} problems, {n_ok} halted", flush=True)


if __name__ == "__main__":
    main()
