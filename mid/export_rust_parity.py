"""ENGINE-PARITY-001 fixture: MID-COMPUTE-001's induced rule sets, test problems and Python outcomes,
written in qlm-rule's text form so the Rust engine can execute the SAME learned rules (nothing
re-learned, nothing fixed) and must reproduce every outcome, failures included.

    python3 mid/export_rust_parity.py OUT.txt

Mapping (Python machine -> engine):
- registers R0..R7 -> r0..r7; R6 = 0 and R7 = 1 become read-only registers (the Python machine
  silently ignores writes to them; the exporter asserts no learned rule writes to them);
- memory list M -> cells [0]..[len-1];
- ADD SUB MUL MOD -> APPLY ADD/SUB/MUL/MOD (MOD agrees: every divisor here is positive);
  LOAD dst a -> READ r<dst> r<a>; HALT -> HALT; (DIV is never used by a learned rule; asserted);
- a rule's label is "<task>:<previous action>" (the Python control state), next label likewise;
- a (task, control state) with no accepted rule, or a table cell never seen, has no rule:
  Python reports "no-rule" / "unseen-cell", the engine NoRule. Both are written as "norule".
Intermediate-state parity: each problem also carries FNV-1a-64 (hex) of the register states after
every executed action (HALT included), one line "v0,v1,...,v7\n" per action, in decimal. The engine
rebuilds the same lines from its trace.

Python's step budget (4 x teacher steps + 20) is exported per problem: a budget independent of the
learner, fixed by the protocol of MID-COMPUTE-001, and counted the same way (HALT is a step).
"""
import random, sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from compute_machine import NR, ONE, TASKS, TESTS, TRAIN, Z, make, teacher_steps, traces, unkey  # noqa: E402
from compute_rules import Rules  # noqa: E402

REL = {"<": "<", "=": "=", ">": ">"}


def fnv1a64(data: bytes) -> str:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def rule_lines(R):
    out = []
    for (task, prev), (cond, table) in sorted(R.rules.items(), key=lambda t: (t[0][0], str(t[0][1]))):
        label = f"{task}:{prev or 'start'}"
        for vals, a in sorted(table.items()):
            tests = "".join(f" [r{i} {v} r{j}]" for (i, j), v in zip(cond, vals))
            op, d, x, y = unkey(a)
            if op == "HALT":
                instr, nxt = "HALT", "halt"
            else:
                assert d not in (Z, ONE), "a learned rule writes a constant register"
                assert op != "DIV", "DIV is not exported (floor vs Euclidean)"
                instr = f"READ r{d} r{x}" if op == "LOAD" else f"APPLY {op} r{d} r{x} r{y}"
                nxt = f"{task}:{a}"
            out.append(f"IF {label}{tests} THEN {instr} GOTO {nxt}")
    return out


def main():
    lines = ["-- MID-COMPUTE-001 parity fixture (mid/export_rust_parity.py)"]
    for seed in range(3):
        X, y = traces(random.Random(f"c001-train:{seed}"), TRAIN, 40)
        R = Rules().fit(X, y)
        lines.append(f"RULES {seed}")
        lines += rule_lines(R)
        lines.append("END")
        for task in TASKS:
            for name, lo, hi in TESTS[task]:
                rng = random.Random(f"c001-test:{seed}:{task}:{name}")
                for k in range(20):
                    ex = make(task, rng, lo, hi)
                    ts = teacher_steps(task, ex)
                    budget = 4 * ts + 20
                    states = []
                    r = R.run(task, ex, budget, on_step=lambda regs: states.append(",".join(map(str, regs)) + "\n"))
                    digest = fnv1a64("".join(states).encode())
                    regs = list(ex["regs"]) + [0] * (NR - len(ex["regs"]))
                    regs[Z], regs[ONE] = 0, 1
                    if r["halted"]:
                        expect = f"ok {r['ans']} {r['steps']}"
                    else:
                        kind = {"no-rule": "norule", "unseen-cell": "norule", "budget": "budget", "arith": "arith"}[r["error"]]
                        expect = f"{kind} {r['steps']}"
                    lines.append(f"PROBLEM {seed} {task} {name.replace(' ', '_')} {k} {budget} {','.join(map(str, regs))} "
                                 f"{','.join(map(str, ex['mem'])) or '-'} {digest} {len(states)} {expect}")
    open(sys.argv[1], "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
