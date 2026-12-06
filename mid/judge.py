"""Executes acquired programs under the ENGINE's arithmetic contract (Euclidean QUOT and MOD; undefined for a zero divisor).

Until 2026-12-06 `compute004.execute`, the reference judge of COMPUTE-004, 009 and CONFIRM-009, refused a negative dividend or
divisor. It is Euclidean too now; `C004_DIV=nonneg` restores the old contract for reproducing the recorded runs
(docs/mid/mod-quot-2026-12-06.md).

    python3 mid/judge.py        self-check
"""
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])


def quot_rem(x, y):
    """x = q*y + r with 0 <= r < |y|."""
    r = x % abs(y)
    return (x - r) // y, r


def execute(prog, ex, D, budget):
    """As compute004.execute, without library calls. (R0, steps), or (None, reason)."""
    regs = [0] * D + [0, 1]
    for r, v in ex["inputs"].items():
        regs[r] = v
    pc = 0
    for t in range(budget):
        op, dst, a, b, p, q, nxt = prog[pc]
        x, y = regs[a], regs[b]
        if op == "LOAD":
            if not 0 <= x < len(ex["mem"]):
                return None, "load"
            v = ex["mem"][x]
        elif op == "ADD":
            v = x + y
        elif op == "SUB":
            v = x - y
        elif op == "MUL":
            v = x * y
        elif op in ("QUOT", "MOD"):
            if y == 0:
                return None, "div"
            v = quot_rem(x, y)[op == "MOD"]
        else:
            raise ValueError(op)
        regs[dst] = v
        pc = nxt[0 if regs[p] < regs[q] else 1 if regs[p] == regs[q] else 2]
        if pc == len(prog):
            return regs[0], t + 1
        if not 0 <= pc < len(prog):
            return None, "unobserved case"
    return None, "budget"


def main():
    import random
    import compute004 as C
    for x in range(-40, 41):
        for y in (*range(-9, 0), *range(1, 10)):
            q, r = quot_rem(x, y)
            assert x == q * y + r and 0 <= r < abs(y)
    assert [quot_rem(x, y) for x, y in ((7, 2), (-7, 2), (7, -2), (-7, -2))] == [(3, 1), (-4, 1), (-3, 1), (4, 1)]
    rng, answered, only_new = random.Random(0), 0, 0
    for _ in range(50_000):
        k = rng.randint(1, 3)
        prog = [(rng.choice(["ADD", "SUB", "MUL", "QUOT", "MOD", "LOAD"]), rng.randrange(3), rng.randrange(5), rng.randrange(5),
                 rng.randrange(5), rng.randrange(5), [rng.randrange(k + 1) for _ in range(3)]) for _ in range(k)]
        ex = dict(inputs={1: rng.randint(0, 9), 2: rng.randint(0, 9)}, mem=[rng.randint(0, 9) for _ in range(5)])
        old, new = C.execute(prog, ex, 3, 12), execute(prog, ex, 3, 12)
        if old[0] is not None:
            assert old == new                       # wherever the old judge answers, so does this one, identically
            answered += 1
        else:
            assert new[0] is None or old[1] == "div"    # they differ only where the old one refuses a division
            only_new += new[0] is not None
    print("ok:", answered, "answered by both, identically;", only_new, "answered only under the engine's contract")


if __name__ == "__main__":
    main()
