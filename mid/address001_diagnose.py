"""Why four relevant-only runs of MID-ADDRESS-001 returned a wrong program. Post hoc, descriptive; reruns no acquisition.

Separates execution limits (does a 100-fold allowance change a held-out answer?), observations (how often does the returned
program disagree with the task on fresh draws of the TRAINING size, and how likely is a 40-draw pool to miss that?) and
selection (does the plain two-call chain, of the same node count, also fit every training draw?).
"""
import json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import address001 as A
import merge001 as M
TRUE = {"mul": lambda m, x, y: x * y, "tri": lambda m, n: n * (n + 1) // 2}
CALLS = {"mul3": [["mul", 0, [1, 2]], ["mul", 0, [0, 3]]], "trimul": [["tri", 0, [1]], ["mul", 0, [0, 2]]]}
LIMIT = 4097


def run(nodes, offered, inputs, limit):
    """The caller's program, with each capability replaced by its exact function (so only the caller is at issue)."""
    regs = [0] * 4 + [0, 1]
    for r, v in inputs:
        regs[r] = v
    at = steps = 0
    while True:
        op, dst, a, b, p, q, cells = nodes[at]
        steps += 1
        if steps > limit:
            return "limit"
        args = [regs[r] for r in (a if isinstance(a, list) else [a, b])]
        if op == "LOAD":
            return "load"
        regs[dst] = args[0] + args[1] if op == "ADD" else args[0] - args[1] if op == "SUB" else TRUE[offered[int(op[1:])]](None, *args)
        t = cells[0 if regs[p] < regs[q] else 1 if regs[p] == regs[q] else 2]
        if t is None:
            return "unobserved"
        if t == len(nodes):
            return regs[0]
        at = t


rows = json.load(open(sys.argv[1]))["rows"]
out = []
for r in rows:
    if r["arm"] != "subset" or not r["found"] or r.get("success"):
        continue
    t, s, nodes, off = r["task"], r["seed"], r["program"], r["offered"]
    plain = [["L%d" % off.index(n), d, a, None, 4, 4, [i + 1] * 3] for i, (n, d, a) in enumerate(CALLS[t])]
    pool, held = A.pool_of(t, f"{s}"), M.draws(t, f"held:{s}", 60, True, 4096)
    bad = [e for e in held if run(nodes, off, e["inputs"], LIMIT) != e["output"]]
    fresh = M.draws(t, f"diagnose:{s}", 20000)
    g = A.TASKDEF[t][1]
    import random
    rng, n, wrong = random.Random(f"diagnose:{t}:{s}"), 20000, 0
    for _ in range(n):
        i, m, v = g(rng, False)
        wrong += run(nodes, off, [(j + 1, x) for j, x in enumerate(i)], LIMIT) != v
    kinds = {}
    for e in bad:
        k = run(nodes, off, e["inputs"], LIMIT)
        k2 = run(nodes, off, e["inputs"], LIMIT * 100)
        name = (k if isinstance(k, str) else "wrong value") + (" -> " + ("fixed" if k2 == e["output"] else "still wrong"))
        kinds[name] = kinds.get(name, 0) + 1
    rate = wrong / n
    out.append(dict(task=t, seed=s, program=nodes, held_wrong=len(bad), recorded=60 - r["judged"]["exact"], held_kinds=kinds, examples_failed=[e["inputs"] for e in bad],
                    pool=len(pool), pool_misfit=sum(run(nodes, off, e["inputs"], LIMIT) != e["output"] for e in pool),
                    disagreement_small_draws=rate, chance_40_draws_miss=round((1 - rate) ** 40, 3),
                    plain_fits_pool=all(run(plain, off, e["inputs"], LIMIT) == e["output"] for e in pool),
                    plain_exact_held=sum(run(plain, off, e["inputs"], LIMIT) == e["output"] for e in held),
                    nodes=len(nodes), plain_nodes=len(plain)))
json.dump(out, open(sys.argv[2], "w"), indent=1)
for o in out:
    print(o)
