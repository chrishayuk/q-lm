"""MID-COMPUTE-005: are acquired programs tied to physical registers, and can their roles be
re-bound by relational matching rather than relearned?

A program acquired by MID-COMPUTE-004 refers to physical data registers (inputs in R1/R2, the
answer read from R0). Under a domain-preserving change of register layout (the same task, with
inputs placed in other registers and the answer read from another register) the program is
unchanged but its registers no longer mean the same things.

Arms, per acquired program and per random layout:
    direct      run the acquired program unchanged on the new layout
    rebind      ROLE BINDING by search: consider every bijection from the program's data
                registers to the new layout's registers; ask for input/output examples of the new
                layout one at a time (counted), keep the bijections whose renamed program
                reproduces them; stop when one survives or all survivors agree on 300 probe
                inputs (no oracle needed for agreement). No role names are supplied.
    relearn     acquire again from scratch on the new layout (MID-COMPUTE-004's search); its cost
                is the comparison

    python3 mid/compute005.py C004_RESULTS.json [...] OUT.json [--relearn]
"""
import itertools, json, random, sys, time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import compute004 as C  # noqa: E402


def rename(prog, sigma, D):
    f = lambda r: sigma[r] if r < D else r
    return [(op, f(dst), f(a), f(b), f(p), f(q), nxt) for op, dst, a, b, p, q, nxt in prog]


def relayout(ex, perm):
    """The same input placed by the permutation perm of data registers (answer read from perm[0])."""
    return dict(ex, inputs={perm[r]: v for r, v in ex["inputs"].items()})


def run_layout(prog, ex, D, perm):
    """Execute prog on ex laid out by perm; the answer is read from register perm[0]."""
    regs_prog = prog
    out = C.execute_reg(regs_prog, relayout(ex, perm), D, 4 * C.steps_bound(ex["size"]) + 20, perm[0])
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    *inputs, out = args
    rows, res = [], dict(argv=sys.argv, rows=[])
    for path in inputs:
        for r in json.load(open(path))["rows"]:
            if not r.get("solved") or r["task"] not in C.TASKS:
                continue
            task = r["task"]
            gen, D, ops, mem_ok, tr_size, va_size, ex_sizes = C.TASKS[task]
            prog = [tuple(n[:6]) + (list(n[6]),) for n in r["raw"]]
            for li, perm in enumerate(itertools.permutations(range(D))):
                if perm == tuple(range(D)):
                    continue
                rng = random.Random(f"c005:{task}:{li}")
                tests = [gen(rng, va_size) for _ in range(40)]
                probes = [gen(rng, va_size) for _ in range(300)]
                direct = sum(run_layout(prog, ex, D, perm) == ex["out"] for ex in tests) / len(tests)
                # role binding by search over bijections, oracle examples counted
                H = list(itertools.permutations(range(D)))
                queries, t0 = 0, time.time()
                agree = lambda H: all(len({run_layout(rename(prog, s, D), ex, D, perm) for s in H}) == 1 for ex in probes)
                while H and not agree(H) and queries < 50:
                    ex = gen(rng, tr_size)
                    queries += 1
                    H = [s for s in H if run_layout(rename(prog, s, D), ex, D, perm) == ex["out"]]
                bound = H[0] if H else None
                rebind = (sum(run_layout(rename(prog, bound, D), ex, D, perm) == ex["out"] for ex in tests) / len(tests)) if bound else 0.0
                ext = {}
                if bound:
                    for size in ex_sizes:
                        trng = random.Random(f"c005-x:{task}:{li}:{size}")
                        exs = [gen(trng, size) for _ in range(20)]
                        ext[f"size {size}"] = sum(run_layout(rename(prog, bound, D), ex, D, perm) == ex["out"] for ex in exs) / 20
                row = dict(task=task, layout=list(perm), direct=direct, rebind=rebind, rebind_queries=queries,
                           rebind_secs=round(time.time() - t0, 2), survivors=len(H), binding=list(bound) if bound else None,
                           extrapolation=ext, relearn_reference=dict(solver_secs=r["solver_secs"], examples=r["examples_used"]))
                res["rows"].append(row)
                print(task, perm, "direct", direct, "rebind", rebind, "queries", queries, ext, flush=True)
    json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
