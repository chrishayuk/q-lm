"""MID-COMPUTE-009: program acquisition from input/output examples by the NATIVE engine (qlm-synth:
exact-execution search with propagation), against MID-COMPUTE-004's Z3 reference learner.

Experiment harness only: the acquisition runs in the engine (`qlm-synth REQUEST.json`); this
script builds the same examples as MID-COMPUTE-004 (same generators, seeds, initial examples,
pool and step bound T = 4*size + 6), calls the engine, and scores the returned program on the
same extrapolation tests with the Python reference executor (compute004.execute).

    QLM_SYNTH=~/chris-source/qlm-compute/target/release/qlm-synth \
        python3 mid/compute009.py OUT.json [task ...]
Environment: C009_SEEDS (default 0), C009_KMAX (4), C009_BUDGET (expansions per query, 2e9),
C009_SECS (wall-clock limit per task, 900), C009_ORDER (halt_first | reuse_first).
"""
import json, os, random, subprocess, sys, time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import compute004 as C  # noqa: E402

ORDER = os.environ.get("C009_ORDER", "halt_first")   # the search prior: halt_first or reuse_first
BIN = os.path.expanduser(os.environ.get("QLM_SYNTH", "~/chris-source/qlm-compute/target/release/qlm-synth"))


def ex_json(ex):
    return dict(inputs=[[r, v] for r, v in sorted(ex["inputs"].items())], memory=ex["mem"], output=ex["out"],
                budget=C.steps_bound(ex["size"]), size=ex["size"])


def request(task, seed, kmax, budget, secs):
    gen, D, ops, mem_ok, tr_size, va_size, ex_sizes = C.TASKS[task]
    rng = random.Random(f"c004:{task}:{seed}")              # exactly MID-COMPUTE-004's examples
    pool = sorted([gen(rng, tr_size) for _ in range(60)], key=lambda e: e["size"])
    by_size = {}
    for e in pool:
        by_size.setdefault(e["size"], e)
    initial = list(by_size.values())[:4]
    valid = [gen(random.Random(f"c004-val:{task}:{seed}:{j}"), va_size) for j in range(30)]
    return dict(frame=dict(data=D, constants=[0, 1]), ops=list(ops), read=bool(mem_ok), output=0,
                initial=[ex_json(e) for e in initial], pool=[ex_json(e) for e in pool + valid],
                plan=dict(max_nodes=kmax, max_expansions_per_query=budget,
                          max_steps_per_query=10**18, max_rounds=20,
                          result_bits=1 << 14, work_bits=1 << 15, order=ORDER),
                time_limit_secs=secs)


def to_python(nodes):
    """Engine nodes -> compute004 program tuples (an empty cell becomes an invalid target)."""
    k = len(nodes)
    return [(op, dst, a, b, p, q, [k + 1 if t is None else t for t in cells]) for op, dst, a, b, p, q, cells in nodes]


def run(prog, ex, D, budget):
    try:
        return C.execute(prog, ex, D, budget)[0]
    except IndexError:          # an unobserved case reached: no answer
        return None


def main():
    out, tasks = sys.argv[1], sys.argv[2:] or list(C.TASKS)
    seeds = [int(x) for x in os.environ.get("C009_SEEDS", "0").split(",")]
    kmax = int(os.environ.get("C009_KMAX", "4"))
    budget = int(float(os.environ.get("C009_BUDGET", "2e9")))
    secs = float(os.environ.get("C009_SECS", "900"))
    res = dict(argv=sys.argv, order=ORDER, engine=BIN, engine_rev=subprocess.run(
        ["git", "-C", os.path.dirname(os.path.dirname(os.path.dirname(BIN))), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True).stdout.strip(), rows=[])
    for task in tasks:
        gen, D, *_r, ex_sizes = C.TASKS[task]
        for seed in seeds:
            req = request(task, seed, kmax, budget, secs)
            t0 = time.time()
            p = subprocess.run([BIN, "-"], input=json.dumps(req), capture_output=True, text=True)
            wall = time.time() - t0
            if p.returncode != 0:
                row = dict(task=task, seed=seed, error=p.stderr.strip(), wall=round(wall, 2))
            else:
                r = json.loads(p.stdout)
                row = dict(task=task, seed=seed, found=r["found"], secs=round(r["secs"], 2), wall=round(wall, 2),
                           examples_used=r["examples_used"], queries=r["queries"])
                if r["found"]:
                    prog = to_python(r["program"]["nodes"])
                    row.update(k=len(prog), program=C.show(prog, D), rules=r["program"]["rules"])
                    tests = {}
                    for size in ex_sizes:              # MID-COMPUTE-004's extrapolation tests
                        trng = random.Random(f"c004-test:{task}:{seed}:{size}")
                        exs = [gen(trng, size) for _ in range(20)]
                        tests[f"size {size}"] = sum(run(prog, e, D, 4 * C.steps_bound(e["size"]) + 20) == e["out"] for e in exs) / 20
                    row["tests"] = tests
            res["rows"].append(row)
            print(task, seed, {k: v for k, v in row.items() if k not in ("queries", "rules")}, flush=True)
            json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
