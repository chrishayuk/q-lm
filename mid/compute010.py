"""MID-COMPUTE-010, five seeds: does an acquired multiplication, promoted to an operation, make power and
factorial acquirable from ADD and SUB? Protocol: docs/mid/compute-010.md, "Five seeds".

Experiment harness only: every acquisition runs in the engine (`qlm-synth`). Per seed, multiplication and an
irrelevant program (a + b + 1) are acquired from sampled examples; power and factorial are then attempted in three
arms with the same examples and budgets: `promoted` (the seed's own multiplication offered as an operation),
`irrelevant` (the seed's a + b + 1 instead) and `none`. Programs are scored on held-out inputs by the Python
executor below, which is independent of the engine.

    python3 mid/compute010.py OUT.json            (two engine processes at a time)
Environment: QLM_SYNTH, C010_SEEDS (default 0,1,2,3,4).
"""
import concurrent.futures, json, math, os, random, subprocess, sys, threading, time

BIN = os.path.expanduser(os.environ.get("QLM_SYNTH", "~/chris-source/qlm/target/release/qlm-synth"))
CONST = [0, 1]
STEPS = {"base": 6, "per_unit": 4, "max": 1 << 18}      # the call allowance (as in the development run)
PLAN = dict(max_nodes=4, max_expansions_per_query=100_000_000, max_steps_per_query=20_000_000_000, max_rounds=30,
            result_bits=4096, work_bits=8192, order="reuse_first")
SECS = 1500                                             # wall-clock guard per acquisition (recorded if reached)


def ex(inputs, out, size):
    size += abs(out)
    return dict(inputs=[[r + 1, v] for r, v in enumerate(inputs)], memory=[], output=out, budget=4 * size + 6, size=size)


def mul(n, k): return ex((n, k), n * k, n)
def inc(a, b): return ex((a, b), a + b + 1, a + b)
def power(b, e): return ex((b, e), b ** e, e)
def fact(n): return ex((n,), math.factorial(n), n)


# name: (example, sampler, data registers, held-out inputs)
TASKS = {
    "mul": (mul, lambda r: (r.randint(0, 6), r.randint(1, 9)), 3, [(n, k) for n in (7, 20, 100, 500) for k in (1, 7, 13)]),
    "inc": (inc, lambda r: (r.randint(0, 6), r.randint(0, 6)), 3, [(a, b) for a in (7, 100, 5000) for b in (0, 9, 777)]),
    "power": (power, lambda r: (r.randint(1, 4), r.randint(0, 4)), 4, [(b, e) for b in (1, 2, 3, 4) for e in range(5, 10)]),
    "factorial": (fact, lambda r: (r.randint(0, 5),), 4, [(n,) for n in range(6, 10)]),
}


def samples(task, seed):
    make, draw, _, _ = TASKS[task]
    rng = random.Random(f"c010:{task}:{seed}")
    pool = [make(*a) for a in dict.fromkeys(draw(rng) for _ in range(30))]
    pool.sort(key=lambda e: e["size"])                  # stable: ties keep the sampled order
    by_size = {}
    for e in pool:
        by_size.setdefault(e["size"], e)
    return list(by_size.values())[:4], pool


def acquire(task, seed, library, max_nodes):
    initial, pool = samples(task, seed)
    req = dict(frame=dict(data=TASKS[task][2], constants=CONST), ops=["ADD", "SUB"], read=False, output=0, initial=initial,
               pool=pool, plan=dict(PLAN, max_nodes=max_nodes), time_limit_secs=SECS, library=library)
    t0 = time.time()
    try:
        p = subprocess.run(["nice", "-n", "10", BIN, "-"], input=json.dumps(req), capture_output=True, text=True, timeout=SECS + 60)
    except subprocess.TimeoutExpired:
        return dict(found=False, error="wall-clock timeout", secs=time.time() - t0, queries=[], examples_used=None)
    if p.returncode:
        return dict(found=False, error=p.stderr.strip(), secs=time.time() - t0, queries=[], examples_used=None)
    return json.loads(p.stdout)


def execute(nodes, inputs, data, budget, library):
    """Exact, engine-independent execution; None: no answer (empty cell, budget or allowance spent). HALT is a step."""
    regs, k, at, steps = [0] * data + CONST, len(nodes), 0, 0
    for r, v in inputs:
        regs[r] = v
    while True:
        op, dst, a, b, p, q, cells = nodes[at]
        steps += 1
        if steps > budget:
            return None
        x, y = regs[a], regs[b]
        if op == "ADD":
            v = x + y
        elif op == "SUB":
            v = x - y
        else:
            lib = library[int(op[1:])]
            allow = min(STEPS["base"] + STEPS["per_unit"] * (abs(x) + abs(y)), STEPS["max"])
            v = execute(lib["nodes"], [[1, x], [2, y]], lib["frame"]["data"], allow, ())
            if v is None:
                return None
        regs[dst] = v
        t = cells[0 if regs[p] < regs[q] else 1 if regs[p] == regs[q] else 2]
        if t is None:
            return None
        if t == k:
            return regs[0] if steps < budget else None
        at = t


def score(task, r, library):
    make, _, data, held = TASKS[task]
    if not r["found"]:
        return None
    hits = []
    for a in held:
        e = make(*a)
        hits.append(execute(r["program"]["nodes"], e["inputs"], data, e["budget"] + 1, library) == e["output"])
    return sum(hits) / len(hits)


def promote(r, data):
    return dict(frame=dict(data=data, constants=CONST), nodes=r["program"]["nodes"],
                interface=dict(inputs=[1, 2], output=0, steps=STEPS))


def main():
    out = sys.argv[1]
    seeds = [int(s) for s in os.environ.get("C010_SEEDS", "0,1,2,3,4").split(",")]
    rows, lock = [], threading.Lock()
    res = dict(argv=sys.argv, engine=BIN, plan=PLAN, steps=STEPS, rows=rows,
               engine_sha256=subprocess.run(["shasum", "-a", "256", BIN], capture_output=True, text=True).stdout.split()[0])

    def done(task, seed, arm, r, library):
        nodes = r["program"]["nodes"] if r["found"] else None
        row = dict(task=task, seed=seed, arm=arm, found=r["found"], error=r.get("error"), held_out=score(task, r, library),
                   secs=round(r["secs"], 1), examples_used=r["examples_used"], nodes=nodes,
                   calls=sum(n[0].startswith("L") and n[0] != "LOAD" for n in nodes) if nodes else None,
                   last_status=r["queries"][-1]["status"] if r["queries"] else None, queries=r["queries"])
        with lock:
            rows.append(row)
            print({k: v for k, v in row.items() if k not in ("queries", "nodes")}, flush=True)
            tmp = out + ".tmp"
            json.dump(res, open(tmp, "w"), indent=0)
            os.replace(tmp, out)

    jobs = []
    for seed in seeds:
        ops = {}
        for task, n in (("mul", 2), ("inc", 3)):
            r = acquire(task, seed, [], n)
            done(task, seed, "acquire", r, ())
            ops[task] = [promote(r, TASKS[task][2])] if r["found"] else None
        for task in ("power", "factorial"):
            for arm, lib in (("promoted", ops["mul"]), ("irrelevant", ops["inc"]), ("none", [])):
                if lib is not None:
                    jobs.append((task, seed, arm, lib))

    def one(j):
        task, seed, arm, lib = j
        done(task, seed, arm, acquire(task, seed, lib, 4), lib)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(one, jobs))


if __name__ == "__main__":
    main()
