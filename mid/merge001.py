"""MID-MERGE-001: can a task be acquired using capabilities that different learners acquired independently?

Experiment harness only: acquisition and merging run in the engine (`qlm-synth`). Protocol:
docs/mid/merge-001-protocol.md. Every budget is fixed, the same in every arm and independent of the answers.
Programs are judged by the Python executor below, independent of the engine.

    python3 mid/merge001.py OUT.json m3|scale|gen [task ...]
Environment: QLM_SYNTH (engine binary), M001_SEEDS, M001_SLOTS (calls remembered per query; changes no outcome).
"""
import concurrent.futures, hashlib, json, os, random, subprocess, sys, tempfile, threading, time

BIN = os.path.expanduser(os.environ.get("QLM_SYNTH", "~/chris-source/qlm/target/release/qlm-synth"))
SLOTS = int(os.environ.get("M001_SLOTS", str(1 << 18)))
CONST = [0, 1]
STEPS = {"base": 6, "per_unit": 4, "max": 1 << 14}
TRAIN_BUDGET, TEST_BUDGET = 64, 4096            # caller steps per example: fixed
PLAN = dict(max_nodes=4, max_expansions_per_query=30_000_000, max_steps_per_query=10_000_000_000, max_rounds=30,
            result_bits=4096, work_bits=8192, order="reuse_first")
SECS = 900


def chain(rng, n):
    m = list(range(n))
    rng.shuffle(m)
    return m


def hop(m, s, k):
    for _ in range(k):
        s = m[s]
    return s


def ex(inputs, memory, out, budget=TRAIN_BUDGET):
    """`size` orders examples: the magnitude of the inputs, never of the answer."""
    return dict(inputs=[[i + 1, v] for i, v in enumerate(inputs)], memory=memory, output=out, budget=budget,
                size=sum(abs(v) for v in inputs))


# name: (generator(rng, big) -> (inputs, memory, answer), data registers, reads memory, interface inputs)
def t_mul(r, big):
    a, b = (r.randint(0, 60), r.randint(0, 60)) if big else (r.randint(0, 6), r.randint(0, 9))
    return (a, b), [], a * b


def t_hop(r, big):
    n = r.randint(20, 40) if big else r.randint(4, 8)
    m, s, k = chain(r, n), r.randrange(n), r.randint(0, 30 if big else 5)
    return (s, k), m, hop(m, s, k)


def t_look(r, big):                       # irrelevant, reads memory: M[a] + b
    n = r.randint(20, 40) if big else r.randint(4, 8)
    m, a, b = chain(r, n), r.randrange(n), r.randint(0, 100 if big else 9)
    return (a, b), m, m[a] + b


def linear(p, q, c):
    def t(r, big):
        a, b = (r.randint(0, 1000), r.randint(0, 1000)) if big else (r.randint(0, 6), r.randint(0, 6))
        return (a, b), [], p * a + q * b + c
    return t


def t_scale(r, big):                      # c * (value after k hops)
    (s, k), m, v = t_hop(r, big)
    c = r.randint(0, 50 if big else 5)
    return (s, k, c), m, c * v


def t_far(r, big):                        # the node after a * b hops
    n = r.randint(20, 40) if big else r.randint(4, 8)
    m, s = chain(r, n), r.randrange(n)
    a, b = (r.randint(0, 12), r.randint(0, 12)) if big else (r.randint(0, 3), r.randint(0, 3))
    return (s, a, b), m, hop(m, s, a * b)


def t_pair(r, big):                       # (node k hops from s) * (node k hops from t)
    n = r.randint(20, 40) if big else r.randint(4, 8)
    m, s, t = chain(r, n), r.randrange(n), r.randrange(n)
    k = r.randint(0, 30 if big else 4)
    return (s, t, k), m, hop(m, s, k) * hop(m, t, k)


def t_farscale(r, big):                   # generation 3: c * (the node after a * b hops)
    (s, a, b), m, v = t_far(r, big)
    c = r.randint(0, 50 if big else 5)
    return (s, a, b, c), m, c * v


def t_farfar(r, big):                     # generation 3: a * b hops, then c * b more
    n = r.randint(20, 40) if big else r.randint(4, 8)
    m, s = chain(r, n), r.randrange(n)
    a, b, c = (r.randint(0, 9) if big else r.randint(0, 3) for _ in range(3))
    return (s, a, b, c), m, hop(m, s, a * b + c * b)


TASKS = {"mul": (t_mul, 3, False), "hop": (t_hop, 3, True), "look": (t_look, 3, True), "inc": (linear(1, 1, 1), 3, False),
         "scale": (t_scale, 4, True), "far": (t_far, 4, True), "pair": (t_pair, 4, True),
         "farscale": (t_farscale, 5, True), "farfar": (t_farfar, 5, True)}
LINEAR = [(p, q, c) for p in (0, 1, 2, 3) for q in (-2, -1, 1, 2) for c in (-1, 0, 1, 2) if (p, q, c) not in ((0, 1, 0), (1, 1, 1))]
for p, q, c in LINEAR:
    TASKS[f"lin{p},{q},{c}"] = (linear(p, q, c), 3, False)


def draws(task, label, n, big=False, budget=TRAIN_BUDGET):
    gen, rng, out = TASKS[task][0], random.Random(f"m001:{label}:{task}"), []
    for _ in range(n):
        i, m, v = gen(rng, big)
        e = ex(i, m, v, budget)
        if e not in out:
            out.append(e)
    return out


def engine(args, text=None, secs=SECS):
    """Runs the engine; `rss` on the result is its peak memory in bytes (macOS `time -l`)."""
    p = subprocess.run(["/usr/bin/time", "-l", "nice", "-n", "10", BIN, *args], input=text, capture_output=True, text=True, timeout=secs)
    rss = [int(x.split()[0]) for x in p.stderr.splitlines() if "maximum resident set size" in x]
    p.rss = rss[0] if rss else None
    return p


def acquire(task, label, store=None, ids=(), nodes=3, plan=None):
    gen, data, read = TASKS[task]
    pool = draws(task, label, 40)
    pool.sort(key=lambda e: e["size"])
    by = {}
    for e in pool:
        by.setdefault(e["size"], e)
    req = dict(frame=dict(data=data, constants=CONST), ops=["ADD", "SUB"], read=read, output=0, initial=list(by.values())[:4],
               pool=pool, plan=dict(PLAN, **(plan or {}), max_nodes=nodes, call_slots=SLOTS), time_limit_secs=SECS,
               capabilities=store or {}, library=[dict(capability=i) for i in ids])
    t0 = time.time()
    try:
        p = engine(["-"], json.dumps(req), SECS + 60)
    except subprocess.TimeoutExpired:
        return dict(found=False, error="wall clock", secs=time.time() - t0, queries=[], program=None)
    if p.returncode:
        return dict(found=False, error=p.stderr.strip(), secs=time.time() - t0, queries=[], program=None)
    return dict(json.loads(p.stdout), rss=p.rss)


# ------------------------------------------------------------------ independent execution
def execute(prog, regs_in, memory, budget, work, off=frozenset()):
    """prog: {frame, nodes, operations}. Calls of top-level operations in `off` become no-ops. None: no answer."""
    d = prog["frame"]["data"]
    regs, nodes, at, steps = [0] * d + list(prog["frame"]["constants"]), prog["nodes"], 0, 0
    for r, v in regs_in:
        regs[r] = v
    k = len(nodes)
    while True:
        op, dst, a, b, p, q, cells = nodes[at]
        steps += 1
        work[0] += 1
        if steps > budget or work[0] > 20_000_000:
            return None
        if op == "ADD":
            v = regs[a] + regs[b]
        elif op == "SUB":
            v = regs[a] - regs[b]
        elif op == "LOAD":
            if not 0 <= regs[a] < len(memory):
                return None
            v = memory[regs[a]]
        else:
            j = int(op[1:])
            if j in off:
                v = regs[dst]
            else:
                lib = prog["operations"][j]
                i = lib["interface"]
                args = [regs[r] for r in (a if isinstance(a, list) else [a, b])]
                s = i["steps"]
                allow = min(s["base"] + s["per_unit"] * sum(map(abs, args)), s["max"])
                mem = memory if i["memory"] == "read_only" else []
                v = execute(dict(lib, out=i["output"]), list(zip(i["inputs"], args)), mem, allow, work)
                if v is None:
                    return None
        regs[dst] = v
        t = cells[0 if regs[p] < regs[q] else 1 if regs[p] == regs[q] else 2]
        if t is None:
            return None
        if t == k:
            return regs[prog.get("out", 0)] if steps < budget else None
        at = t


def judge(task, prog, label, n=60, big=True):
    """Exact on held-out inputs; and, per operation called, whether making its calls no-ops breaks an answer."""
    tests = draws(task, label, n, big, TEST_BUDGET)
    run = lambda off=frozenset(): [execute(prog, e["inputs"], e["memory"], TEST_BUDGET + 1, [0], off) == e["output"] for e in tests]
    ok = run()
    used = sorted({int(x[0][1:]) for x in prog["nodes"] if x[0].startswith("L") and x[0] != "LOAD"})
    return dict(exact=sum(ok), held=len(ok), needed={j: sum(o and not w for o, w in zip(ok, run(frozenset([j])))) for j in used})


def operation(prog, memory, inputs):
    return dict(frame=prog["frame"], nodes=prog["nodes"], operations=prog["operations"],
                interface=dict(inputs=inputs, output=0, steps=STEPS, memory="read_only" if memory else "none"))


def merge(*docs):
    """Documents merged by the engine: (store, ids of the library entries, in order)."""
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, doc in enumerate(docs):
            paths.append(os.path.join(d, f"{i}.json"))
            json.dump(doc, open(paths[-1], "w"))
        p = engine(["merge", *paths])
        if p.returncode:
            raise RuntimeError(p.stderr)
        r = json.loads(p.stdout)
        return r["capabilities"], r["ids"]


def cost(r):
    q = r["queries"]
    return dict(expansions=sum(x["expansions"] for x in q), steps=sum(x["steps"] for x in q), saved=sum(x["steps_saved"] for x in q),
                calls=sum(x["calls"] for x in q), hits=sum(x["call_hits"] for x in q), secs=round(r["secs"], 2), rss=r.get("rss"))


def learner(tasks, label):
    """One learner's library: each capability acquired from its own examples, qualified on separate inputs."""
    lib, rows = [], []
    for t in tasks:
        r = acquire(t, label)
        row = dict(task=t, label=label, found=r["found"], error=r.get("error"), cost=cost(r))
        if r["found"]:
            g = judge(t, r["program"], label + ":qualify")
            row.update(qualified=g["exact"] == g["held"], nodes=len(r["program"]["nodes"]))
            if row["qualified"]:
                lib.append((t, operation(r["program"], TASKS[t][2], [1, 2])))
        rows.append(row)
    store, ids = merge(dict(library=[o for _, o in lib]))
    return dict(store=store, ids=dict(zip((t for t, _ in lib), ids)), rows=rows)


def attempt(task, seed, arm, store, ids, nodes):
    r = acquire(task, f"new:{seed}", store, ids, nodes)
    row = dict(task=task, seed=seed, arm=arm, found=r["found"], error=r.get("error"), cost=cost(r), library=len(ids),
               statuses=[(q["nodes"], q["status"]) for q in r["queries"]])
    if r["found"]:
        g = judge(task, r["program"], f"held:{seed}")
        row.update(judged=g, program=r["program"]["nodes"], names=list(ids),
                   task_success=g["exact"] == g["held"],
                   needed={ids[j]: n for j, n in g["needed"].items()} if ids else {})
    return row, r


def record(out, res, lock, row, quiet=("statuses", "program", "names")):
    with lock:
        res["rows"].append(row)
        print({k: v for k, v in row.items() if k not in quiet}, flush=True)
        json.dump(res, open(out + ".tmp", "w"), indent=0)
        os.replace(out + ".tmp", out)


def arms_for(seed, res):
    """Each learner has its own label (its own examples); nothing is shared."""
    A, B = learner(["mul"], f"A{seed}"), learner(["hop"], f"B{seed}")
    I = learner(["inc", "look"], f"I{seed}")
    J = learner(["hop", "mul"], f"J{seed}")
    for who, l in (("A", A), ("B", B), ("irrelevant", I), ("joint", J)):
        res["libraries"].append(dict(seed=seed, learner=who, ids=l["ids"], rows=l["rows"]))
    ab, _ = merge(dict(capabilities=A["store"]), dict(capabilities=B["store"]))
    ba, _ = merge(dict(capabilities=B["store"]), dict(capabilities=A["store"]))
    res["libraries"].append(dict(seed=seed, merged_same_both_orders=ab == ba, size=len(ab), store=ab))
    return dict(A=(A["store"], list(A["ids"].values())), B=(B["store"], list(B["ids"].values())),
                AB=(ab, list(A["ids"].values()) + list(B["ids"].values())), joint=(J["store"], list(J["ids"].values())[::-1]),
                irrelevant=(I["store"], list(I["ids"].values())), none=({}, []))


def scale_jobs(seed, res, tasks):
    """A+B among irrelevant capabilities, each acquired and qualified by a separate learner; three orders."""
    arms = arms_for(seed, res)
    store, relevant = arms["AB"]
    rng = random.Random(f"m001:scale:{seed}")
    names = [f"lin{p},{q},{c}" for p, q, c in LINEAR]
    rng.shuffle(names)
    irrelevant, seen = [], set()
    for n in names:
        if len(irrelevant) >= 30:
            break
        lib = learner([n], f"S{seed}")
        for i in lib["ids"].values():
            if i not in seen:
                seen.add(i)
                irrelevant.append((n, i, lib["store"]))
    res["libraries"].append(dict(seed=seed, learner="scale", irrelevant=[n for n, _, _ in irrelevant]))
    jobs = []
    for size in (2, 4, 8, 16, 32):
        extra = irrelevant[:size - 2]
        big, _ = merge(dict(capabilities=store), *[dict(capabilities=s) for _, _, s in extra])
        others = [i for _, i, _ in extra]
        mixed = relevant + others
        random.Random(f"m001:mix:{seed}:{size}").shuffle(mixed)
        for order, ids in (("first", relevant + others), ("last", others + relevant), ("mixed", mixed)):
            if size == 2 and order != "first":
                continue
            for task in tasks:
                jobs.append((task, seed, f"size {size} {order}", big, ids))
    return jobs


def generation_jobs(seed, res, tasks):
    """Generation 3: `far` was acquired from A's and B's capabilities; it is promoted and used in turn."""
    arms = arms_for(seed, res)
    store, ids = arms["AB"]                                 # ids: mul, hop
    row, r = attempt("far", seed, "AB", store, ids, 3)
    res["libraries"].append(dict(seed=seed, learner="generation 2", row=row))
    if not (r["found"] and row["task_success"]):
        return []
    g = judge("far", r["program"], f"gen:{seed}:qualify")
    if g["exact"] != g["held"]:
        return []
    doc = dict(capabilities=store, library=[operation(r["program"], True, [1, 2, 3])])
    store3, new = merge(doc)
    res["libraries"].append(dict(seed=seed, learner="generation 2 promoted", id=new, size=len(store3), before=len(store)))
    mul, hop_, far = ids[0], ids[1], new[0]
    return [(t, seed, arm, store3, lib) for t in tasks for arm, lib in
            (("far+mul+hop", [far, mul, hop_]), ("mul+hop", [mul, hop_]), ("far+mul", [far, mul]), ("far", [far]), ("none", []))]


def main():
    out, mode, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    seeds = [int(s) for s in os.environ.get("M001_SEEDS", "0,1,2,3,4").split(",")]
    res = dict(argv=sys.argv, engine_sha256=hashlib.sha256(open(BIN, "rb").read()).hexdigest(), plan=PLAN, steps=STEPS, slots=SLOTS,
               script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), libraries=[], rows=[])
    lock, nodes = threading.Lock(), int(os.environ.get("M001_NODES", "4"))
    jobs = []
    for seed in seeds:
        if mode == "scale":
            jobs += scale_jobs(seed, res, rest or ["scale", "far"])
        elif mode == "gen":
            jobs += generation_jobs(seed, res, rest or ["farfar", "farscale"])
        else:
            arms = arms_for(seed, res)
            for task in rest or ["scale", "far"]:
                for arm in os.environ.get("M001_ARMS", "AB,A,B,joint,irrelevant,none").split(","):
                    jobs.append((task, seed, arm, *arms[arm]))
    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("M001_JOBS", "2"))) as ex_:
        list(ex_.map(lambda j: record(out, res, lock, attempt(*j, nodes)[0]), jobs))


if __name__ == "__main__":
    main()
