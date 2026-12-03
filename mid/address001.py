"""MID-ADDRESS-001: choosing which acquired capabilities to offer a new task. Protocol: docs/mid/address-001-protocol.md.

Every arm offers capabilities to the same engine search (`qlm-synth`, through merge001.acquire) in the same budget; arms
differ only in which ones and in what order. Rules see the task's training examples and the capabilities' programs and
interfaces: never a name, never a held-out input. Steps spent on probing are taken out of every query's step budget.

    python3 mid/address001.py OUT.json [task ...]
Environment: QLM_SYNTH, A001_SEEDS, A001_SIZES, A001_ARMS, A001_JOBS.
"""
import concurrent.futures, hashlib, itertools, json, os, random, sys, threading, time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import merge001 as M  # noqa: E402

K = 4                              # capabilities offered by the selecting arms
PROBES = 8                         # training examples used for probing
PROBE_STEPS = 100_000_000          # most steps spent on probing
PLAN_STEPS = M.PLAN["max_steps_per_query"]
hop, chain = M.hop, M.chain


def mem(r, big):
    return chain(r, r.randint(20, 40) if big else r.randint(4, 8))


def num(r, big, lo=0, small=6, large=60):
    return r.randint(lo, large if big else small)


# ---------------------------------------------------------------- capabilities (argument count, reads memory, function)
def f_rem(m, a, b): return a % b
def f_sumpre(m, n): return sum(m[:n])


CAPS = {
    "mul": (2, False, lambda m, a, b: a * b), "hop": (2, True, lambda m, s, k: hop(m, s, k)),
    "max2": (2, False, lambda m, a, b: max(a, b)), "absdiff": (2, False, lambda m, a, b: abs(a - b)),
    "rem": (2, False, f_rem), "tri": (1, False, lambda m, n: n * (n + 1) // 2), "sumpre": (1, True, f_sumpre)}
RELEVANT = list(CAPS)
DISTRACT = {}
for p, q, c in M.LINEAR:
    DISTRACT[f"lin{p},{q},{c}"] = (2, False, lambda m, a, b, p=p, q=q, c=c: p * a + q * b + c)
DISTRACT.update({
    "look": (2, True, lambda m, a, b: m[a] + b), "looksub": (2, True, lambda m, a, b: m[a] - b), "subl": (2, True, lambda m, a, b: b - m[a]),
    "pairsum": (2, True, lambda m, a, b: m[a] + m[b]), "pairdiff": (2, True, lambda m, a, b: m[a] - m[b]),
    "look2": (2, True, lambda m, a, b: m[m[a]] + b), "lookdbl": (2, True, lambda m, a, b: 2 * m[a] + b),
    "lookx": (2, True, lambda m, a, b: m[a] + a + b), "look1": (1, True, lambda m, a: m[a]), "look1p": (1, True, lambda m, a: m[a] + 1),
    "look11": (1, True, lambda m, a: m[m[a]]), "look1a": (1, True, lambda m, a: m[a] + a), "look1d": (1, True, lambda m, a: 2 * m[a]),
    "hop1": (2, True, lambda m, s, k: hop(m, s, k + 1)), "hopplus": (2, True, lambda m, s, k: hop(m, s, k) + 1),
    "mulplus": (2, False, lambda m, a, b: a * b + 1), "muladd": (2, False, lambda m, a, b: a * b + a), "muladb": (2, False, lambda m, a, b: a * b + b),
    "square": (1, False, lambda m, a: a * a), "min2": (2, False, lambda m, a, b: min(a, b)), "max1": (2, False, lambda m, a, b: max(a, b) + 1),
    "monus": (2, False, lambda m, a, b: max(a - b, 0)), "dbl": (1, False, lambda m, a: 2 * a), "inc": (1, False, lambda m, a: a + 1),
    "dec": (1, False, lambda m, a: a - 1), "trip": (1, False, lambda m, a: 3 * a), "neg": (1, False, lambda m, a: -a),
    "dbl1": (1, False, lambda m, a: 2 * a + 1), "add3": (3, False, lambda m, a, b, c: a + b + c), "sub3": (3, False, lambda m, a, b, c: a + b - c),
    "sub3b": (3, False, lambda m, a, b, c: a - b - c), "sel3": (3, False, lambda m, a, b, c: a - b + 2 * c)})
ALL = {**CAPS, **DISTRACT}
INDEXED = {"hop", "hop1", "hopplus", "look", "looksub", "subl", "look2", "lookdbl", "lookx", "look1", "look1p", "look11", "look1a", "look1d"}


def cap_generator(name):
    n, reads, f = ALL[name]

    def g(r, big):
        m = mem(r, big) if reads else []
        if name in ("pairsum", "pairdiff"):
            a = [r.randrange(len(m)) for _ in range(n)]
        elif name == "sumpre":
            a = [r.randint(0, len(m))]
        elif name in INDEXED:
            a = [r.randrange(len(m))] + [num(r, big, 0, 5, 30) for _ in range(n - 1)]
        elif name == "rem":
            a = [num(r, big), num(r, big, 1)]
        else:
            a = [num(r, big) for _ in range(n)]
        return tuple(a), m, f(m, *a)
    return g


for _n, (_k, _r, _f) in ALL.items():
    M.TASKS["cap:" + _n] = (cap_generator(_n), _k + 1, _r)


# ---------------------------------------------------------------- evaluation tasks: (relevant, generator); memory always present
def task(relevant, f, idx=()):
    """Inputs are numbers, those at `idx` indices into memory; `f(m, *inputs)` is the answer; an input list is a distractor too."""
    def make(draw):
        def g(r, big):
            m = mem(r, big)
            a = draw(r, big, m)
            return a, m, f(m, *a)
        return relevant, g
    return make


N = num
TASKDEF = {
    "remhop": task(["rem", "hop"], lambda m, s, a, b: hop(m, s, a % b))(lambda r, b, m: (r.randrange(len(m)), N(r, b, 0, 9, 60), N(r, b, 1, 4, 20))),
    "diffhop": task(["absdiff", "hop"], lambda m, s, a, b: hop(m, s, abs(a - b)))(lambda r, b, m: (r.randrange(len(m)), N(r, b, 0, 6, 30), N(r, b, 0, 6, 30))),
    "summul": task(["sumpre", "mul"], lambda m, n, c: c * sum(m[:n]))(lambda r, b, m: (r.randint(0, len(m)), N(r, b, 0, 5, 50))),
    "maxmul": task(["max2", "mul"], lambda m, a, b_, c: max(a, b_) * c)(lambda r, b, m: (N(r, b), N(r, b), N(r, b, 0, 5, 50))),
    "remmul": task(["rem", "mul"], lambda m, a, b_, c: (a % b_) * c)(lambda r, b, m: (N(r, b, 0, 9, 60), N(r, b, 1, 4, 20), N(r, b, 0, 5, 50))),
    "mul3": task(["mul"], lambda m, a, b_, c: a * b_ * c)(lambda r, b, m: (N(r, b, 0, 4, 25), N(r, b, 0, 4, 25), N(r, b, 0, 4, 25))),
    "max3": task(["max2"], lambda m, a, b_, c: max(a, b_, c))(lambda r, b, m: (N(r, b), N(r, b), N(r, b))),
    "fact": task(["mul"], lambda m, n: __import__("math").factorial(n))(lambda r, b, m: (r.randint(6, 8) if b else r.randint(0, 5),)),
    # candidates needing three calls
    "maxdiff": task(["max2", "absdiff", "mul"], lambda m, a, b_: max(a, b_) * abs(a - b_))(lambda r, b, m: (N(r, b, 0, 8, 60), N(r, b, 0, 8, 60))),
    "hopdiff": task(["hop", "absdiff"], lambda m, s, a, b_: abs(hop(m, s, a) - hop(m, s, b_)))(lambda r, b, m: (r.randrange(len(m)), N(r, b, 0, 5, 30), N(r, b, 0, 5, 30))),
    "prodrem": task(["rem", "mul"], lambda m, a, b_, c: (a % c) * (b_ % c))(lambda r, b, m: (N(r, b, 0, 9, 60), N(r, b, 0, 9, 60), N(r, b, 1, 4, 20))),
    "sqdiff": task(["absdiff", "mul"], lambda m, a, b_, c: abs(a * b_ - c * c))(lambda r, b, m: (N(r, b, 0, 5, 30), N(r, b, 0, 5, 30), N(r, b, 0, 5, 30))),
    "maxhops": task(["hop", "max2"], lambda m, s, a, b_: max(hop(m, s, a), hop(m, s, b_)))(lambda r, b, m: (r.randrange(len(m)), N(r, b, 0, 5, 30), N(r, b, 0, 5, 30))),
    # candidates of two calls
    "trimul": task(["tri", "mul"], lambda m, a, b_: (a * (a + 1) // 2) * b_)(lambda r, b, m: (N(r, b, 0, 6, 30), N(r, b, 0, 5, 50))),
    "trihop": task(["tri", "hop"], lambda m, s, a: hop(m, s, a * (a + 1) // 2))(lambda r, b, m: (r.randrange(len(m)), N(r, b, 0, 4, 8))),
    "hopmax": task(["max2", "hop"], lambda m, s, a, b_: hop(m, s, max(a, b_)))(lambda r, b, m: (r.randrange(len(m)), N(r, b, 0, 5, 30), N(r, b, 0, 5, 30))),
    # development only (seen in MID-MERGE-001)
    "scale": task(["mul", "hop"], lambda m, s, k, c: c * hop(m, s, k))(lambda r, b, m: (r.randrange(len(m)), N(r, b, 0, 5, 30), N(r, b, 0, 5, 50))),
    "far": task(["mul", "hop"], lambda m, s, a, b_: hop(m, s, a * b_))(lambda r, b, m: (r.randrange(len(m)), N(r, b, 0, 3, 12), N(r, b, 0, 3, 12)))}
EVALUATION = ["diffhop", "maxmul", "remmul", "mul3", "trimul", "trihop"]
for _n, (_rel, _g) in TASKDEF.items():
    M.TASKS[_n] = (_g, 4, True)


# ---------------------------------------------------------------- libraries
def build(seed, names, res, lock):
    """Each capability acquired by its own learner from its own examples, qualified on separate inputs; distinct by identity."""
    def one(name):
        key = "cap:" + name
        label = f"a001:{seed}"
        r = M.acquire(key, label)
        row = dict(seed=seed, name=name, found=r["found"], cost=M.cost(r), qualified=False)
        if r["found"]:
            g = M.judge(key, r["program"], label + ":qualify")
            row["qualified"] = g["exact"] == g["held"]
        if not row["qualified"]:
            return row, None
        k, reads, _ = ALL[name]
        op = M.operation(r["program"], reads, list(range(1, k + 1)))
        store, ids = M.merge(dict(library=[op]))
        return dict(row, id=ids[0], steps_nodes=len(op["nodes"])), (store, ids[0], dict(op, operations=[]))
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        out = list(ex.map(one, names))
    caps, seen = [], set()
    for name, (row, got) in zip(names, out):
        row["kept"] = bool(got and got[1] not in seen)
        with lock:
            res["libraries"].append(row)
        if row["kept"]:
            seen.add(got[1])
            caps.append(dict(name=name, id=got[1], store=got[0], op=got[2]))
    return caps


# ---------------------------------------------------------------- probing: executes capabilities on the task's training examples
class Out(Exception):
    pass


class Prober:
    def __init__(self, examples):
        self.examples, self.spent, self.memo = examples, 0, {}

    def run(self, cap, args, e):
        """Output of a capability on these values in example `e`'s memory, or None; its steps are charged every time."""
        ex = self.examples[e]
        i = cap["op"]["interface"]
        key = (cap["id"], tuple(args), e if i["memory"] == "read_only" else None)
        if key not in self.memo:
            s = i["steps"]
            allow = min(s["base"] + s["per_unit"] * sum(map(abs, args)), s["max"])
            work = [0]
            out = M.execute(dict(cap["op"], out=i["output"]), list(zip(i["inputs"], args)),
                            ex["memory"] if i["memory"] == "read_only" else [], allow, work)
            self.memo[key] = (out, work[0])
        out, steps = self.memo[key]
        self.spent += steps
        if self.spent > PROBE_STEPS:
            raise Out()
        return out


def bindings(cap, n):
    """Arguments by position among `n` available values."""
    return itertools.product(range(n), repeat=len(cap["op"]["interface"]["inputs"]))


def agreement(caps, pr, hits):
    """Best share of examples on which some one binding of a capability meets `hits(values, out, e)`."""
    scores = {}
    for c in caps:
        best, vals = 0, [[v for _, v in e["inputs"]] for e in pr.examples]
        for b in bindings(c, len(vals[0])):
            n = sum((o := pr.run(c, [v[j] for j in b], e)) is not None and hits(v, o, e) for e, v in enumerate(vals))
            best = max(best, n / len(vals))
        scores[c["id"]] = best
    return scores


def direct(caps, pr):
    return agreement(caps, pr, lambda v, o, e: o == pr.examples[e]["output"])


def intermediate(caps, pr):
    """Output, or output combined with ONE input or constant by one primitive, or an address: equal to the target."""
    def hits(v, o, e):
        x, m = pr.examples[e], pr.examples[e]["memory"]
        t = x["output"]
        pr.spent += 1 + 3 * (len(v) + 2)
        if pr.spent > PROBE_STEPS:
            raise Out()
        return o == t or any(o + w == t or o - w == t or w - o == t for w in v + [0, 1]) or (0 <= o < len(m) and m[o] == t)
    return agreement(caps, pr, hits)


def pairwise(caps, pr):
    """Best share of examples explained by SECOND(… FIRST(inputs) …) at one pair of bindings; stops at a first miss early."""
    scores = {c["id"]: 0 for c in caps}
    n = len(pr.examples)
    vals = [[v for _, v in e["inputs"]] for e in pr.examples]
    k = len(vals[0])
    for c1 in caps:
        for b1 in bindings(c1, k):
            mid = [pr.run(c1, [v[j] for j in b1], e) for e, v in enumerate(vals)]
            if None in mid:
                continue
            for c2 in caps:
                for b2 in bindings(c2, k + 1):
                    if k not in b2:
                        continue                     # SECOND must use FIRST's output
                    ok = 0
                    for e, v in enumerate(vals):
                        w = v + [mid[e]]
                        if pr.run(c2, [w[j] for j in b2], e) != pr.examples[e]["output"]:
                            break
                        ok += 1
                    s = ok / n
                    for c in (c1, c2):
                        scores[c["id"]] = max(scores[c["id"]], s)
    return scores


def mean_steps(cap, pr):
    vals = [[v for _, v in e["inputs"]] for e in pr.examples]
    total = n = 0
    for b in itertools.islice(bindings(cap, len(vals[0])), 4):
        for e, v in enumerate(vals):
            before = pr.spent
            pr.run(cap, [v[j] for j in b], e)
            total, n = total + pr.spent - before, n + 1
    return total / n


def select(arm, caps, examples, rng, relevant):
    """(ordered capabilities to offer, probing steps, scores)."""
    caps = caps[:]
    rng.shuffle(caps)                                  # ties, and the flat arm, follow this order: the same for every arm
    if arm == "none":
        return [], 0, None
    if arm == "flat":
        return caps, 0, None
    rel = [c for c in caps if c["name"] in relevant]
    if arm == "subset":
        return rel, 0, None
    if arm == "ordered":
        return rel + [c for c in caps if c not in rel], 0, None
    if arm == "random":
        return caps[:K], 0, None
    n_in = len(examples[0]["inputs"])
    if arm == "interface":                              # argument counts the task can fill with distinct inputs, memory it has
        return [c for c in caps if len(c["op"]["interface"]["inputs"]) <= n_in and (c["op"]["interface"]["memory"] == "none" or examples[0]["memory"])][:K], 0, None
    pr, cut = Prober(examples), False
    scores = {c["id"]: 0 for c in caps}
    try:
        scores = {"direct": direct, "intermediate": intermediate, "pair": pairwise, "paircost": pairwise}[arm](caps, pr)
    except Out:
        cut = True
    rank = lambda c: -scores[c["id"]]
    if arm == "paircost":
        cost = {}
        for c in caps:
            try:
                cost[c["id"]] = mean_steps(c, pr)
            except Out:
                cost[c["id"]] = float("inf")
        rank = lambda c: (-scores[c["id"]], cost[c["id"]])
    return sorted(caps, key=rank)[:K], pr.spent, dict(cut=cut, scores={c["name"]: scores[c["id"]] for c in caps if scores[c["id"]]})


def pool_of(task, seed):
    pool = M.draws(task, f"new:{seed}", 40)            # exactly merge001.acquire's examples
    pool.sort(key=lambda e: e["size"])
    return pool


def probe_examples(task, seed):
    pool = pool_of(task, seed)
    return [pool[i * (len(pool) - 1) // (PROBES - 1)] for i in range(PROBES)]


def run(job, libs):
    task, seed, size, arm = job
    relevant, _ = TASKDEF[task]
    caps = libs[seed][size] if size else []
    t = time.time()
    chosen, spent, info = select(arm, caps, probe_examples(task, seed), random.Random(f"a001:order:{seed}:{size}:{task}"), relevant)
    probe_secs = time.time() - t
    ids, store = [c["id"] for c in chosen], {}
    for c in chosen:
        store.update(c["store"])
    r = M.acquire(task, f"new:{seed}", store, ids, 4, dict(max_steps_per_query=PLAN_STEPS - spent))
    row = dict(task=task, seed=seed, size=size, arm=arm, offered=[c["name"] for c in chosen], probe_steps=spent, probe_secs=round(probe_secs, 2),
               probe=info, found=r["found"], error=r.get("error"), cost=M.cost(r),
               recall=sum(c["name"] in relevant for c in chosen) / len(relevant) if arm not in ("none",) else None,
               queries=[dict(nodes=q["nodes"], status=q["status"], expansions=q["expansions"], steps=q["steps"]) for q in r["queries"]])
    if r["found"]:
        g = M.judge(task, r["program"], f"held:{seed}")
        row.update(judged=g, program=r["program"]["nodes"], success=g["exact"] == g["held"],
                   needed={row["offered"][j]: n for j, n in g["needed"].items()})
    return row


ARMS = ["flat", "random", "direct", "intermediate", "pair", "paircost", "ordered"]


def main():
    out, tasks = sys.argv[1], sys.argv[2:] or EVALUATION
    ints = lambda k, d: [int(x) for x in os.environ.get(k, d).split(",")]
    seeds, sizes = ints("A001_SEEDS", "0,1,2,3,4"), ints("A001_SIZES", "16,64")
    arms = os.environ.get("A001_ARMS", ",".join(ARMS)).split(",")
    res = dict(argv=sys.argv, engine_sha256=hashlib.sha256(open(M.BIN, "rb").read()).hexdigest(), plan=M.PLAN, k=K, probes=PROBES,
               probe_steps=PROBE_STEPS, script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), libraries=[], rows=[])
    lock, libs = threading.Lock(), {}
    for seed in seeds:
        names = list(DISTRACT)
        random.Random(f"a001:lib:{seed}").shuffle(names)
        want = max(sizes) - len(RELEVANT)
        caps = build(seed, RELEVANT + names[:want + 14], res, lock)          # spares, for those that fail qualification
        rel = [c for c in caps if c["name"] in RELEVANT]
        dis = [c for c in caps if c["name"] not in RELEVANT]
        libs[seed] = {z: rel + dis[:z - len(rel)] for z in sizes}
        res["libraries"].append(dict(seed=seed, sizes={z: len(v) for z, v in libs[seed].items()}))
        print("library", seed, {z: len(v) for z, v in libs[seed].items()}, flush=True)
    jobs = [(t, s, z, a) for s in seeds for t in tasks for z in sizes for a in arms if a not in ("none", "subset")]
    jobs += [(t, s, max(sizes) if a == "subset" else 0, a) for s in seeds for t in tasks for a in ("subset", "none") if os.environ.get("A001_CEIL", "1") == "1"]

    def one(j):
        M.record(out, res, lock, run(j, libs), ("queries", "program", "probe"))
    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("A001_JOBS", "2"))) as ex:
        list(ex.map(one, jobs))


if __name__ == "__main__":
    main()
