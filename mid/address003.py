"""MID-ADDRESS-003: ADDRESS-002's arms on the corpus session's selection benchmark (protocol docs/mid/address-003-protocol.md).

Adapter only. The dynamic arm is `address002.Dyn`, unchanged (address002.py is imported, never edited); the static arms send the
same kind of request as `address002.native` (term stage a third of the budget, graph search the rest). What is adapted:
  tasks      the 87 generated two-capability composites of MidCorpus v0.2 that MID-CURRICULUM-002 ran (set B), and a set X of
             deeper composites generated here by a seeded rule from the same capability pools (three to five applications);
  library    the 33 programs MID-CURRICULUM-001 acquired, as that harness builds them (its `operation`), each given its identity
             by the engine's `merge`;
  scoring    the benchmark's: exact on every training, interpolation and extrapolation example, by the corpus harness's
             independent executor (`curriculum001/run.py: exact`);
  budgets    one total per run, set in the protocol.

    QLM_SYNTH=<pinned 0f6f8ab> NATIVE=<stages caedca2> python3 mid/address003.py OUT.json SET arm,.. [first:last]
    SET: B or X.  `reference` as an arm scores the task's defining composition built from the library (the ceiling).
"""
import itertools, json, os, pickle, random, subprocess, sys, time
os.environ["A002_NOMAIN"] = "1"
ARGV = list(sys.argv)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import address002 as A2                                               # noqa: E402  (frozen; sha256 in the protocol)
sys.dont_write_bytecode = True
CORPUS = os.path.expanduser(os.environ.get("A003_CORPUS", "~/chris-source/training-corpus"))
sys.path.insert(0, CORPUS + "/experiments/curriculum001")
os.environ["QLM_SYNTH_KEEP"] = os.environ.get("QLM_SYNTH", "")
os.environ["QLM_SYNTH"] = os.environ["NATIVE"]                        # the corpus harness reads QLM_SYNTH for its engine: the stages binary
import run as R                                                       # noqa: E402  (corpus harness, read only)
from midcorpus.build import read_jsonl                                # noqa: E402
from midcorpus.registry import load                                   # noqa: E402
from midcorpus.rng import Rng                                         # noqa: E402
load()                                                                # the registry must be filled before the composites are imported
from midcorpus.composites import evaluate                             # noqa: E402
from midcorpus.composites2 import BINARY, UNARY                       # noqa: E402
M, NATIVE = A2.M, os.environ["NATIVE"]

# ---- budgets (protocol): one total per run, everything charged
E, ST, TERMS, SECS = 12_000_000, 10 ** 10, 3_000_000, 600
A2.E, A2.ST, A2.TERMS, A2.PROBE_E, A2.PY_SECS = E, ST, TERMS, E * 2 // 3, 900     # PROBE_E keeps ADDRESS-002's share (20M of 30M)
K, SEED = A2.K, 330
CACHE = os.environ.get("A003_CACHE", "/private/tmp/claude-501/s/052278350454/scratchpad/addr003")


# ---------------------------------------------------------------- library: MID-CURRICULUM-001's programs, as its harness offers them
def library():
    p = f"{CACHE}/lib.pkl"
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    tasks = load()
    cat = {e["capability"]: e for e in json.load(open(CORPUS + "/midtrain/data/v0.2/orchestrator/catalogue.json"))}
    one = json.load(open(CORPUS + "/experiments/curriculum001/runs/main.json"))
    programs = {}
    for arm in "ABD":
        for r in one["rows"]:
            if r["arm"] == arm and r["kind"] == "capability" and R.qualified(r):
                programs.setdefault(r["task"], r["program"])
    scalar = [n for n in cat if n in programs and all(t in R.SCALAR for t in tasks[n].types)]
    caps = []
    for n in scalar:
        op = R.operation(programs[n], tasks[n])
        store, ids = M.merge(dict(library=[op]))
        caps.append(dict(name=n, id=ids[0], store=store, op=op))
    pickle.dump(caps, open(p, "wb"))
    return caps


# ---------------------------------------------------------------- tasks
def set_b():
    """The benchmark: (name, need, data{train,interp,extrap}, reference term, applications)."""
    tasks, lib = load(), {c["name"] for c in library()}
    cat = {e["capability"]: e for e in json.load(open(CORPUS + "/midtrain/data/v0.2/orchestrator/catalogue.json"))}
    by = {}
    for part, rel in (("train", "learner/train.jsonl"), ("interp", "heldout/interp.jsonl"), ("extrap", "heldout/extrap.jsonl")):
        for r in read_jsonl(CORPUS + "/midtrain/data/v0.2/" + rel):
            by.setdefault(r["task"], {"train": [], "interp": [], "extrap": []})[part].append(r)
    I = lambda j: ("in", j)
    ref = dict(left=lambda f, g: (f, (g, I(1), I(2)), I(3)), right=lambda f, g: (f, I(1), (g, I(2), I(3))),
               after=lambda f, g: (f, (g, I(1), I(2))), before=lambda f, g: (f, (g, I(1)), I(2)))
    out = []
    for name, t in tasks.items():
        m = t.meta
        if not (m and m.get("generated")) or m["outer"] not in lib or m["inner"] not in lib:
            continue
        data = {part: R.examples(t, rows) for part, rows in by[cat[name]["key"]].items()}
        out.append(dict(name=name, need=sorted({m["outer"], m["inner"]}), data=data, ref=ref[m["shape"]](m["outer"], m["inner"]), apps=2, shape=m["shape"]))
    return out


TEMPLATES = {                                        # f, g, h binary; u, v unary; inputs a, b, c
    "x3a": (3, "fgu", lambda f, g, u: [f, [g, "$a", "$b"], [u, "$c"]]),
    "x3b": (3, "ufg", lambda u, f, g: [u, [f, [g, "$a", "$b"], "$c"]]),
    "x4a": (4, "fugv", lambda f, u, g, v: [f, [u, [g, "$a", "$b"]], [v, "$c"]]),
    "x4b": (4, "fghu", lambda f, g, h, u: [f, [g, "$a", "$b"], [h, [u, "$c"], "$a"]]),
    "x5a": (5, "fughv", lambda f, u, g, h, v: [f, [u, [g, "$a", "$b"]], [h, [v, "$c"], "$a"]]),
    "x5b": (5, "ufghv", lambda u, f, g, h, v: [u, [f, [g, "$a", "$b"], [h, [v, "$c"], "$b"]]])}
PER, NX = 4, dict(train=64, interp=32, extrap=32)


def term_of(expr):
    return ("in", "abc".index(expr[1]) + 1) if isinstance(expr, str) else (expr[0], *map(term_of, expr[1:]))


def set_x():
    """Deeper composites from the benchmark's own pools (gcd left out: not acquired), by a seeded rule: per template, operations drawn
    by the corpus's Rng until PER tasks are kept. Kept: not constant, a function not kept before, and its defining composition of
    library programs exact on all its examples under the benchmark's scorer (so the task is achievable inside the step contracts)."""
    p = f"{CACHE}/setx.pkl"
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    caps = library()
    B, U = [b for b in BINARY if b != "arithmetic.gcd"], UNARY
    out, seen, log = [], set(), []
    for tname, (apps, kinds, make) in TEMPLATES.items():
        r, kept, tries = Rng(f"address003/X/{tname}"), 0, 0
        while kept < PER and tries < 200:
            tries += 1
            ops = [r.choice(U if k in "uv" else B) for k in kinds]
            expr = make(*ops)
            fn = lambda a, b, c: evaluate(expr, dict(a=a, b=b, c=c))
            data, used = {}, set()
            for part, n in NX.items():
                rows, guard = [], 0
                while len(rows) < n and guard < 5000:
                    guard += 1
                    big = part == "extrap"
                    v = tuple(r.randint(0, 30 if big else 6) for _ in range(3))
                    if v in used or (big and max(v) <= 6):
                        continue
                    used.add(v)
                    size = sum(v)
                    rows.append(dict(inputs=[[i + 1, x] for i, x in enumerate(v)], memory=[], output=fn(*v), budget=R.budget(size), size=size))
                data[part] = rows
            sig = tuple(fn(*v) for v in itertools.product((0, 1, 2, 3, 5), repeat=3))
            why = None
            if len({e["output"] for e in data["train"]}) < 4:
                why = "nearly constant"
            elif sig in seen:
                why = "duplicate function"
            else:
                prog, _ = program(term_of(expr), caps, 3)
                if not all(all(R.exact(prog, data[part])) for part in data):
                    why = "defining composition not exact inside the contracts"
            log.append(dict(template=tname, ops=ops, kept=why is None, why=why))
            if why:
                continue
            seen.add(sig)
            kept += 1
            out.append(dict(name=f"{tname}{kept}", need=sorted(set(ops)), data=data, ref=term_of(expr), apps=apps, shape=tname, expr=expr))
    pickle.dump((out, log), open(p, "wb"))
    return out, log


def set_d():
    """ADDRESS-004: the corpus session's sealed deeper set, public part only (task ids, inputs, example rows). The defining
    capabilities and reference terms are not released, so `need` is empty and the relevant and reference arms cannot run."""
    base = CORPUS + "/experiments/select_deep/release/"
    by = {}
    for line in open(base + "deep-examples.jsonl"):
        r = json.loads(line)
        by.setdefault(r["task"], {"train": [], "interp": [], "extrap": []})[r["part"]].append(
            dict(inputs=[[i + 1, int(v)] for i, v in enumerate(r["input"])], memory=[], output=int(r["output"]), budget=R.budget(r["size"]), size=r["size"]))
    return [dict(name=t["task"], need=[], data=by[t["task"]], ref=None, apps=int(t["task"][1]), shape=t["task"].split("_")[0]) for t in json.load(open(base + "deep-public.json"))]


# ---------------------------------------------------------------- programs and scoring (the benchmark's rule)
def program(term, caps, n_in):
    """A term as a program graph: register 0 the answer, 1..n the inputs, one register per further application (after compose001.program)."""
    total = lambda t: 0 if t[0] in ("in", "const") else 1 + sum(map(total, t[1:]))
    data = 1 + n_in + total(term)
    nodes, used, reg = [], [], itertools.count(1 + n_in)

    def emit(t, last=False):
        if t[0] == "in":
            return t[1]
        if t[0] == "const":
            return data + t[1]
        a = [emit(x) for x in t[1:]]
        r = 0 if last else next(reg)
        if t[0] in ("ADD", "SUB"):
            nodes.append([t[0], r, a[0], a[1]])
        elif t[0] == "LOAD":
            nodes.append(["LOAD", r, a[0], None])
        else:
            if t[0] not in used:
                used.append(t[0])
            nodes.append([f"L{used.index(t[0])}", r, a, None])
        return r
    if term[0] in ("in", "const"):
        term = ("ADD", term, ("const", 0))
    emit(term, True)
    by = {c["name"]: c for c in caps}
    return dict(frame=dict(data=data, constants=M.CONST), nodes=[[*n, data, data, [i + 1] * 3] for i, n in enumerate(nodes)], operations=[by[n]["op"] for n in used]), used


def print_of(op, memo={}):
    """What an operation computes on a small grid: used only to NAME the operations of a returned program."""
    i = op["interface"]
    key = json.dumps([op["nodes"], op["frame"], i["inputs"]])
    if key not in memo:
        memo[key] = (len(i["inputs"]),) + tuple(M.execute(dict(op, out=i["output"]), list(zip(i["inputs"], v)), [], 4096, [0]) for v in itertools.product((0, 1, 2, 3, 5), repeat=len(i["inputs"])))
    return memo[key]


def score(prog, data, names):
    """found_exact needs every training, interpolation and extrapolation example right (curriculum001.classify)."""
    parts = {part: R.exact(prog, data[part]) for part in ("train", "interp", "extrap")}
    row = {part: [sum(ok), len(ok)] for part, ok in parts.items()}
    held = data["interp"] + data["extrap"]
    ok = parts["interp"] + parts["extrap"]
    calls = R.calls_of(prog)
    row["called"] = [names[j] for j in calls]
    row["needed"] = [names[j] for j in calls if any(o and not w for o, w in zip(ok, R.exact(prog, held, frozenset([j]))))]
    row["outcome"] = ("found_but_wrong: training" if not all(parts["train"]) else "found_but_wrong: interpolation" if not all(parts["interp"])
                      else "found_exact_interp: wrong on extrapolation" if not all(parts["extrap"]) else "found_exact")
    row["success"] = row["outcome"] == "found_exact"
    return row


# ---------------------------------------------------------------- static arms: address002.native's request on the benchmark's frame
def native(task, caps, select=None, exp=E, steps=ST):
    pool = sorted(task["data"]["train"], key=lambda e: e["size"])
    n_in = len(pool[0]["inputs"])
    store = {}
    for c in caps:
        store.update(c["store"])
    req = dict(frame=dict(data=1 + n_in + R.SCRATCH, constants=M.CONST), ops=["ADD", "SUB"], read=False, output=0,
               initial=[pool[i * (len(pool) - 1) // 3] for i in range(4)], pool=pool,
               plan=dict(R.PLAN, max_expansions_per_query=E, max_steps_per_query=ST, call_slots=1 << 16, max_rounds=100), time_limit_secs=SECS,
               capabilities=store, library=[dict(capability=c["id"]) for c in caps],
               terms=dict(max_applications=5, keep="distinct", max_terms=TERMS, max_bytes=1 << 34),
               budget=dict(max_expansions=exp, max_steps=steps, terms_expansions=exp // 3, terms_steps=steps // 3), graph=True)
    if select:
        req["select"] = dict(rule=select, keep=K, probes=8, max_steps=A2.A.PROBE_STEPS)
    p = subprocess.run(["nice", "-n", "10", NATIVE, "-"], input=json.dumps(req), capture_output=True, text=True, timeout=SECS + 120)
    if p.returncode:
        return dict(error=p.stderr.strip()[:300], found=False, expansions=0, steps=0, secs=0)
    r = json.loads(p.stdout)
    row = dict(offered=[caps[j]["name"] for j in r["offered"]], found=r["found"], terms=r["terms"]["status"], graph=(r["graph"] or {}).get("status"),
               expansions=r["expansions"], steps=r["steps"], secs=round(r["secs"], 2),
               select=r["selection"] and {k: r["selection"][k] for k in ("expansions", "steps", "cut")})
    if r["selection"]:
        row["scores"] = {caps[j]["name"]: x for j, x in enumerate(r["selection"]["scores"])}
    if r["found"]:
        prog = r["program"]
        names = [next((c["name"] for c in caps if print_of(c["op"]) == print_of(o)), "?") for o in prog.get("operations", [])]   # by behaviour: the engine renames registers and lists operations in its own order
        row.update(score(prog, task["data"], names), nodes=len(prog["nodes"]), by="terms" if r["terms"]["status"] == "found" else "graph")
    return row


def one(task, lib, arm, memo, shared):
    caps = lib[:]
    random.Random(f"c002:order:{SEED}:{task['name']}").shuffle(caps)   # ties follow this order, the same in every arm (as address002)
    need, by = task["need"], {c["name"]: c for c in lib}
    row = dict(task=task["name"], apps=task["apps"], shape=task["shape"], arm=arm, library=len(caps), need=need)
    t0 = time.time()
    if arm == "reference":
        prog, used = program(task["ref"], caps, len(task["data"]["train"][0]["inputs"]))
        row.update(score(prog, task["data"], used), found=True)
    elif arm in ("none", "relevant", "full", "pair4"):
        sub = [] if arm == "none" else [c for c in caps if c["name"] in need] if arm == "relevant" else caps
        r = native(task, sub, "pair" if arm == "pair4" else None)
        if arm == "pair4":
            shared["pair"] = r
        row.update({k: v for k, v in r.items() if k != "scores"})
    elif arm == "widen":                                  # as address002.one: selection charged once; four equal shares, unused parts carried forward
        p = shared["pair"]
        sc = p.get("scores") or {}
        ranked = sorted(caps, key=lambda c: -sc.get(c["name"], 0))
        exp, steps, stages, r = p["select"]["expansions"], p["select"]["steps"], [], p
        share_e, share_s = (E - exp) // 4, (ST - steps) // 4
        for i, k in enumerate((4, 8, 16, 32)):
            r = native(task, ranked[:k], None, min(E - exp, (i + 1) * share_e - (exp - p["select"]["expansions"])), min(ST - steps, (i + 1) * share_s - (steps - p["select"]["steps"])))
            exp, steps = exp + r["expansions"], steps + r["steps"]
            stages.append(dict(k=k, found=r["found"], expansions=r["expansions"], terms=r.get("terms"), graph=r.get("graph")))
            if r["found"]:
                break
        row.update({k: v for k, v in r.items() if k not in ("scores", "select", "expansions", "steps")})
        row.update(expansions=exp, steps=steps, stages=stages)
    elif arm == "dyn":
        d = A2.Dyn(sorted(task["data"]["train"], key=lambda e: e["size"]), caps, memo)
        term, status = None, "no derivation"
        try:
            term = d.solve()
        except A2.Stop as s:
            status = str(s)
        forward = term is not None and d.target in d.store
        row.update(dyn=dict(status=("forward" if forward else "derived") if term else status, cost=d.cost, expansions=d.exp, steps=d.steps, stored=len(d.vecs), f1=len(getattr(d, "f1", ())),
                            domain=[d.dom[0], d.dom[-1]] if hasattr(d, "dom") else None, rows=len(d.rows)))
        ev = sorted(d.evidence, key=lambda nm: -d.evidence[nm])
        row["ranked"] = [(nm, round(d.evidence[nm], 2)) for nm in ev if nm in by][:8]
        if term is not None:
            prog, used = program(term, caps, len(task["data"]["train"][0]["inputs"]))
            row.update(found=True, by="forward" if forward else "derivation", term=repr(term), offered=sorted(A2.caps_in(term) & set(by)), **score(prog, task["data"], used), expansions=d.exp, steps=d.steps)
        else:
            top = [by[nm] for nm in ev if nm in by]
            top = list({c["id"]: c for c in top}.values())[:K] or caps[:K]
            r = native(task, top, None, max(E - d.exp, 1), max(ST - d.steps, 1))
            row.update({k: v for k, v in r.items() if k not in ("scores", "select", "expansions", "steps")})
            row.update(by="search" if r["found"] else None, expansions=d.exp + r["expansions"], steps=d.steps + r["steps"])
    off = row.get("offered")
    row["recall"] = None if not isinstance(off, list) or not need else sum(n in off for n in need) / len(need)
    if isinstance(off, list) and len(off) > 8:
        row["offered"] = len(off)
    row["wall"] = round(time.time() - t0, 1)
    return row


def main():
    out, which, arms = ARGV[1], ARGV[2], ARGV[3].split(",")
    lib = library()
    if which == "B":
        tasks, log = set_b(), None
    elif which == "D":
        tasks, log = set_d(), None
    else:
        tasks, log = set_x()
    lo, hi = (int(x) for x in ARGV[4].split(":")) if len(ARGV) > 4 else (0, len(tasks))
    res = dict(set=which, native=os.path.basename(NATIVE), budget=dict(expansions=E, steps=ST, terms=TERMS, probe_expansions=A2.PROBE_E, dom_cap=A2.DOM_CAP, depth=A2.DEPTH, k=K, secs=SECS, py_secs=A2.PY_SECS),
               seed=SEED, library=[dict(name=c["name"], id=c["id"]) for c in lib], generation=log, slice=[lo, hi], rows=[])
    done = set()
    if os.path.exists(out):
        res["rows"] = json.load(open(out))["rows"]
        done = {(r["task"], r["arm"]) for r in res["rows"]}
    memo = {}
    for task in tasks[lo:hi]:
        shared = {}
        for arm in arms:
            if (task["name"], arm) in done:
                continue
            if arm == "widen" and "pair" not in shared:
                one(task, lib, "pair4", memo, shared)
            try:
                r = one(task, lib, arm, memo, shared)
            except subprocess.TimeoutExpired:
                r = dict(task=task["name"], apps=task["apps"], shape=task["shape"], arm=arm, error="native wall clock", found=False)
            res["rows"].append(r)
            print({k: v for k, v in r.items() if k not in ("dyn", "ranked", "stages", "need")}, (r.get("dyn") or {}).get("status"), flush=True)
            json.dump(res, open(out + ".tmp", "w"), indent=1)
            os.replace(out + ".tmp", out)


if __name__ == "__main__":
    main()
