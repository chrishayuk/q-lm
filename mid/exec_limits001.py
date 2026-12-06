"""MID exec-limits-001: what the ACQUIRED programs cost, where their step contract ends, and how every candidate evaluation of
the authored grounding sets is computed under each execution policy (exec_modes.py). Measurement only; no learner is fitted.

Candidates are GROUND-001 round 1's (ground003.prepare): every op(x, y) over ordered pairs of a story's quantities, and every
op2(op1(x, y), z) / op2(z, op1(x, y)); its domain rule is kept (rem by 0 and mul with x*y > 20000 are not evaluated) and counted.
Sets: dev-authored, A, B, E. Never F or G4.
    QLM_SYNTH=<engine binary> python3 mid/exec_limits001.py OUT.json [curves|sets]
"""
import itertools, json, sys, threading, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import address001 as A
import exec_modes as X
M = A.M
OPS, NQ = ["add", "mul", "absdiff", "max2", "rem"], 5
SETS = {"dev-authored": "data/mid/dev-authored", "A": "data/mid/authored/a", "B": "data/mid/authored/b", "E": "data/mid/authored/e"}
WIDE = dict(base=6, per_unit=4, max=1 << 26)


def need(cap, args, memory=()):
    """(value, steps the acquired program takes to halt), under an allowance far beyond any contract."""
    i, work = cap["op"]["interface"], [0]
    v = M.execute(dict(cap["op"], out=i["output"]), list(zip(i["inputs"], args)), list(memory), 5_000_000, work)
    return v, work[0]


def curves(lib):
    out = {}
    grid = [0, 1, 2, 3, 7, 20, 60, 61, 100, 400, 1000, 2047, 4000, 4094, 4095, 8000, 8190, 8191, 8192, 20000]
    for name in ("mul", "max2", "absdiff", "rem"):
        rows = []
        for x, y in itertools.product(grid, grid):
            v, s = need(lib[name], (x, y))
            own = X.contract(lib[name]["op"]["interface"]["steps"], (x, y))
            rows.append(dict(x=x, y=y, value=v, steps=s, own_allowance=own, inside=v is not None and s < own, native=X.NATIVE[name](x, y)))
        out[name] = rows
    out["tri"] = [dict(x=n, value=need(lib["tri"], (n,))[0], steps=need(lib["tri"], (n,))[1], own_allowance=X.contract(lib["tri"]["op"]["interface"]["steps"], (n,))) for n in grid[:16]]
    for r in out["tri"]:
        r.update(inside=r["value"] is not None and r["steps"] < r["own_allowance"], native=X.NATIVE["tri"](r["x"]))
    mem = list(range(1, 40)) + [0]
    out["hop"] = [dict(s=3, k=k, value=need(lib["hop"], (3, k), mem)[0], steps=need(lib["hop"], (3, k), mem)[1], own_allowance=X.contract(lib["hop"]["op"]["interface"]["steps"], (3, k))) for k in (0, 1, 5, 30, 100, 400, 4000)]
    return out


def stories(d):
    for x in map(json.loads, open(d + "/items.jsonl")):
        val = {q["index"]: q["value"] for q in x["quantities"]}
        v = [val[p] for p in sorted(val)]
        if len(v) <= NQ:
            yield v


def refused_by_rule(op, x, y):
    return op == "rem" and y == 0 or op == "mul" and x * y > 20000


def evaluate(ex, v, tally):
    """ground003.prepare's evaluations for one story; None propagates as there."""
    first = {}
    for o, i, j in itertools.product(range(5), range(len(v)), range(len(v))):
        if i == j:
            continue
        op = OPS[o]
        if refused_by_rule(op, v[i], v[j]):
            tally["rule"] += 1
            first[o, i, j] = None
        else:
            first[o, i, j] = ex.call(op, v[i], v[j])
    for (o, i, j), w in first.items():
        for k in range(len(v)):
            if k in (i, j):
                continue
            for o2, s in itertools.product(range(5), (1, 2)):
                if w is None:
                    tally["first_missing"] += 1
                    continue
                a, b = (w, v[k]) if s == 1 else (v[k], w)
                if refused_by_rule(OPS[o2], a, b):
                    tally["rule"] += 1
                else:
                    ex.call(OPS[o2], a, b)


def sets(lib):
    import collections
    policies = {"round1 (native for every operation, grid check to 60)": dict(order=("supplied", "unverified-native"), native=X.NATIVE),
                "acquired only, own contract": dict(order=("supplied", "acquired")),
                "acquired only, wide contract (max 2^26)": dict(order=("supplied", "acquired"), steps=WIDE),
                "verified acceleration, else acquired (own contract)": dict(order=("supplied", "verified", "acquired"), native=X.NATIVE, proofs=X.PROOFS),
                "verified acceleration, else acquired (wide contract)": dict(order=("supplied", "verified", "acquired"), native=X.NATIVE, proofs=X.PROOFS, steps=WIDE)}
    out = {}
    for pname, kw in policies.items():
        ex, per = X.Executor(lib, **kw), {}
        for sname, d in SETS.items():
            before, tally, t0, n = dict(ex.calls), collections.Counter(), time.time(), 0
            for v in stories(d):
                evaluate(ex, v, tally)
                n += 1
            per[sname] = dict(stories=n, calls={m: c - before.get(m, 0) for m, c in ex.calls.items()}, not_evaluated=dict(tally), secs=round(time.time() - t0, 1))
            print(pname, sname, per[sname], flush=True)
        rep = ex.report()
        if "acquired" in kw["order"]:
            by = collections.Counter()
            worst = {}
            for (name, args), (mode, val, beyond) in ex.memo.items():
                by[name, mode, bool(beyond)] += 1
                if mode == "refused":
                    worst.setdefault(name, []).append(args)
            rep["distinct_by_operation"] = {f"{n}/{m}/{'beyond' if b else 'within'}": c for (n, m, b), c in sorted(by.items())}
            rep["refused_examples"] = {n: sorted(a, key=sum)[:5] for n, a in worst.items()}
        if "native" in kw:
            n, bad = ex.audit(300)
            rep["audit"] = dict(checked=n, disagree=bad[:10])
        out[pname] = dict(per_set=per, total=rep)
        print(pname, rep, flush=True)
    return out


def main():
    out, what = sys.argv[1], sys.argv[2:] or ["curves", "sets"]
    lib = {c["name"]: c for c in A.build(100, ["mul", "max2", "absdiff", "rem", "tri", "hop"], dict(libraries=[]), threading.Lock())}
    res = dict(engine=M.BIN, capabilities={n: dict(id=c["id"], nodes=c["op"]["nodes"], frame=c["op"]["frame"], steps=c["op"]["interface"]["steps"]) for n, c in lib.items()}, proofs={k: v[2] for k, v in X.PROOFS.items()})
    if "curves" in what:
        res["curves"] = curves(lib)
    if "sets" in what:
        res["sets"] = sets(lib)
    json.dump(res, open(out, "w"), indent=1)


main()
