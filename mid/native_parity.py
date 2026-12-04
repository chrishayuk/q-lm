"""Rust term search against the recorded Python runs (COMPOSE-001 development): same libraries (pinned engine), same
examples, same limits. Compares outcome, expansions, steps, program behaviour on held-out inputs and the operations used.
    QLM_SYNTH=<pinned> NATIVE=<new binary> python3 mid/native_parity.py OUT.json"""
import json, os, random, subprocess, sys, threading, time
sys.argv, ARGV = [sys.argv[0], "/dev/null", "0", "none", "none"], sys.argv
HERE = __file__.rsplit("/", 1)[0]
sys.path.insert(0, HERE)
src = open(HERE + "/compose001_deep.py").read().rsplit("\nmain()", 1)[0]
D = dict(__file__=HERE + "/compose001_deep.py", __name__="d")
exec(compile(src, "deep", "exec"), D)
A, M = D["A"], D["M"]
NATIVE, T = os.environ["NATIVE"], HERE + "/../docs/mid/tables/compose001/"


def native(task, seed, caps, arm, cap, choices, steps, keep, secs, slots=1 << 16):
    pool = A.pool_of(task, seed)
    init = [pool[i * (len(pool) - 1) // 3] for i in range(4)] if arm == "growing" else pool
    store = {}
    for c in caps:
        store.update(c["store"])
    req = dict(frame=dict(data=M.TASKS[task][1], constants=M.CONST), ops=["ADD", "SUB"], read=True, output=0, initial=init, pool=pool,
               plan=dict(M.PLAN, max_expansions_per_query=choices, max_steps_per_query=steps, call_slots=slots, max_rounds=100), time_limit_secs=secs,
               capabilities=store, library=[dict(capability=c["id"]) for c in caps],
               terms=dict(max_applications=cap, keep="every" if arm == "tree" else "distinct", max_terms=keep, max_bytes=1 << 34))
    p = subprocess.run(["/usr/bin/time", "-l", "nice", "-n", "10", NATIVE, "-"], input=json.dumps(req), capture_output=True, text=True, timeout=secs + 60)
    assert p.returncode == 0, p.stderr
    r = json.loads(p.stdout)
    r["rss"] = next(int(x.split()[0]) for x in p.stderr.splitlines() if "maximum resident" in x)
    if r["found"]:
        g = M.judge(task, r["program"], f"held:{seed}")
        ids = {c["id"]: c["name"] for c in caps}
        r.update(judged=g, success=g["exact"] == g["held"], used=sorted(names(r["program"], caps)))
    return r


def names(prog, caps):
    """Which offered capabilities the program carries, by their nodes and interface."""
    key = lambda o: json.dumps([o["nodes"], o["frame"], o["interface"]], sort_keys=True)
    # compared by canonical identity, not by how the operation is written
    ids = M.merge(dict(library=prog["operations"]))[1] if prog["operations"] else []
    by = {c["id"]: c["name"] for c in caps}
    return [by.get(i, "?") for i in ids]


CASES = [("dev-relevant.json", 4, None, 3_000_000, 900), ("dev-library64.json", 4, "all", 3_000_000, 900), ("dev-deep.json", 5, None, 3_000_000, 120),
         ("dev-deep-seed301.json", 5, None, 3_000_000, 120), ("dev-deep-loops.json", 5, None, 3_000_000, 120), ("dev-deep-library.json", 5, "all", 3_000_000, 120)]


def main():
    out, only = ARGV[1], ARGV[2:]
    res, libs = dict(native=NATIVE, rows=[]), {}
    for file, cap, _, keep, secs in CASES:
        if only and file not in only:
            continue
        d = json.load(open(T + file))
        for row in d["rows"]:
            arm, _, frac = row["arm"].partition("@")
            arm = arm.partition("+")[0]
            every = row["arm"].endswith("+all") or file == "dev-deep-library.json"
            if arm not in ("tree", "dedup", "growing"):
                continue
            seed, f = row["seed"], dict(third=1 / 3, rest=2 / 3).get(frac, 1.0)
            kind = (seed, bool(every), file == "dev-library64.json" and every)
            if kind not in libs:
                if every:
                    ns = list(A.DISTRACT)
                    random.Random(f"a001:lib:{seed}").shuffle(ns)
                    libs[kind] = A.build(seed, A.RELEVANT + ns[:59], dict(libraries=[]), threading.Lock())
                    if kind[2]:                             # compose001.main's order and cut
                        rel = [c for c in libs[kind] if c["name"] in A.RELEVANT]
                        libs[kind] = rel + [c for c in libs[kind] if c not in rel][:max(0, 64 - len(rel))]
                else:
                    libs[kind] = A.build(seed, A.RELEVANT, dict(libraries=[]), threading.Lock())
            caps = libs[kind] if every else [c for c in libs[kind] if c["name"] in A.TASKDEF[row["task"]][0]]
            t0 = time.time()
            r = native(row["task"], seed, caps, arm, cap, int(30_000_000 * f), int(1e10 * f), keep, int(secs * f) or 1)
            rec = dict(file=file, task=row["task"], seed=seed, arm=row["arm"], caps=len(caps),
                       py=dict(status=row["status"], choices=row["choices"], steps=row["steps"], secs=row["secs"], success=row.get("success"), used=sorted(row.get("used") or []), restarts=row.get("restarts")),
                       rs=dict(status=r["status"], choices=r["expansions"], steps=r["steps"], secs=round(r["secs"], 3), success=r.get("success"), used=r.get("used", []), restarts=len(r["queries"]) - 1, rss=r["rss"],
                               kept=max(q["kept"] for q in r["queries"])))
            res["rows"].append(rec)
            p, q = rec["py"], rec["rs"]
            print(file, row["task"], row["arm"], "|", p["status"], "->", q["status"], "| exact", p["success"], q["success"], "| used same", p["used"] == q["used"], "| choices", p["choices"], q["choices"], "| steps", p["steps"], q["steps"], "| secs", p["secs"], q["secs"], "| restarts", p["restarts"], q["restarts"], flush=True)
            json.dump(res, open(out, "w"), indent=1)


main()
