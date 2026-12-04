"""MID-COMPOSE-001 development: selection and deduplicated term synthesis on ONE account, native (qlm-synth stages).
Seen task formulas (compose001_deep.D), fresh libraries and draws. Budget per run, selection included: 30M expansions, 10^10 steps,
3M terms, 120 s. Arms: relevant (oracle), pair4, direct4, random4, full (no selection); on the loop/condition tasks terms take at most
a third and the graph search the rest (per query at most what is left). k = 4 as in ADDRESS-001.
    QLM_SYNTH=<pinned> NATIVE=<stages binary> python3 mid/compose002.py OUT.json seed,..."""
import json, os, random, subprocess, sys, threading, time
ARGV, sys.argv = sys.argv, [sys.argv[0], "/dev/null", "0", "none", "none"]
HERE = __file__.rsplit("/", 1)[0]
sys.path.insert(0, HERE)
D = dict(__file__=HERE + "/compose001_deep.py", __name__="d")
exec(compile(open(HERE + "/compose001_deep.py").read().rsplit("\nmain()", 1)[0], "deep", "exec"), D)
A, M, TASKS = D["A"], D["M"], D["D"]
NATIVE, E, ST, SECS = os.environ["NATIVE"], 30_000_000, 10 ** 10, 120


def one(task, seed, lib, arm):
    caps = lib[:]
    random.Random(f"c002:order:{seed}:{task}").shuffle(caps)   # ties follow this order, the same in every arm
    need = TASKS[task][1]
    if arm == "relevant":
        caps = [c for c in caps if c["name"] in need]
    if arm == "random4":
        caps = caps[:4]
    pool = A.pool_of(task, seed)
    store = {}
    for c in caps:
        store.update(c["store"])
    loops = TASKS[task][0] == 0
    req = dict(frame=dict(data=4, constants=M.CONST), ops=["ADD", "SUB"], read=True, output=0, initial=pool if not loops else [pool[i * (len(pool) - 1) // 3] for i in range(4)], pool=pool,
               plan=dict(M.PLAN, call_slots=1 << 16, max_rounds=100), time_limit_secs=SECS, capabilities=store, library=[dict(capability=c["id"]) for c in caps],
               terms=dict(max_applications=5, keep="distinct", max_terms=3_000_000, max_bytes=1 << 34),
               budget=dict(max_expansions=E, max_steps=ST, terms_expansions=E // 3 if loops else E, terms_steps=ST // 3 if loops else ST), graph=loops)
    if arm in ("pair4", "direct4"):
        req["select"] = dict(rule=arm[:-1], keep=4, probes=8, max_steps=A.PROBE_STEPS)
    p = subprocess.run(["nice", "-n", "10", NATIVE, "-"], input=json.dumps(req), capture_output=True, text=True, timeout=SECS + 120)
    if p.returncode:
        return dict(task=task, seed=seed, arm=arm, error=p.stderr.strip())
    r = json.loads(p.stdout)
    offered = [caps[j]["name"] for j in r["offered"]]
    row = dict(task=task, depth=TASKS[task][0], seed=seed, arm=arm, library=len(caps), offered=offered if len(offered) < 8 else len(offered), recall=sum(n in offered for n in need) / len(need),
               found=r["found"], terms=r["terms"]["status"], graph=(r["graph"] or {}).get("status"), by="terms" if r["terms"]["status"] == "found" else "graph" if r["found"] else None,
               expansions=r["expansions"], steps=r["steps"], select=r["selection"] and {k: r["selection"][k] for k in ("expansions", "steps", "cut")}, secs=round(r["secs"], 2))
    if r["selection"]:
        s = {caps[j]["name"]: x for j, x in enumerate(r["selection"]["scores"])}
        row["scores"] = dict(needed={n: s.get(n) for n in need}, offered=[s[n] for n in offered])
    if r["found"]:
        g = M.judge(task, r["program"], f"held:{seed}")
        row.update(exact=g["exact"], held=g["held"], success=g["exact"] == g["held"], nodes=len(r["program"]["nodes"]))
    return row


def main():
    out, seeds = ARGV[1], [int(x) for x in ARGV[2].split(",")]
    res = dict(native=NATIVE, libraries=[], rows=[])
    for seed in seeds:
        names = list(A.DISTRACT)
        random.Random(f"a001:lib:{seed}").shuffle(names)
        lib = A.build(seed, A.RELEVANT + names[:59], dict(libraries=[]), threading.Lock())
        res["libraries"].append(dict(seed=seed, kept=len(lib), missing=sorted(set(A.RELEVANT) - {c["name"] for c in lib})))
        print(res["libraries"][-1], flush=True)
        for task in TASKS:
            for arm in ("relevant", "pair4", "direct4", "random4", "full"):
                r = one(task, seed, lib, arm)
                res["rows"].append(r)
                print({k: v for k, v in r.items() if k != "scores"}, flush=True)
                json.dump(res, open(out, "w"), indent=1)


main()
