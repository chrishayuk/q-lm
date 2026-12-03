"""MID-COMPUTE-011: what calls cost, and what remembering them saves (engine `qlm-synth`, branch perf/call-cache).

Re-runs COMPUTE-010's promoted searches (same requests) with no call memory and with several sizes, and checks that
every query is the same: status, choices, logical steps, program. Optional PROBE: an instrumented build that counts
distinct argument tuples.

    QLM_SYNTH=<binary> [PROBE=<binary>] python3 mid/compute011.py OUT.json
"""
import concurrent.futures, json, os, re, subprocess, sys, threading, time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import compute010 as C  # noqa: E402

SIZES = [0, 1 << 10, 1 << 14, 1 << 18, 1 << 22]
CASES = [("factorial", 0), ("power", 0), ("power", 1)]


def request(task, seed, lib, slots):
    initial, pool = C.samples(task, seed)
    plan = dict(C.PLAN, max_nodes=4)
    if slots is not None:
        plan["call_slots"] = slots
    return dict(frame=dict(data=C.TASKS[task][2], constants=C.CONST), ops=["ADD", "SUB"], read=False, output=0, initial=initial,
                pool=pool, plan=plan, time_limit_secs=C.SECS, library=lib)


def run(binary, req):
    t = time.time()
    p = subprocess.run(["/usr/bin/time", "-l", "nice", "-n", "10", binary, "-"], input=json.dumps(req), capture_output=True, text=True, timeout=C.SECS + 60)
    rss = [int(x.split()[0]) for x in p.stderr.splitlines() if "maximum resident" in x]
    user = re.search(r"([\d.]+) user", p.stderr)
    return (json.loads(p.stdout) if p.returncode == 0 else dict(error=p.stderr[-500:])), dict(
        wall=round(time.time() - t, 2), user=float(user.group(1)) if user else None, rss=rss[0] if rss else None,
        probe=next((l for l in p.stderr.splitlines() if l.startswith("PROBE")), None))


def main():
    out, binary, rows, lock = sys.argv[1], C.BIN, [], threading.Lock()
    libs = {s: [C.promote(C.acquire("mul", s, [], 2), 3)] for s in {s for _, s in CASES}}

    def one(job):
        task, seed, slots, b = job
        r, m = run(b, request(task, seed, libs[seed], slots))
        row = dict(task=task, seed=seed, slots=slots, probe=m.pop("probe"), **m)
        if "error" in r:
            row["error"] = r["error"]
        else:
            row.update(found=r["found"], nodes=r["program"]["nodes"] if r["found"] else None,
                       logical=[(q["nodes"], q["examples"], q["status"], q["expansions"], q["steps"]) for q in r["queries"]],
                       calls=sum(q.get("calls", 0) for q in r["queries"]), hits=sum(q.get("call_hits", 0) for q in r["queries"]),
                       saved=sum(q.get("steps_saved", 0) for q in r["queries"]), steps=sum(q["steps"] for q in r["queries"]))
        with lock:
            rows.append(row)
            print({k: v for k, v in row.items() if k not in ("logical", "nodes")}, flush=True)
            json.dump(rows, open(out, "w"), indent=0)
    jobs = [(t, s, n, binary) for t, s in CASES for n in SIZES]
    if os.environ.get("PROBE"):
        jobs += [(t, s, None, os.environ["PROBE"]) for t, s in CASES[:2]]
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        list(ex.map(one, jobs))
    for t, s in CASES:
        g = [r for r in rows if (r["task"], r["seed"]) == (t, s) and "error" not in r and r["slots"] is not None]
        print(t, s, "identical at every size:", all((r["logical"], r["nodes"]) == (g[0]["logical"], g[0]["nodes"]) for r in g))


if __name__ == "__main__":
    main()
