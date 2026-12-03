"""MID-COMPUTE-010 analysis: task success and reuse success, measured separately (docs/mid/compute-010.md, amendment 1).

Task success: exact on every held-out input, however the program works. Reuse success: task success, and on at least
one held-out input the program EXECUTES a call whose removal changes the answer (the call is replaced by a no-op and
the run no longer gives the right answer), so a call node that is never reached, or has no effect, does not count.
Engine-independent.

    python3 mid/compute010_score.py RESULTS.json
"""
import collections, json, sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import compute010 as C  # noqa: E402


def evaluate(row, library):
    make, _, data, held = C.TASKS[row["task"]]
    exact = needed = 0
    executed = 0
    for a in held:
        e = make(*a)
        run = lambda nodes: C.execute(nodes, e["inputs"], data, e["budget"] + 1, library)
        ok = run(row["nodes"]) == e["output"]
        exact += ok
        # a call is executed iff replacing every call by a fault changes the run; needed iff a no-op breaks the answer
        noop = [["ADD", n[1], n[1], data, *n[4:]] if n[0].startswith("L") else n for n in row["nodes"]]
        reach = C.execute([n if not n[0].startswith("L") else ["ADD", n[1], n[1], data, n[4], n[5], [None] * 3] for n in row["nodes"]],
                          e["inputs"], data, e["budget"] + 1, library) is None
        executed += ok and reach
        needed += ok and run(noop) != e["output"]
    return dict(task=exact == len(held), exact=exact, held=len(held), executed=executed, needed=needed,
                reuse=exact == len(held) and needed > 0)


def main():
    res = json.load(open(sys.argv[1]))
    acq = {(r["task"], r["seed"]): r for r in res["rows"] if r["arm"] == "acquire"}
    qualified = {k: r["found"] and r["held_out"] == 1.0 for k, r in acq.items()}
    print("acquired operations qualified on independent tests:", {f"{t}{s}": q for (t, s), q in sorted(qualified.items())})
    tally = collections.defaultdict(lambda: collections.Counter())
    for r in sorted((r for r in res["rows"] if r["arm"] != "acquire"), key=lambda r: (r["task"], r["arm"], r["seed"])):
        t = tally[r["task"], r["arm"]]
        t["n"] += 1
        src = {"promoted": "mul", "irrelevant": "inc"}.get(r["arm"])
        if src and not qualified[src, r["seed"]]:
            t["operation not qualified"] += 1
        if not r["found"]:
            t["not found: " + (r["error"] or r["last_status"] or "?")] += 1
            continue
        lib = [dict(frame=dict(data=3, constants=C.CONST), nodes=acq[src, r["seed"]]["nodes"])] if src else []
        e = evaluate(r, lib)
        t["task success" if e["task"] else "found but wrong"] += 1
        t["reuse success"] += e["reuse"]
        print(r["task"], r["arm"], r["seed"], e, f"{r['secs']} s")
    for k in sorted(tally):
        print(*k, dict(tally[k]))


if __name__ == "__main__":
    main()
