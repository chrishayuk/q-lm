"""Score MID-ADDRESS-001 against its frozen marks. Reads the evaluation only.
A row without 'success' had no program found, and counts as a failure."""
import collections as C
import json
import sys

R = json.load(open(sys.argv[1]))["rows"]
TASKS = "diffhop maxmul remmul mul3 trimul trihop".split()
ARMS = "flat random direct intermediate pair paircost ordered".split()
keys = [(r["task"], r["seed"], r["size"], r["arm"]) for r in R]
assert len(keys) == len(set(keys)), "duplicate rows"
assert all("success" in r or not r["found"] for r in R)
ok = lambda r: bool(r.get("success"))


def status(r):
    if ok(r):
        return "success"
    return "found_wrong" if r["found"] else r["queries"][-1]["status"] if r.get("queries") else str(r["error"])


def show(size, arm):
    q = [r for r in R if r["arm"] == arm and (size is None or r["size"] == size)]
    print(size, arm, f"{sum(map(ok, q))}/{len(q)}", {t: sum(ok(r) for r in q if r["task"] == t) for t in TASKS},
          dict(C.Counter(map(status, q))), "all relevant offered", sum(r["recall"] == 1 for r in q),
          "max probe steps", max((r.get("probe_steps") or 0) for r in q), "by seed", [sum(ok(r) for r in q if r["seed"] == s) for s in range(5)])
    return q


sub = show(None, "subset")
show(None, "none")
S = sum(map(ok, sub))
for z in (16, 64):
    n = {a: sum(map(ok, show(z, a))) for a in ARMS}
    for a in ARMS:
        if a != "random":
            print("MARK", z, a, "passes" if S >= 20 and n[a] >= .8 * S and n["random"] <= n[a] / 2 else "fails", n[a], "of subset", S, "random", n["random"])
    B = {(r["task"], r["seed"]): ok(r) for r in sub}
    for a in ("pair", "paircost"):
        print(z, a, "vs subset", C.Counter((ok(r), B[r["task"], r["seed"]]) for r in R if r["arm"] == a and r["size"] == z))
print("total", len(R))
