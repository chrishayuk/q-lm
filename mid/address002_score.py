"""MID-ADDRESS-002: tables from the evaluation files (docs/mid/tables/address002/eval-*.json). Applies the protocol's marks, nothing else.
    python3 mid/address002_score.py FILE.json ...
"""
import collections, json, sys

ARMS = ["relevant", "pair4", "direct4", "random4", "full", "widen", "pair3", "dyn"]
rows = {}
for f in sys.argv[1:]:
    for r in json.load(open(f))["rows"]:
        if r["arm"] in ARMS:
            rows[(r["task"], r["seed"], r["arm"])] = r
group = lambda r: ("loops" if r["depth"] == 0 else f"{'fresh' if r['task'][0] == 'e' else 'seen'} {r['depth']}")
cells = collections.defaultdict(lambda: collections.Counter())
rec, cost = collections.defaultdict(list), collections.defaultdict(list)
for (t, s, a), r in sorted(rows.items()):
    c = cells[(group(r), a)]
    c["n"] += 1
    dyn = r.get("dyn") or {}
    if r.get("success"):
        c["exact"] += 1
        if r.get("by") == "derivation":
            c["derived"] += 1
    elif r.get("found"):
        c["wrong"] += 1
    elif "wall clock" in str(dyn.get("status")) or r.get("error"):
        c["wall"] += 1
    else:
        c["budget"] += 1
    if r.get("recall") is not None:
        rec[(group(r), a)].append(r["recall"])
    if r.get("expansions") is not None:
        cost[(group(r), a)].append(r["expansions"])
groups = sorted({g for g, _ in cells})
med = lambda v: sorted(v)[len(v) // 2] if v else None
print("exact / found-but-wrong / out-of-budget / wall clock, of n; mean recall of the needed operations; median expansions (millions)")
for g in groups:
    print(f"\n## {g}")
    for a in ARMS:
        c = cells.get((g, a))
        if c:
            v = rec.get((g, a))
            m = med(cost.get((g, a)))
            print(f"| {a} | {c['exact']} / {c['wrong']} / {c['budget']} / {c['wall']} of {c['n']} | {'' if not v else round(sum(v) / len(v), 2)} | {'' if m is None else round(m / 1e6, 2)} |"
                  + (f" derived {c['derived']}" if a == "dyn" else ""))
tot = collections.defaultdict(lambda: [0, 0])
for (g, a), c in cells.items():
    if g != "loops":
        k = (g.split()[0], a)
        tot[k][0] += c["exact"]
        tot[k][1] += c["n"]
print("\n## three to five applications")
for kind in ("seen", "fresh"):
    print(kind, {a: f"{tot[(kind, a)][0]}/{tot[(kind, a)][1]}" for a in ARMS if (kind, a) in tot})
d = [r for r in rows.values() if r["arm"] == "dyn" and r["depth"]]
if d:
    parts = collections.Counter()
    for r in d:
        for k, (e, s) in r["dyn"]["cost"].items():
            parts[k + " expansions"] += e
            parts[k + " steps"] += s
    print("\ndyn cost, mean per run:", {k: round(v / len(d)) for k, v in parts.items()})
    print("dyn failures:", [(r["task"], r["seed"], r["dyn"]["status"], r.get("terms"), r.get("offered"), r.get("exact")) for r in d if not r.get("success")])
