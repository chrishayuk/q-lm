"""MID-ADDRESS-003: tables and marks from the evaluation files (protocol docs/mid/address-003-protocol.md).

    python3 mid/address003_score.py EVAL.json [REPRO.json REPORTED.json]
"""
import collections, json, statistics, sys

ARMS = ("none", "relevant", "full", "pair4", "widen", "dyn")
WRONG = ("found_but_wrong: training", "found_but_wrong: interpolation", "found_exact_interp: wrong on extrapolation")


def outcome(r):
    if r.get("success"):
        return "exact"
    if r.get("outcome") in WRONG:
        return "wrong (extrapolation only)" if r["outcome"].startswith("found_exact_interp") else "wrong"
    if r.get("error"):
        return "guard or error"
    return "not found"


def table(rows, groups, key):
    print("| arm | " + " | ".join(f"{g} ({sum(1 for r in rows if r['arm'] == 'relevant' and key(r) == g)})" for g in groups) + " | **all** | wrong | wrong, extrapolation only | not found |")
    print("|---|" + "---|" * (len(groups) + 4))
    for arm in ARMS:
        a = [r for r in rows if r["arm"] == arm]
        if not a:
            continue
        c = collections.Counter(outcome(r) for r in a)
        print(f"| {arm} | " + " | ".join(str(sum(1 for r in a if key(r) == g and r.get("success"))) for g in groups)
              + f" | **{c['exact']}** of {len(a)} | {c['wrong']} | {c['wrong (extrapolation only)']} | {c['not found'] + c['guard or error']} |")


def main():
    d = json.load(open(sys.argv[1]))
    rows = d["rows"]
    which = d["set"]
    print(f"set {which}: {len({r['task'] for r in rows})} tasks; budget {d['budget']}\n")
    if which == "B":
        table(rows, ["left", "right", "after", "before"], lambda r: r["shape"])
    else:
        table(rows, [3, 4, 5], lambda r: r["apps"])
    by = {(r["task"], r["arm"]): r for r in rows}
    tasks = sorted({r["task"] for r in rows})
    ex = lambda arm: {t for t in tasks if by.get((t, arm), {}).get("success")}
    o, dy = ex("relevant"), ex("dyn")
    print(f"\nmark primary: dyn {len(dy)} against 80% of the oracle's {len(o)} = {0.8 * len(o):.1f}: {'PASS' if len(dy) >= 0.8 * len(o) else 'FAIL'}")
    for other in ("full", "widen", "pair4"):
        print(f"mark above {other}: dyn {len(dy)} against {len(ex(other))}: {'PASS' if len(dy) > len(ex(other)) else 'FAIL'}")
    print(f"dyn exact and oracle not: {sorted(dy - o)}; oracle exact and dyn not: {sorted(o - dy)}")
    hard = set(tasks) - ex("none")
    print(f"\ntasks not exact with no capability: {len(hard)}; exact among them: " + ", ".join(f"{a} {len(ex(a) & hard)}" for a in ARMS))
    print("\ndyn: how", dict(collections.Counter((r.get("by"), r["dyn"]["status"], outcome(r)) for r in rows if r["arm"] == "dyn")))
    print("\n| arm | exact by terms / graph / forward / derivation / search | recall of the defining capabilities (mean) | median expansions, all runs | median expansions when exact | median steps when exact | guards |")
    print("|---|---|---|---|---|---|---|")
    for arm in ARMS:
        a = [r for r in rows if r["arm"] == arm]
        if not a:
            continue
        how = collections.Counter(r.get("by") for r in a if r.get("success"))
        rec = [r["recall"] for r in a if r.get("recall") is not None]
        e_all = [r["expansions"] for r in a if "expansions" in r]
        e_ok = [r["expansions"] for r in a if r.get("success")]
        s_ok = [r["steps"] for r in a if r.get("success")]
        guards = sum(1 for r in a if r.get("error") or (r.get("dyn") or {}).get("status", "").startswith("wall"))
        print(f"| {arm} | {how.get('terms', 0)} / {how.get('graph', 0)} / {how.get('forward', 0)} / {how.get('derivation', 0)} / {how.get('search', 0)} | "
              f"{statistics.mean(rec) if rec else float('nan'):.2f} | {statistics.median(e_all) if e_all else 0:,.0f} | {statistics.median(e_ok) if e_ok else 0:,.0f} | {statistics.median(s_ok) if s_ok else 0:,.0f} | {guards} |")
    print("\nwrong programs:")
    for r in rows:
        if outcome(r).startswith("wrong"):
            print(f"  {r['arm']} {r['task']}: {r['outcome']}; train {r['train']} interp {r['interp']} extrap {r['extrap']}; by {r.get('by')}; {r.get('term', '')}")
    print("\nnot found by dyn:")
    for r in rows:
        if r["arm"] == "dyn" and not r.get("found"):
            print(f"  {r['task']}: {r['dyn']['status']}; cost {r['dyn']['cost']}; fallback offered {r.get('offered')} recall {r.get('recall')}")
    cost = collections.defaultdict(lambda: [0, 0])
    n = 0
    for r in rows:
        if r["arm"] == "dyn":
            n += 1
            for k, (e, s) in r["dyn"]["cost"].items():
                cost[k][0] += e
                cost[k][1] += s
    print("\ndyn mean cost per run (expansions, steps):", {k: (round(e / n), round(s / n)) for k, (e, s) in cost.items()})
    if which == "B":
        print("\nneeds of the exact programs (defining capabilities both / some / none needed):")
        for arm in ARMS:
            a = [r for r in rows if r["arm"] == arm and r.get("success") and r.get("needed") is not None]
            if not a:
                continue
            c = collections.Counter("both" if set(r["need"]) <= set(r["needed"]) else "some" if set(r["need"]) & set(r["needed"]) else "none" for r in a)
            print(f"  {arm}: {dict(c)}")
    if len(sys.argv) > 3:
        rep, old = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
        print("\nreproduction of the benchmark's arms (reported -> rerun), by outcome:")
        for arm in ("A", "P", "P+8", "ALL"):
            a = collections.Counter(r["outcome"] for r in old["rows"] if r["arm"] == arm)
            b = collections.Counter(r["outcome"] for r in rep["rows"] if r["arm"] == arm)
            print(f"  {arm}: " + "; ".join(f"{k} {a[k]} -> {b[k]}" for k in sorted(set(a) | set(b))))
            oa = {r["task"]: r["outcome"] for r in old["rows"] if r["arm"] == arm}
            ob = {r["task"]: r["outcome"] for r in rep["rows"] if r["arm"] == arm}
            ch = [(t, oa[t], ob[t]) for t in ob if oa.get(t) != ob[t]]
            print(f"     cells run again {len(ob)}; changed {len(ch)}: " + "; ".join(f"{t.split('.')[-1]}: {x} -> {y}" for t, x, y in ch[:40]))
        full = {r["task"] for r in d["rows"] if r["arm"] == "full" and r.get("success")}
        all_old = {r["task"] for r in old["rows"] if r["arm"] == "ALL" and r["outcome"] == "found_exact"}
        print(f"\nwhole library: graph search only (reported ALL) {len(all_old)}; with the term stage (full) {len(full)}")


main()
