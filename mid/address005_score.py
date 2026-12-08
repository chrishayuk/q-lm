"""MID-ADDRESS-005: tables from evaluation files (protocol docs/mid/address-005-protocol.md).

    python3 mid/address005_score.py FILE.json [FILE.json ..]

Every file holds rows of one set (address003's or address005's format); rows are merged, the first row per (task, arm) kept.
Exact = found_exact (all training, interpolation and extrapolation examples). WRONG = a program was returned and is wrong on
some example; shown apart, never a success.
"""
import collections, json, statistics, sys

WRONG = ("found_but_wrong: training", "found_but_wrong: interpolation", "found_exact_interp: wrong on extrapolation")
BASE = ("reference", "relevant", "full", "dyn")


def outcome(r):
    if r.get("success"):
        return "exact"
    if r.get("outcome") in WRONG:
        return "wrong"
    return "not found"


def main():
    rows, seen, arms = [], set(), []
    for f in sys.argv[1:]:
        for r in json.load(open(f))["rows"]:
            if (r["task"], r["arm"]) not in seen and r["arm"] not in ("pair4", "widen", "none"):
                seen.add((r["task"], r["arm"]))
                rows.append(r)
                if r["arm"] not in arms:
                    arms.append(r["arm"])
    arms = [a for a in BASE if a in arms] + [a for a in arms if a not in BASE]
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    shape = {r["task"]: r["shape"] for r in rows}
    shapes = list(dict.fromkeys(shape[t] for t in tasks))
    by = {(r["task"], r["arm"]): r for r in rows}
    print(f"{len(tasks)} tasks; arms {arms}\n")
    print("| arm | " + " | ".join(f"{s} ({sum(1 for t in tasks if shape[t] == s)})" for s in shapes) + " | **exact** | WRONG program | not found | tasks run | median expansions when exact | median expansions, all |")
    print("|---|" + "---|" * (len(shapes) + 6))
    for arm in arms:
        a = [by[t, arm] for t in tasks if (t, arm) in by]
        c = collections.Counter(outcome(r) for r in a)
        cell = lambda s: f"{sum(1 for r in a if r['shape'] == s and r.get('success'))}" + (f" (+{w} W)" if (w := sum(1 for r in a if r['shape'] == s and outcome(r) == 'wrong')) else "")
        eo = [r["expansions"] for r in a if r.get("success")]
        ea = [r["expansions"] for r in a if "expansions" in r]
        print(f"| {arm} | " + " | ".join(cell(s) for s in shapes) + f" | **{c['exact']}** | {c['wrong']} | {c['not found']} | {len(a)} | {statistics.median(eo) if eo else 0:,.0f} | {statistics.median(ea) if ea else 0:,.0f} |")
    ex = lambda arm: {t for t in tasks if by.get((t, arm), {}).get("success")}
    print("\nby number of applications (exact, WRONG):")
    for arm in arms:
        a = [by[t, arm] for t in tasks if (t, arm) in by]
        n = sorted({r["apps"] for r in a})
        print(f"  {arm}: " + "; ".join(f"{k} applications: {sum(1 for r in a if r['apps'] == k and r.get('success'))} of {sum(1 for r in a if r['apps'] == k)}, wrong {sum(1 for r in a if r['apps'] == k and outcome(r) == 'wrong')}" for k in n))
    cuts = (250_000, 500_000, 1_000_000, 2_000_000, 4_000_000, 8_000_000, 12_000_000)
    print("\nexact programs whose run had spent at most this many expansions when it returned (a cost-to-solve distribution from the runs at their one allowance, NOT runs at smaller allowances):")
    print("| arm | " + " | ".join(f"{c / 1e6:g}M" for c in cuts) + " |\n|---|" + "---|" * len(cuts))
    for arm in arms:
        a = [by[t, arm] for t in tasks if (t, arm) in by and by[t, arm].get("success")]
        print(f"| {arm} | " + " | ".join(str(sum(1 for r in a if r["expansions"] <= c)) for c in cuts) + " |")
    if "dyn" in arms:
        print("\nregression against dyn (exact with dyn, not with the arm) and gain:")
        for arm in arms:
            if arm in BASE:
                continue
            ran = {t for t in tasks if (t, arm) in by}
            lost, gain = sorted((ex("dyn") & ran) - ex(arm)), sorted(ex(arm) - ex("dyn"))
            print(f"  {arm}: lost {lost}; gained {len(gain)} {gain}")
    print("\nhow, per arm (by, outcome):")
    for arm in arms:
        if arm in BASE[:3]:
            continue
        print(f"  {arm}:", dict(collections.Counter((r.get("by") or (r.get("h") or r.get("dyn") or {}).get("status"), outcome(r)) for r in rows if r["arm"] == arm)))
    print("\ncost by stage and part, mean per run (expansions, steps):")
    for arm in arms:
        a = [r for r in rows if r["arm"] == arm and "h" in r]
        if not a:
            continue
        cost = collections.defaultdict(lambda: [0, 0])
        for r in a:
            for st, parts in r["h"]["cost"].items():
                for p, (e, s) in parts.items():
                    cost[f"{st}.{p}"][0] += e
                    cost[f"{st}.{p}"][1] += s
        print(f"  {arm}: " + "; ".join(f"{k} {e / len(a):,.0f} / {s / len(a):,.0f}" for k, (e, s) in cost.items())
              + f" | total mean {statistics.mean(r['expansions'] for r in a):,.0f} / {statistics.mean(r['steps'] for r in a):,.0f}; stored terms max {max(r['h']['stored'] for r in a):,}; wall median {statistics.median(r['wall'] for r in a)} s, max {max(r['wall'] for r in a)} s")
    print("\nhow far the training examples settle the task (joins that returned candidates; held-out check of up to 40, shortest first; not charged, not used by the mechanism):")
    for arm in arms:
        a = [r for r in rows if r["arm"] == arm and r.get("ambiguity")]
        if not a:
            continue
        am = [r["ambiguity"] for r in a]
        print(f"  {arm}: runs with candidates {len(a)}; with more than one candidate term {sum(1 for x in am if x['candidates'] > 1)}; with candidates that differ on held-out examples {sum(1 for x in am if x['wrong'] and x['exact'])}"
              f"; with no exact candidate among those checked {sum(1 for x in am if not x['exact'])}; shortest tied and some tied one wrong {sum(1 for x in am if x['shortest_tied_wrong'])}; chosen wrong {sum(1 for r in a if outcome(r) == 'wrong')}"
              f"; chosen wrong though an exact candidate existed {sum(1 for r in a if outcome(r) == 'wrong' and r['ambiguity']['exact'])}; median candidates {statistics.median(x['candidates'] for x in am)}, max {max(x['candidates'] for x in am)}")
    print("\nWRONG programs:")
    for r in rows:
        if outcome(r) == "wrong":
            print(f"  {r['arm']} {r['task']}: {r['outcome']}; train {r['train']} interp {r['interp']} extrap {r['extrap']}; by {r.get('by')}; {r.get('term', '')}")
    st = [a for a in arms if a.startswith("store:")]
    for arm in st:
        a = [r for r in rows if r["arm"] == arm]
        print(f"\n{arm}: store size at the end {a[-1]['store']}; offered (mean) {statistics.mean(r['h']['offered_abstractions'] for r in a):.1f}; terms that use an abstraction {sum(1 for r in a if r.get('used_abstraction'))}"
              f", of them exact {sum(1 for r in a if r.get('used_abstraction') and r.get('success'))}, wrong {sum(1 for r in a if r.get('used_abstraction') and outcome(r) == 'wrong')}")
    print("\nper task (" + ", ".join(arms) + "): E exact, W wrong, . not found, blank not run")
    for t in tasks:
        print(f"  {t:14s} " + " ".join({"exact": "E", "wrong": "W", "not found": "."}[outcome(by[t, a])] if (t, a) in by else " " for a in arms))


main()
