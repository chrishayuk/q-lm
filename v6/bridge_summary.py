"""Summarise SEMANTIC-BRIDGE-001 (v6/bridge.py) runs: per-arm held-out-family accuracy over partitions, paired
partition-bootstrap 95% intervals (10,000 resamples of partitions; partitions share families, so intervals are
optimistic, as in mid session 001), the verb-quantity failure family, the presence probes, and a reproduction check
against mid's recorded per-partition `emb` results.
    python3 v6/bridge_summary.py OUT.json IN1.json [IN2.json ...]
Prototype status: analysis or report; summary of v6/bridge.py runs; no qlm engine use.
"""
import json, sys
from collections import defaultdict

import numpy as np

out, ins = sys.argv[1], sys.argv[2:]
rows, probes = [], []
for f in ins:
    r = json.load(open(f))
    rows += r["rows"]; probes += r.get("probes", [])
FAILK = ["less", "owned", "kept", "took-from", "given-by", "fewer"]
rng = np.random.default_rng(0)


def boot(d):
    d = np.asarray(d)
    idx = rng.integers(0, len(d), (10000, len(d)))
    m = d[idx].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


S = {"arms": {}, "paired": {}, "fail": {}, "probe": {}, "repro": {}}
by = defaultdict(dict)
for r in rows:
    if r["split"] == "heldfam":
        by[(r["arm"], r["n"])][r["partition"]] = r
for (arm, n), d in sorted(by.items()):
    parts = sorted(d)
    acc = [d[p]["acc"] for p in parts]
    S["arms"][f"{arm}@{n}"] = dict(partitions=len(parts), acc=boot(acc), min=min(acc), max=max(acc),
                                   trace=float(np.mean([d[p]["trace"] for p in parts])),
                                   unit_frame=float(np.mean([d[p]["unit_frame"] for p in parts])),
                                   unit_lab=float(np.mean([d[p]["unit_lab"] for p in parts])))
    # failure family pooled over partitions (units and stories), per tag
    fr = {}
    for k in FAILK:
        c = defaultdict(int)
        for p in parts:
            for kk, v in d[p]["fail"].get(k, {}).items():
                c[kk] += v
        if c["units"]:
            fr[k] = dict(units=c["units"], partitions=sum(1 for p in parts if k in d[p]["fail"]),
                         frame=c["frame"] / c["units"], lab=c["lab"] / c["units"],
                         gold_in_train=c["gold_in_train"] / c["units"],
                         stories=c["stories"], story_acc=c["stories_correct"] / c["stories"],
                         story_trace=c["stories_trace"] / c["stories"],
                         gold={kk[5:]: v for kk, v in c.items() if kk.startswith("gold:")},
                         pred=dict(sorted(((kk[5:], v) for kk, v in c.items() if kk.startswith("pred:")), key=lambda x: -x[1])[:4]))
    S["fail"][f"{arm}@{n}"] = fr
# paired differences
pairs = [("E10+H1", "E10"), ("E10+K2", "E10"), ("E10+H1", "E10+K2"), ("E10+K2+H1", "E10+K2"), ("E10+K2+H1", "E10"),
         ("H1", "K2"), ("ctx10", "E10"), ("read10", "E10"), ("E10+rQ", "E10"), ("E10+rEnd", "E10"),
         ("E100", "E10"), ("E100", "E10+H1"), ("E100", "E10+K2"), ("E10", "word"), ("E10", "slots"), ("E10+H1", "word"),
         ("E10+H1+chk", "E10+chk"), ("E10+K2+chk", "E10+chk"), ("E10+H1+chk", "E10+K2+chk"), ("E10+rEnd+chk", "E10+chk"), ("E100+chk", "E10+chk"), ("E100+chk", "E10+H1+chk"), ("E10+chk", "E10"),
         ("E100+K2h", "E100"), ("E100+H1h", "E100"), ("E100+H1h", "E100+K2h"), ("E100+K2h+chk", "E100+chk"), ("E100+H1h+chk", "E100+chk"), ("E100+H1h+chk", "E100+K2h+chk"), ("E100+H1h+chk", "E10+H1+chk")]
ns = sorted({n for _, n in by})
for n in ns:
    for a, b in pairs:
        da, db = by.get((a, n), {}), by.get((b, n), {})
        ps = sorted(set(da) & set(db))
        if not ps:
            continue
        diff = [da[p]["acc"] - db[p]["acc"] for p in ps]
        S["paired"][f"{a} - {b} @{n}"] = dict(diff=boot(diff), wins=sum(x > 0 for x in diff), ties=sum(x == 0 for x in diff), partitions=len(ps))
        # paired on the failure family's unit frame accuracy (partitions where the family is held out)
        for k in ("less", "owned", "kept", "took-from", "given-by"):
            fa = [(da[p]["fail"][k]["frame"] / da[p]["fail"][k]["units"], db[p]["fail"][k]["frame"] / db[p]["fail"][k]["units"])
                  for p in ps if k in da[p]["fail"] and k in db[p]["fail"]]
            if fa:
                S["paired"].setdefault(f"{a} - {b} @{n} failure-unit-frame", {})[k] = dict(
                    diff=float(np.mean([x - y for x, y in fa])), partitions=len(fa), a=float(np.mean([x for x, _ in fa])), b=float(np.mean([y for _, y in fa])))
# probes
pk = defaultdict(lambda: defaultdict(list))
for pr in probes:
    for k, v in pr.items():
        if k == "partition":
            continue
        pk[k]["all"].append(v["all"])
        for f in FAILK:
            if f in v:
                pk[k][f].append(v[f])
for k, d in pk.items():
    S["probe"][k] = {"all": float(np.mean(d["all"])), "partitions": len(d["all"]),
                     **{f: [int(sum(x[0] for x in d[f])), int(sum(x[1] for x in d[f]))] for f in FAILK if d[f]}}
# reproduction: mid's recorded emb (10k base: families-base-fblock-F1-10k.json; 100k: families.json), n = 1000/100
for arm, f in (("E10", "docs/mid/tables/session001/families-base-fblock-F1-10k.json"), ("E100", "docs/mid/tables/session001/families.json"),
               ("word", "docs/mid/tables/session001/families.json"), ("E10+chk", "docs/mid/tables/session001/checked-base-fblock-F1-10k.json"),
               ("E100+chk", "docs/mid/tables/session001/checked.json")):
    if f is None:
        continue
    ref = {(r["partition"], r["n"]): r["acc"] for r in json.load(open(f))["rows"] if r["arm"] == {"word": "lr", "E10+chk": "emb+chk", "E100+chk": "emb+chk"}.get(arm, "emb") and r["split"] == "heldfam"}
    for n in ns:
        d = by.get((arm, n), {})
        common = [p for p in d if (p, n) in ref]
        if common:
            S["repro"][f"{arm}@{n}"] = dict(partitions=len(common), max_abs_diff=float(max(abs(d[p]["acc"] - ref[(p, n)]) for p in common)))
json.dump(S, open(out, "w"), indent=1)
for k, v in S["arms"].items():
    print(f"{k:16s} {v['acc'][0]:.3f} [{v['acc'][1]:.3f},{v['acc'][2]:.3f}] min {v['min']:.2f} max {v['max']:.2f} trace {v['trace']:.3f} unit {v['unit_frame']:.3f} lab {v['unit_lab']:.3f} (P={v['partitions']})")
for k, v in S["paired"].items():
    if "diff" in v:
        print(f"{k:28s} {v['diff'][0]:+.3f} [{v['diff'][1]:+.3f},{v['diff'][2]:+.3f}] wins {v['wins']}/{v['partitions']}")
    else:
        print(f"{k:28s} " + "  ".join(f"{f}: {x['a']:.2f}-{x['b']:.2f}={x['diff']:+.2f}(P{x['partitions']})" for f, x in v.items()))
for a, fr in S["fail"].items():
    print(a, "  ".join(f"{k}: frame {v['frame']:.2f} lab {v['lab']:.2f} inTrain {v['gold_in_train']:.2f} pred {list(v['pred'])[:2]}" for k, v in fr.items()))
for k, v in S["probe"].items():
    print("probe", k, v)
print("repro", S["repro"])
