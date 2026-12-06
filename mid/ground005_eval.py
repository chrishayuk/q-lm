"""MID-GROUND-001, the one G4 evaluation (and its dry run on set F): a WRAPPER round the frozen round-2 learner. It changes nothing in
ground001-004: it runs ground004.main (or ground004_acquired, G005_EXEC=acquired) with the same command line, records which items were
answered and expressed right (ids and booleans only, no text), and writes aggregates by kind, operation and operation pair with every
item of the evaluation file in the denominator (an item the loader drops counts as a failure).
    G005_EXEC=native|acquired G004_ENGINE=... G004_REPS=... G004_KINDS=direct G004_LAMB=0.1 G004_SEEDS=1,2,3,4,5 \
        python3 mid/ground005_eval.py eval OUT.json TRAINDIR,... EVALDIR        -> OUT.json (ground004's), OUT.json.items.json"""
import json, os, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ground004 as R
import numpy as np
ROWS = []
_measure = R.G.measure


def measure(m, w, st, T, ok, val, gold):
    r, hit, ex = _measure(m, w, st, T, ok, val, gold)
    ROWS.append([dict(id=s["id"], op1=s["op1"], op2=s["op2"], answer=bool(h), expression=bool(e)) for s, h, e in zip(st, hit, ex)])
    return r, hit, ex


R.G.measure = measure
if os.environ.get("G005_EXEC", "native") == "acquired":
    import ground004_acquired                    # sets the executor and runs ground004.main
else:
    R.main()
out, ev = sys.argv[2], sys.argv[4]
total = dict(single=0, double=0)
for line in open(ev + "/items.jsonl"):
    total[json.loads(line)["kind"]] += 1
agg = []
for rows in ROWS:
    a = dict(loaded=len(rows), file=total)
    for kind, two in (("single", False), ("double", True)):
        sel = [x for x in rows if (x["op2"] is not None) == two]
        a[kind] = dict(n_loaded=len(sel), n=total[kind], answer=round(sum(x["answer"] for x in sel) / total[kind], 4), expression=round(sum(x["expression"] for x in sel) / total[kind], 4))
        by = {}
        for x in sel:
            k = x["op1"] + ("" if not two else ">" + x["op2"])
            b = by.setdefault(k, [0, 0, 0])
            b[0] += 1
            b[1] += x["answer"]
            b[2] += x["expression"]
        a[kind]["by_operation"] = {k: dict(n=v[0], answer=round(v[1] / v[0], 3), expression=round(v[2] / v[0], 3)) for k, v in sorted(by.items())}
    agg.append(a)
json.dump(dict(argv=sys.argv, execution=os.environ.get("G005_EXEC", "native"), aggregates=agg, items=ROWS), open(out + ".items.json", "w"), indent=1)
for a in agg:
    print("AGGREGATE", json.dumps({k: ({q: v[q] for q in ("n", "n_loaded", "answer", "expression")} if isinstance(v, dict) and "answer" in v else v) for k, v in a.items()}))
