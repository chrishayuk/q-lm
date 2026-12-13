"""QLM-VINDEX-003 stage D: native qlm's abs_diff over the frozen grid. usage: native.py PKG LIBRARY OUT"""
import json, sys
sys.path.insert(0, sys.argv[1])
import qlm
from qlm.capabilities import call_operation

lib = json.load(open(sys.argv[2]))
entry = lib["capabilities"]["arithmetic.abs_diff"]["operation"]
LO, HI = -(1 << 63), (1 << 63) - 1
special = [LO, LO + 1, -(1 << 62), -(1 << 31), -7, -3, -1, 0, 1, 2, 3, 7, 1 << 31, 1 << 62, HI - 1, HI]
pairs = [(a, b) for a in range(-20, 21) for b in range(-20, 21)] + [(a, b) for a in special for b in special]
rows = []
for a, b in pairs:
    try:
        results, steps, allowance = call_operation(json.dumps(entry), [a, b], 1000, result_bits=256, work_bits=256, store_bits=1 << 20)
        native, error = results[0], None
    except ValueError as e:  # the binding returns results as 64-bit integers
        native, steps, allowance, error = None, None, None, str(e)
    # the reading of the nodes, for the classification of D1 and D2 only
    d = a - b
    computed = [d]
    reading = d
    if d < 0:
        b1 = d + a
        d2 = a - b1
        computed += [b1, d2]
        reading = d2
        assert d2 >= 0
    rows.append({"a": a, "b": b, "native": native, "error": error, "steps": steps, "allowance": allowance,
                 "reading": reading, "fits": all(LO <= v <= HI for v in computed)})
out = {"engine": qlm.ENGINE_REVISION, "program": "arithmetic.abs_diff", "rows": rows}
json.dump(out, open(sys.argv[3], "w"))
agree = sum(r["reading"] == r["native"] for r in rows)
print(f"{len(rows)} pairs; reading agrees with native on {agree}; fits in i64: {sum(r['fits'] for r in rows)}; steps {sorted(set(r['steps'] for r in rows if r['steps'] is not None))}; native errors {[(r['a'], r['b'], r['error']) for r in rows if r['error']]}; engine {qlm.ENGINE_REVISION[:7]}")
