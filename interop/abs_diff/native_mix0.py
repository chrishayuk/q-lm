"""QLM-VINDEX-004 MIX-0: native qlm's abs_diff on MIX-0's operand grid (a, b in -40, -20, ..., 260), the receipts the
recorded double replays. Values and steps only: the engine has no contract check yet (its PR 2), so no domain outcome is
captured here. usage: native_mix0.py PKG LIBRARY OUT"""
import json, sys
sys.path.insert(0, sys.argv[1])
import qlm
from qlm.capabilities import call_operation

lib = json.load(open(sys.argv[2]))
entry = lib["capabilities"]["arithmetic.abs_diff"]["operation"]
grid = range(-40, 261, 20)
rows = []
for a in grid:
    for b in grid:
        results, steps, allowance = call_operation(json.dumps(entry), [a, b], 1000, result_bits=256, work_bits=256, store_bits=1 << 20)
        rows.append({"a": a, "b": b, "native": results[0], "steps": steps, "allowance": allowance})
json.dump({"engine": qlm.ENGINE_REVISION, "program": "arithmetic.abs_diff", "library": sys.argv[2].split("/qlm/", 1)[-1], "rows": rows}, open(sys.argv[3], "w"))
print(f"{len(rows)} pairs; steps {sorted(set(r['steps'] for r in rows))}; engine {qlm.ENGINE_REVISION[:7]}")
