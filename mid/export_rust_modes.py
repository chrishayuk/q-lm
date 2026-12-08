"""Fixture for the engine's parity test of labelled execution (qlm-program `modes`) against its Python reference,
mid/exec_modes_reference.py (mid/exec_modes.py itself now wraps the engine).

    QLM_SYNTH=<engine binary> python3 mid/export_rust_modes.py > modes_parity.json

Four capabilities are acquired as in exec_modes' self-test (address001.build, seed 100); a fixed list of calls is served under
five configurations; every call's mode and value and each configuration's report are recorded. The proof is a stand-in (as in
the self-test): the fixture tests the accounting, not the theorem.
"""
import json, sys, threading
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import address001 as A, exec_modes_reference as X

ALU = {"add": "ADD", "sub": "SUB", "mul": "MUL", "rem": "MOD"}
lib = {c["name"]: c for c in A.build(100, ["mul", "max2", "absdiff", "rem"], dict(libraries=[]), threading.Lock())}
store = {}
for c in lib.values():
    store.update(c["store"])
names = ["add", "sub", "mul", "max2", "absdiff", "rem", "tri"]
pairs = [(0, 0), (3, 4), (6, 7), (7, 6), (17, 5), (5, 17), (12, 30), (40, 1), (1, 40), (9000, 2), (2, 9000), (-3, 5), (5, -3), (25, 0), (6, 7), (3, 4)]
calls = [(n, list(p)) for p in pairs for n in names if n != "tri"] + [("tri", [4]), ("tri", [4]), ("mul", [9000, 2])]
# the native remainder here is the engine's Euclidean MOD (0 <= r < |b|, none for b = 0), the standard since 2026-12-06
native = {"mul": X.NATIVE["mul"], "rem": lambda x, y: x % abs(y) if y else None}
fake = {lib["mul"]["id"]: ("mul", lambda x, y: x >= 0, "stand-in")}
wide = dict(base=6, per_unit=4, max=1 << 20)
configs = [dict(order=["supplied", "acquired"]), dict(order=["supplied", "acquired", "unverified-native"], native=1),
           dict(order=["supplied", "verified", "acquired"], native=1, proofs=1), dict(order=["supplied", "acquired"], steps=wide),
           dict(order=["unverified-native", "acquired"], native=1)]
out = dict(source="q-lm mid/export_rust_modes.py over mid/exec_modes.py", capabilities=store, configs=[])
for cf in configs:
    ex = X.ReferenceExecutor(lib, order=tuple(cf["order"]), native=native if cf.get("native") else None, proofs=fake if cf.get("proofs") else None, steps=cf.get("steps"))
    rows = []
    for n, a in calls:
        v = ex.call(n, *a)
        rows.append([n, a, ex.memo[(n, tuple(a))][0], v])
    r = ex.report()
    out["configs"].append(dict(
        order=cf["order"], contract=cf.get("steps"),
        callables=[dict(name=n, supplied=ALU[n] if n in X.SUPPLIED else None, acquired=lib[n]["id"] if n in lib else None,
                        native=ALU[n] if cf.get("native") and n in native else None) for n in names],
        proofs=[dict(id=lib["mul"]["id"], native="MUL", domain=[dict(min=0, max=None), dict(min=None, max=None)], source="stand-in")] if cf.get("proofs") else [],
        calls=rows, report=dict(calls=r["calls"], distinct=r["distinct"], acquired_steps=r["acquired_steps_executed"],
                                acquired_max_steps=r["acquired_max_steps"], distinct_beyond_own_contract=r["distinct_beyond_own_contract"])))
json.dump(out, sys.stdout, indent=None, separators=(",", ":"))
