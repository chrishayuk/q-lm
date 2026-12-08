"""Parity of mid/exec_modes.py (the engine's labelled execution) with mid/exec_modes_reference.py (the independent Python
implementation it replaced), on the inputs of mid/export_rust_modes.py: four capabilities acquired as in the self-test
(address001.build, seed 100), 99 calls under five configurations. Every call's mode and value, the distinct-call table,
each report and each audit must agree. A sixth configuration measures the one deliberate difference: with the full NATIVE
table, names that have no ALU primitive (absdiff, max2, tri) are substituted by the reference (a Python lambda) and not by
the engine (served by the acquired program, or refused).

    QLM_ENGINE=<dir holding the qlm package> QLM_SYNTH=<engine binary> python3 mid/exec_modes_parity.py
"""
import json, sys, threading
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import address001 as A, exec_modes as E, exec_modes_reference as R

lib = {c["name"]: c for c in A.build(100, ["mul", "max2", "absdiff", "rem"], dict(libraries=[]), threading.Lock())}
names = ["add", "sub", "mul", "max2", "absdiff", "rem", "tri"]
pairs = [(0, 0), (3, 4), (6, 7), (7, 6), (17, 5), (5, 17), (12, 30), (40, 1), (1, 40), (9000, 2), (2, 9000), (-3, 5), (5, -3), (25, 0), (6, 7), (3, 4)]
calls = [(n, list(p)) for p in pairs for n in names if n != "tri"] + [("tri", [4]), ("tri", [4]), ("mul", [9000, 2])]
native = {"mul": R.NATIVE["mul"], "rem": R.NATIVE["rem"]}
ref_proof = {lib["mul"]["id"]: ("mul", lambda x, y: x >= 0, "stand-in")}
eng_proof = {lib["mul"]["id"]: ("mul", [dict(min=0, max=None), dict(min=None, max=None)], "stand-in")}
wide = dict(base=6, per_unit=4, max=1 << 20)
configs = [dict(order=("supplied", "acquired")), dict(order=("supplied", "acquired", "unverified-native"), native=native),
           dict(order=("supplied", "verified", "acquired"), native=native, proofs=1), dict(order=("supplied", "acquired"), steps=wide),
           dict(order=("unverified-native", "acquired"), native=native)]


def pair(cf):
    kw = {k: v for k, v in cf.items() if k != "proofs"}
    return (R.ReferenceExecutor(lib, proofs=ref_proof if cf.get("proofs") else None, **kw),
            E.Executor(lib, proofs=eng_proof if cf.get("proofs") else None, **kw))


summary, checked = [], 0
for cf in configs:
    ref, eng = pair(cf)
    for n, a in calls:
        assert ref.call(n, *a) == eng.call(n, *a), (cf["order"], n, a)
        checked += 1
    assert ref.memo == eng.memo, cf["order"]                     # every distinct call: mode, value, beyond own contract
    assert ref.calls == eng.calls and ref.distinct == eng.distinct, cf["order"]
    rr, er = ref.report(), eng.report()
    assert rr == er, (rr, er)
    if cf.get("native"):
        assert ref.audit(300) == eng.audit(300), cf["order"]
    summary.append(dict(order=list(cf["order"]), calls=er["calls"], distinct=er["distinct"], acquired_steps=er["acquired_steps_executed"],
                        acquired_max_steps=er["acquired_max_steps"], beyond=er["distinct_beyond_own_contract"],
                        audit=list(eng.audit(300)) if cf.get("native") else None))
assert (len(summary), checked) == (5, 495)

# the deliberate difference: a native stand-in is an ALU primitive in the engine, any Python function in the reference
ref, eng = R.ReferenceExecutor(lib, order=("supplied", "unverified-native"), native=R.NATIVE), E.Executor(lib, order=("supplied", "unverified-native"), native=E.NATIVE)
for n, a in calls:
    ref.call(n, *a), eng.call(n, *a)
differ = sorted({k[0] for k in ref.memo if ref.memo[k] != eng.memo[k]})
assert differ == ["absdiff", "max2", "tri"], differ
assert all(eng.memo[k][0] == "refused" for k in eng.memo if k[0] in differ)
assert all(ref.memo[k] == eng.memo[k] for k in ref.memo if k[0] not in differ)
print(json.dumps(dict(parity=dict(configs=len(summary), calls=checked, identical=True, per_config=summary),
                      full_native_table=dict(differ_only_for=differ, reference=ref.report()["calls"], engine=eng.report()["calls"])), indent=1))
