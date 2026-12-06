"""Fixture for the engine's parity tests of behaviour rows and sub-goal refutation (qlm-synth `rows`, `subgoal`) against
the dynamic arm of mid/address002.py (`Dyn.row`, `Dyn.subgoal`, `Dyn.hypotheses`).

    QLM_SYNTH=<engine binary> python3 mid/export_rust_rows.py > rows_parity.json

Five capabilities are acquired (address001.build, seed 100; one reads memory). For each of three tasks of MID-COMPOSE-001 the
dynamic arm's forward pass gives the known value vectors and the domain; then every hypothesis for the target is made. Recorded:
the survivors with their sub-goals (per example the allowed values, examples joined by `|`; in full for the first 24 of a
case and as FNV-1a-64 of that text for the rest), per operation how many hypotheses were made and survived, and what the rows cost
(expansions at 40 executions each, logical steps, and how many calls were stopped by their
allowance: the reference counts one step beyond the allowance for each of those, the engine counts the allowance). The ordering of sub-goals, the matching against stored values and the
selector fallback of ADDRESS-002 are not exported: the engine does not have them.
"""
import json, sys, threading
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import os
os.environ["A002_NOMAIN"] = "1"                    # address002.py runs its main on import otherwise
import address002 as X
A, M = X.A, X.M

def fnv1a64(data):
    h = 0xCBF29CE484222325
    for x in data:
        h = ((h ^ x) * 0x100000001B3) & (2 ** 64 - 1)
    return f"{h:016x}"


NAMES = ["mul", "rem", "max2", "absdiff", "hop"]
lib = A.build(100, NAMES, dict(libraries=[]), threading.Lock())
assert [c["name"] for c in lib] == NAMES, [c["name"] for c in lib]
store = {}
for c in lib:
    store.update(c["store"])
out = dict(source="q-lm mid/export_rust_rows.py over mid/address002.py", capabilities=store, operations=[c["id"] for c in lib], cases=[])
for task in ["remmul", "prodrem", "remhop"]:
    ex = A.pool_of(task, 100)[:12]
    d = X.Dyn(ex, lib, {})
    d.forward()
    before = [list(d.cost["tables"]), len(d.rows)]
    assert before == [[0, 0], 0]
    index = {id(x): j for j, x in enumerate(d.known)}
    opn = {("ADD"): 0, ("SUB"): 1, ("LOAD"): 2, **{n: 3 + j for j, n in enumerate(NAMES)}}
    surv, cut, real = [], [0], d.run

    def counted(op, a, e):
        v, steps = real(op, a, e)
        if not isinstance(op, str):
            st = op["op"]["interface"]["steps"]
            allow = min(st["base"] + st["per_unit"] * sum(map(abs, a)), st["max"])
            cut[0] += v is None and steps == allow + 2  # stopped by its allowance: the reference has counted one step beyond it (and one for the call)
        return v, steps
    d.run = counted
    for op, pos, known, sub in d.hypotheses(d.target):
        text = "|".join(str(w) if isinstance(w, int) else ",".join(map(str, sorted(w))) for w in sub)
        surv.append([opn[d.name(op)], pos, [index[id(k)] for k in known], fnv1a64(text.encode()) if len(surv) >= 24 else text])
    out["cases"].append(dict(
        task=task, memories=[e["memory"] for e in ex], target=list(d.target), domain=[d.dom[0], d.dom[-1]],
        known=[list(v) for v, _, _ in d.known], leaves=sum(a == 0 for _, _, a in d.known),
        survivors=surv, survival=[d.rate[n] for n in ["ADD", "SUB", "LOAD"] + NAMES],
        rows=len(d.rows), row_expansions=d.cost["tables"][0], row_steps=d.cost["tables"][1], row_calls_cut=cut[0]))
json.dump(out, sys.stdout, separators=(",", ":"))
