"""MID-SEM-001 effect parity fixture for the engine's effect contract (qlm-program `effect`, qlm-block `effects`).

Acquires one effect per operation exactly as `sem001.learn()` does (seed 0, n = 50, learners A, B, C: the `evaluate` configuration),
from the TRAINING packs only, then draws seeded cases and records `apply_effect`'s output on each. The JSON carries no text and no names:
roles are positions "0" and "1"; a missing key is an absent state, null is unknown.
    python3 mid/sem001_effect_fixture.py OUT.json [CASES_PER_EFFECT]
    python3 mid/sem001_effect_fixture.py --acquisition OUT.json
The second form writes, per operation, the training examples `acquire_effect` received, stripped of all text (roles are the
sentence's people as positions in token order; bystanders, who no hypothesis reads, are dropped), and the reference's result: the
effect's terms, the chosen orientation per example (null for an example of another arity, which is not fitted) and the count fitted.
Before writing, `acquire_effect` is re-run on the stripped form, which must give the same result (nothing it uses was lost).
"""
import hashlib, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sem001 as S

SEED, N, CASES, RNG = 0, 50, 40, "sem001-effect-fixture:v1"


def acquire(with_examples=False):
    """The effect-acquisition part of `learn()`: the same RNG stream, the same per-operation sampling and transitions."""
    out = []
    for p in "ABC":
        by = S.load_pack(p)
        ops = {op: by[op] for op in S.PACKS[p]}
        r = random.Random(f"sem001:{p}:{SEED}")
        for op in sorted(ops):
            pool = ops[op][:50]
            exs = [S.transition(x, r) for x in r.sample(pool, min(N, len(pool)))]
            eff, roles, used = S.acquire_effect(exs)
            assert eff is not None, op
            out.append(dict(op=op, kind=eff["kind"], arity=eff["arity"], terms=eff["terms"], examples=len(exs), fitted=used))
            if with_examples:
                out[-1].update(exs=exs, roles=roles)
    return out


def draw_state(r):
    u = r.random()
    return S.ABSENT if u < .1 else None if u < .25 else r.randint(0, 40)


def case(eff, r, i):
    roles = [str(k) for k in range(eff["arity"])]
    before = {k: draw_state(r) for k in roles}
    if i % 10 == 0:                                   # forced: an unknown input
        before[r.choice(roles)] = None
    n = r.randint(1, 30) if i % 10 != 1 else r.randint(41, 60)   # forced: large n, a negative result for subtracting terms
    state = {k: v for k, v in before.items() if v != S.ABSENT}
    got = S.apply_effect(dict(kind=eff["kind"], arity=eff["arity"], terms=eff["terms"]), state, roles, n)
    expected = None if got is None else dict(answer=got) if eff["kind"] == "query" else dict(after=got)
    return dict(op=eff["op"], before=state, n=n, expected=expected)


def main(out, per=CASES):
    effects = acquire()
    r = random.Random(RNG)
    cases = [case(e, r, i) for e in effects for i in range(per)]
    sha = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()
    prov = dict(source="MID-SEM-001 acquire_effect/apply_effect (Python reference)", learners="A,B,C", seed=SEED, n=N, rng=RNG, cases_per_effect=per,
                reference_sha256=sha(os.path.join(HERE, "sem001.py")), script_sha256=sha(__file__),
                packs_sha256={p: sha(f"{S.SEM}/pack{p}/items.jsonl") for p in "ABC"},
                state="keys are role positions; missing key = absent, null = unknown; expected null = undefined (apply_effect None)")
    doc = dict(provenance=prov, effects=[{k: e[k] for k in ("op", "kind", "arity", "terms")} for e in effects], cases=cases)
    json.dump(doc, open(out, "w"), indent=1)
    undefined = sum(c["expected"] is None for c in cases)
    print(json.dumps(dict(effects={e["op"]: [e["terms"], e["fitted"]] for e in effects}, cases=len(cases), undefined=undefined)))


def strip(e):
    """An example without text: its people as positions in token order, their states, and the number or the answer."""
    ppl = S.people(e)
    pos = lambda d: {str(i): d[name] for i, name in enumerate(ppl) if name in d}
    out = dict(roles=len(ppl), n=e["n"], before=pos(e["before"]))
    out.update(answer=e["answer"]) if "answer" in e else out.update(after=pos(e["after"]))
    return out


def unstrip(x):
    """A stripped example in the reference's own form (placeholder tokens for the positions), for re-running `acquire_effect`."""
    name = lambda k: f"p{k}"
    e = dict(toks=[name(i) for i in range(x["roles"])], n=x["n"], before={name(k): v for k, v in x["before"].items()})
    e.update(answer=x["answer"]) if "answer" in x else e.update(after={name(k): v for k, v in x["after"].items()})
    return e


def orientations(exs, roles, arity):
    """Per example, the people in role order as positions (null when the example was not fitted)."""
    out, it = [], iter(roles)
    for e in exs:
        ppl = S.people(e)
        out.append([ppl.index(n) for n in next(it)] if len(ppl) == arity else None)
    assert next(it, None) is None
    return out


def acquisition(out):
    effects = acquire(with_examples=True)
    ops = []
    for e in effects:
        stripped = [strip(x) for x in e["exs"]]
        orient = orientations(e["exs"], e["roles"], e["arity"])
        eff2, roles2, used2 = S.acquire_effect([unstrip(x) for x in stripped])
        assert (eff2["kind"], eff2["arity"], eff2["terms"], used2) == (e["kind"], e["arity"], e["terms"], e["fitted"]), e["op"]
        assert orientations([unstrip(x) for x in stripped], roles2, e["arity"]) == orient, e["op"]
        ops.append(dict(op=e["op"], examples=stripped,
                        result=dict(kind=e["kind"], arity=e["arity"], terms=e["terms"], orientations=orient, fitted=e["fitted"])))
    sha = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()
    prov = dict(source="MID-SEM-001 acquire_effect (Python reference)", learners="A,B,C", seed=SEED, n=N,
                reference_sha256=sha(os.path.join(HERE, "sem001.py")), script_sha256=sha(__file__),
                packs_sha256={p: sha(f"{S.SEM}/pack{p}/items.jsonl") for p in "ABC"},
                state=("roles = the example's people, positions in token order; before/after keys are positions; missing key = absent, "
                       "null = unknown; n null = no number; orientations[i] = the positions bound to roles 0, 1, ... (null: not fitted); "
                       "re-run on this stripped form gives the same result"))
    json.dump(dict(provenance=prov, ops=ops), open(out, "w"), indent=1)
    print(json.dumps({o["op"]: [o["result"]["terms"], o["result"]["fitted"], sum(r != list(range(len(r))) for r in o["result"]["orientations"] if r)] for o in ops}))


if __name__ == "__main__":
    if sys.argv[1] == "--acquisition":
        acquisition(sys.argv[2])
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else CASES)
