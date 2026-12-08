"""MID-SEM-001 effect parity fixture for the engine's effect contract (qlm-program `effect`, qlm-block `effects`).

Acquires one effect per operation exactly as `sem001.learn()` does (seed 0, n = 50, learners A, B, C: the `evaluate` configuration),
from the TRAINING packs only, then draws seeded cases and records `apply_effect`'s output on each. The JSON carries no text and no names:
roles are positions "0" and "1"; a missing key is an absent state, null is unknown.
    python3 mid/sem001_effect_fixture.py OUT.json [CASES_PER_EFFECT]
"""
import hashlib, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sem001 as S

SEED, N, CASES, RNG = 0, 50, 40, "sem001-effect-fixture:v1"


def acquire():
    """The effect-acquisition part of `learn()`: the same RNG stream, the same per-operation sampling and transitions."""
    out = []
    for p in "ABC":
        by = S.load_pack(p)
        ops = {op: by[op] for op in S.PACKS[p]}
        r = random.Random(f"sem001:{p}:{SEED}")
        for op in sorted(ops):
            pool = ops[op][:50]
            exs = [S.transition(x, r) for x in r.sample(pool, min(N, len(pool)))]
            eff, _, used = S.acquire_effect(exs)
            assert eff is not None, op
            out.append(dict(op=op, kind=eff["kind"], arity=eff["arity"], terms=eff["terms"], examples=len(exs), fitted=used))
    return out


def draw_state(r):
    u = r.random()
    return S.ABSENT if u < .1 else None if u < .25 else r.randint(0, 40)


def case(eff, r, i):
    roles = [str(k) for k in range(eff["arity"])]
    before = {k: draw_state(r) for k in roles}
    if i % 10 == 0:                                   # forced: an unknown input
        before[r.choice(roles)] = None
    n = r.randint(1, 60) if i % 10 != 1 else r.randint(41, 60)   # forced: large n, a negative result for subtracting terms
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


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else CASES)
