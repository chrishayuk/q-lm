"""Rust capability selection against ADDRESS-001's recorded selections (rules `direct` and `pair`): same libraries, order of
ties, probe examples and step limit. Compares what is offered (in order), the scores and the steps.
    QLM_SYNTH=<pinned> NATIVE=<new binary> python3 mid/native_address_parity.py OUT.json"""
import json, os, random, subprocess, sys, threading
HERE = __file__.rsplit("/", 1)[0]
sys.path.insert(0, HERE)
import address001 as A
M, NATIVE = A.M, os.environ["NATIVE"]
rows = [r for r in json.load(open(HERE + "/../docs/mid/tables/address001/evaluation.json"))["rows"] if r["arm"] in ("direct", "pair")]
out = dict(native=NATIVE, rows=[])
src = open(HERE + "/address001.py").read()
for seed in sorted({r["seed"] for r in rows}):
    names = list(A.DISTRACT)
    random.Random(f"a001:lib:{seed}").shuffle(names)
    sizes = sorted({r["size"] for r in rows})
    lib = A.build(seed, A.RELEVANT + names[:max(sizes) - len(A.RELEVANT) + 14], dict(libraries=[]), threading.Lock())
    for r in (x for x in rows if x["seed"] == seed):
        rel = [c for c in lib if c["name"] in A.RELEVANT]
        caps = rel + [c for c in lib if c not in rel][:max(0, r["size"] - len(rel))]
        rng = random.Random(f"a001:order:{seed}:{r['size']}:{r['task']}")
        rng.shuffle(caps)
        pool = A.pool_of(r["task"], seed)
        store = {}
        for c in caps:
            store.update(c["store"])
        req = dict(frame=dict(data=4, constants=M.CONST), ops=["ADD", "SUB"], read=True, output=0, initial=pool[:4], pool=pool, plan=dict(M.PLAN, call_slots=1 << 16),
                   capabilities=store, library=[dict(capability=c["id"]) for c in caps], graph=False,
                   budget=dict(max_expansions=30_000_000, max_steps=A.PLAN_STEPS, terms_expansions=1, terms_steps=1),
                   select=dict(rule=r["arm"], keep=A.K, probes=A.PROBES, max_steps=A.PROBE_STEPS))
        p = subprocess.run(["nice", "-n", "10", NATIVE, "-"], input=json.dumps(req), capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        q = json.loads(p.stdout)
        s = q["selection"]
        offered = [caps[j]["name"] for j in q["offered"]]
        scores = {caps[j]["name"]: x / s["probes"] for j, x in enumerate(s["scores"]) if x}
        rec = dict(task=r["task"], seed=seed, size=r["size"], rule=r["arm"], caps=len(caps), same_offered=offered == r["offered"], same_scores=scores == r["probe"]["scores"], cut=(r["probe"]["cut"], s["cut"]),
                   py_steps=r["probe_steps"], rs_steps=s["steps"], rs_expansions=s["expansions"], py_secs=r["probe_secs"], rs_secs=round(q["secs"], 3))
        out["rows"].append(rec)
        print(rec, flush=True)
        json.dump(out, open(sys.argv[1], "w"), indent=1)
n = len(out["rows"])
print("selections", n, "same offered", sum(r["same_offered"] for r in out["rows"]), "same scores", sum(r["same_scores"] for r in out["rows"]))
