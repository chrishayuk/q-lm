"""MID: the in-process engine (mid/engine.py, `qlm.capabilities`) against the `qlm-synth` binary built from the same engine
revision. A small run of an existing harness is made in-process; every acquisition request and every merge it makes is
recorded and replayed through the binary, and the results are compared with the wall-clock field `secs` removed
(programs found, ids, outcomes, queries, costs). No evaluation set is read or scored.

    QLM_SYNTH_BINARY=<qlm-synth>[,<qlm-synth>..] python3 mid/engine_parity.py OUT.json merge001 [seed]
    QLM_SYNTH_BINARY=<qlm-synth>[,<qlm-synth>..] python3 mid/engine_parity.py OUT.json address001 [seed] [size]
Several binaries (comma-separated) are each compared.

merge001: MERGE-001's libraries for one seed (`arms_for`: learners A, B, irrelevant, joint; their merges in both orders).
address001: ADDRESS-001's library for one seed, built as far as the rows of one library size need it, then the native
selection (`direct`, `pair`) of every development row of that seed and size, as native_address_parity.py makes it; the
offers are also checked against the recorded selections (docs/mid/tables/address001/evaluation.json).
"""
import json, os, random, subprocess, sys, tempfile, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E  # noqa: E402

BINARIES = os.environ["QLM_SYNTH_BINARY"].split(",")
CALLS, LOCK = [], threading.Lock()
_acquire, _merge = E.acquire, E.merge


def recording_acquire(req):
    try:
        r = _acquire(req)
    except E.Refused as e:
        with LOCK:
            CALLS.append(("acquire", req, dict(refused=str(e))))
        raise
    with LOCK:
        CALLS.append(("acquire", req, r))
    return r


def recording_merge(*docs):
    store, ids = _merge(*docs)
    with LOCK:
        CALLS.append(("merge", list(docs), dict(capabilities=store, ids=ids)))
    return store, ids


E.acquire, E.merge = recording_acquire, recording_merge


def no_secs(v):
    if isinstance(v, dict):
        return {k: no_secs(x) for k, x in v.items() if k != "secs"}
    if isinstance(v, list):
        return [no_secs(x) for x in v]
    return v


def binary(path, kind, arg):
    if kind == "acquire":
        p = subprocess.run([path, "-"], input=json.dumps(arg), capture_output=True, text=True)
        if p.returncode:
            return dict(refused=p.stderr.strip().removeprefix("qlm-synth: "))
        return json.loads(p.stdout)
    with tempfile.TemporaryDirectory() as d:
        files = []
        for i, doc in enumerate(arg):
            files.append(os.path.join(d, f"{i}.json"))
            json.dump(doc, open(files[-1], "w"))
        p = subprocess.run([path, "merge", *files], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return json.loads(p.stdout)


def merge001(seed, out):
    import merge001 as M
    res = dict(libraries=[], rows=[])
    M.arms_for(seed, res)
    out["merged_same_both_orders"] = [lib["merged_same_both_orders"] for lib in res["libraries"] if "merged_same_both_orders" in lib]
    out["learned"] = [dict(learner=lib["learner"], ids=lib["ids"]) for lib in res["libraries"] if "learner" in lib]


def address001(seed, size, out):
    import address001 as A
    M = A.M
    rows = [r for r in json.load(open(HERE + "/../docs/mid/tables/address001/evaluation.json"))["rows"]
            if r["arm"] in ("direct", "pair") and r["seed"] == seed and r["size"] == size]
    names = list(A.DISTRACT)
    random.Random(f"a001:lib:{seed}").shuffle(names)
    lib = A.build(seed, A.RELEVANT + names[:size - len(A.RELEVANT) + 14], dict(libraries=[]), threading.Lock())
    out["selections"] = []
    for r in rows:                                         # as native_address_parity.py
        rel = [c for c in lib if c["name"] in A.RELEVANT]
        caps = rel + [c for c in lib if c not in rel][:max(0, r["size"] - len(rel))]
        random.Random(f"a001:order:{seed}:{r['size']}:{r['task']}").shuffle(caps)
        pool = A.pool_of(r["task"], seed)
        store = {}
        for c in caps:
            store.update(c["store"])
        req = dict(frame=dict(data=4, constants=M.CONST), ops=["ADD", "SUB"], read=True, output=0, initial=pool[:4], pool=pool,
                   plan=dict(M.PLAN, call_slots=1 << 16), capabilities=store, library=[dict(capability=c["id"]) for c in caps], graph=False,
                   budget=dict(max_expansions=30_000_000, max_steps=A.PLAN_STEPS, terms_expansions=1, terms_steps=1),
                   select=dict(rule=r["arm"], keep=A.K, probes=A.PROBES, max_steps=A.PROBE_STEPS))
        q = E.acquire(req)
        offered = [caps[j]["name"] for j in q["offered"]]
        out["selections"].append(dict(task=r["task"], rule=r["arm"], offered=offered, same_offered_as_recorded=offered == r["offered"]))


def main():
    path, mode = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    out = dict(mode=mode, seed=seed, **E.provenance(), binaries=[os.path.basename(b) for b in BINARIES])
    t0 = time.time()
    if mode == "merge001":
        merge001(seed, out)
    else:
        size = int(sys.argv[4]) if len(sys.argv) > 4 else 16
        out["size"] = size
        address001(seed, size, out)
    out["in_process_secs"] = round(time.time() - t0, 1)
    compared = []
    for kind, arg, got in CALLS:
        same = [no_secs(got) == no_secs(binary(b, kind, arg)) for b in BINARIES]
        compared.append(dict(kind=kind, same=same, found=got.get("found"), refused="refused" in got,
                             program_nodes=len(got["program"]["nodes"]) if got.get("program") else None,
                             ids=got.get("ids"), queries=len(got.get("queries") or [])))
    out["calls"] = compared
    acq = [c for c in compared if c["kind"] == "acquire"]
    mer = [c for c in compared if c["kind"] == "merge"]
    out["summary"] = dict(acquisitions=len(acq), found=sum(bool(c["found"]) for c in acq), refused=sum(c["refused"] for c in acq), merges=len(mer),
                          identical={os.path.basename(b): dict(acquisitions=sum(c["same"][i] for c in acq), merges=sum(c["same"][i] for c in mer))
                                     for i, b in enumerate(BINARIES)})
    if "selections" in out:
        out["summary"].update(selections=len(out["selections"]),
                              same_offered_as_recorded=sum(s["same_offered_as_recorded"] for s in out["selections"]))
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
