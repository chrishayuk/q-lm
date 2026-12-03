"""MID-COMPOSE-001, EXPLORATORY (seen tasks and seeds): does straight-line-first fix ADDRESS-001's wrong programs, and does it
accept a wrong straight-line program where the task needs a loop? Relevant operations only; loops tasks get none.
    QLM_SYNTH=... python3 mid/compose001_prior.py OUT.json"""
import json, sys, threading
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import address001 as A
out = sys.argv[1]
src = open(__file__.rsplit("/", 1)[0] + "/compose001.py").read().rsplit("\nmain()", 1)[0]
G = dict(__file__=__file__, __name__="c")
exec(compile(src, "compose001.py", "exec"), G)
G["SECS"] = 120
res = dict(libraries=[], rows=[])
for seed in range(5):
    lib = A.build(seed, A.RELEVANT, res, threading.Lock())
    jobs = [(t, A.TASKDEF[t][0]) for t in A.EVALUATION + ["fact"]] + [(t, []) for t in ("cap:mul", "cap:tri", "cap:rem", "cap:hop", "cap:max2", "cap:absdiff", "cap:sumpre")]
    for task, need in jobs:
        r = G["one"](task, seed, [c for c in lib if c["name"] in need], "dedup", len(need))
        res["rows"].append(r)
        print(task, seed, r["status"], "success", r.get("success"), (r.get("judged") or {}).get("exact"), "choices", r["choices"], r["secs"], r.get("term"), flush=True)
        json.dump(res, open(out, "w"))
