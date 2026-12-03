"""MID-COMPOSE-001 control (development): the engine's search with straight-line control only (env QLM_STRAIGHT, an experimental
build whose only change is offering no comparisons), against the ordinary search, same budget and relevant operations.
    QLM_SYNTH=<experimental build> python3 mid/compose001_straight.py OUT.json seed"""
import json, os, sys, threading
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import address001 as A
import merge001 as M
seed, res, out = int(sys.argv[2]), dict(libraries=[], rows=[]), sys.argv[1]
os.environ.pop("QLM_STRAIGHT", None)
lib = A.build(seed, A.RELEVANT, res, threading.Lock())
for task in ["maxdiff", "hopdiff", "prodrem", "sqdiff", "maxhops"]:
    caps = [c for c in lib if c["name"] in A.TASKDEF[task][0]]
    for arm in ("straight", "native"):
        os.environ.pop("QLM_STRAIGHT", None)
        if arm == "straight":
            os.environ["QLM_STRAIGHT"] = "1"
        store = {}
        for c in caps:
            store.update(c["store"])
        r = M.acquire(task, f"new:{seed}", store, [c["id"] for c in caps], 4)
        os.environ.pop("QLM_STRAIGHT", None)
        row = dict(task=task, arm=arm, found=r["found"], error=r.get("error"), cost=M.cost(r),
                   queries=[dict(nodes=q["nodes"], status=q["status"], expansions=q["expansions"], steps=q["steps"]) for q in r["queries"]])
        if r["found"]:
            g = M.judge(task, r["program"], f"held:{seed}")
            row.update(judged=g, success=g["exact"] == g["held"], program=r["program"]["nodes"])
        res["rows"].append(row)
        print(task, arm, row["found"], row.get("success"), row["error"], [(q["nodes"], q["status"]) for q in row["queries"]][-3:], row["cost"], flush=True)
        json.dump(res, open(out, "w"), indent=1)
