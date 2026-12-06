import sys, json, threading
sys.path.insert(0,"mid")
import address001 as A, exec_modes as X
lib = {c["name"]: c for c in A.build(100, ["mul","max2","absdiff","rem"], dict(libraries=[]), threading.Lock())}
SETS = {"dev-authored": "data/mid/dev-authored", "A": "data/mid/authored/a", "B": "data/mid/authored/b", "E": "data/mid/authored/e"}
out={}
for s,d in SETS.items():
    ex=X.Executor(lib); n=ok=0; bad=[]
    for x in map(json.loads, open(d+"/items.jsonl")):
        t=x["text"].split(); val={q["index"]:q["value"] for q in x["quantities"]}
        def ev(e):
            if isinstance(e,int): return val[e]
            a,b=ev(e[1]),ev(e[2])
            return None if a is None or b is None else ex.call(e[0],a,b)
        v=ev(x["expression"]); n+=1; ok+= v==x["answer"]
        if v!=x["answer"]: bad.append((x["id"],x["expression"],v,x["answer"]))
    r=ex.report(); out[s]=dict(items=n, gold_exact_by_acquired=ok, bad=bad[:5], calls=r["calls"], max_steps=r["acquired_max_steps"], steps=r["acquired_steps_executed"])
    print(s,out[s])
json.dump(out,open("docs/mid/tables/exec001/gold-acquired.json","w"),indent=1)
