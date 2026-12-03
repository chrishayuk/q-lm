# MID-MERGE-001: re-runs the scaling failures, unchanged, keeping each query's own counts (the first run kept only totals).
import sys, json, concurrent.futures
sys.path.insert(0,'mid'); import merge001 as M
src='docs/mid/tables/merge001/scaling.json'; d=json.load(open(src)); want={(r['task'],r['seed'],r['arm']):r for r in d['rows'] if not r['found']}
out=[]
jobs=[j for s in (0,1) for j in M.scale_jobs(s,dict(libraries=[]),['scale','far']) if (j[0],j[1],j[2]) in want]
def one(j):
    t,s,arm,store,ids=j; r=M.acquire(t,f'new:{s}',store,ids,4); w=want[t,s,arm]; c=M.cost(r)
    row=dict(task=t,seed=s,arm=arm,same=(c['expansions'],c['steps'])==(w['cost']['expansions'],w['cost']['steps']) and not r['found'],
             queries=[dict(nodes=q['nodes'],status=q['status'],expansions=q['expansions'],steps=q['steps']) for q in r['queries']])
    out.append(row); json.dump(out,open('docs/mid/tables/merge001/scaling-queries.json','w'),indent=0); print(t,s,arm,row['same'],flush=True)
with concurrent.futures.ThreadPoolExecutor(2) as e: list(e.map(one,jobs))
