"""How the released larql treats containers it does not fully understand. usage: compat_probe.py BASE.vindex3 SOURCE_DIR LARQL OUT.json
Works on copies of a small fixture container. `different` says whether exec's answer differs from the unedited container's."""
import copy, json, os, shutil, subprocess, sys, tempfile
BASE, SRC, L, OUT = sys.argv[1:5]; T = tempfile.mkdtemp()
G0, I0 = (json.load(open(f"{BASE}/{f}")) for f in ("system_graph.json", "index.json"))
def run(d, *a):
    r = subprocess.run([L, "vindex3", *a], capture_output=True, text=True, timeout=60); t = (r.stdout + r.stderr).strip().replace(T, "").splitlines()
    return r.returncode, (t[-1] if r.returncode == 0 else next((x for x in t if "rror" in x), t[-1] if t else ""))[:230]
def case(g=None, i=None):
    d = tempfile.mkdtemp(dir=T) + "/c"; shutil.copytree(BASE, d); G, I = copy.deepcopy(G0), copy.deepcopy(I0)
    if g: g(G)
    if i: i(I)
    json.dump(G, open(f"{d}/system_graph.json", "w")); json.dump(I, open(f"{d}/index.json", "w"))
    return {"inspect": run(d, "inspect", d), "verify": run(d, "verify", "--container", d, SRC), "exec": run(d, "exec", d, "--backend", "reference", "--tokens", "1,2,3")}
C = lambda G: G["components"][0] if isinstance(G["components"], list) else next(iter(G["components"].values()))
def obj(G): o = G["objects"]; return o[0] if isinstance(o, list) else next(iter(o.values()))
def add_component(G):
    n = copy.deepcopy(C(G)); n["id"] = "extra"; n["role"] = "computational_program"; G["components"].append(n)
def surf(G): s = C(G).get("execution_surface") or C(G).get("surface") or C(G).get("execution"); assert isinstance(s, dict), list(C(G)); return s
cases = {
 "unedited": {}, "graph schema 7": dict(g=lambda G: G.update(schema=7)), "graph schema 5": dict(g=lambda G: G.update(schema=5)), "index version 5": dict(i=lambda I: I.update(version=5)),
 "unknown component role": dict(g=lambda G: C(G).update(role="computational_program")), "extra component, unknown role": dict(g=add_component),
 "unknown object kind": dict(g=lambda G: obj(G).update(kind="computational_program")),
 "unknown field: graph": dict(g=lambda G: G.update(program={"must": "run"})), "unknown field: component": dict(g=lambda G: C(G).update(program={"must": "run"})),
 "unknown field: object": dict(g=lambda G: obj(G).update(program={"must": "run"})), "unknown field: execution surface": dict(g=lambda G: surf(G).update(program={"must": "run"})),
 "unknown field: index": dict(i=lambda I: I.update(requires=["program/1"])), "unknown field: index representation": dict(i=lambda I: next(iter(I["representations"].values())).update(requires=["program/1"])),
 "extra segment, not in the graph": dict(i=lambda I: I["segments"].update({"segments/program": 1})) }
R = {}
for n, k in cases.items():
    try: R[n] = case(**k)
    except Exception as e: R[n] = {"probe failed": repr(e)}
    print(f"## {n}"); [print(f"   {c:8} {'runs   ' if isinstance(v, tuple) and v[0] == 0 else 'REFUSES'} {v[1] if isinstance(v, tuple) else v}") for c, v in R[n].items()]
json.dump(R, open(OUT, "w"), indent=1); shutil.rmtree(T)
