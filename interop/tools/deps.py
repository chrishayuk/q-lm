"""What a change reaches, derived from the program alone, then tested. usage: deps.py ARTIFACT INPUTS WORK
For each operand: the observed stages it can reach in the same step, and through state in later steps. Test: perturb the operand and
run the numpy interpreter. A stage said to be out of reach must keep its exact bytes (soundness); a reachable one that never moves is listed."""
import copy, hashlib, json, os, shutil, subprocess, sys
import numpy as np
ART, INP, W = sys.argv[1:4]; M = json.load(open(f"{ART}/manifest.json")); P = M["program"]; D = P["definitions"]; T = os.path.dirname(os.path.abspath(__file__))
def flow(body, s, path, reg, seen):
    for st in body:
        a = [frozenset([x]) if x[0] == "@" else s[x] for x in st.get("in", [])]; op = st["op"]
        if op == "call":
            d = D[st["def"]]; q = dict(zip(d["params"], a)); flow(d["body"], q, path + st.get("as", st["def"]) + "/", reg, seen); out = [q[x] for x in d["returns"]]
        elif op in ("write", "append"): reg[st["region"]] = reg[st["region"]] | a[0] if op == "append" else a[0]; out = []
        elif op == "clear": reg[st["region"]] = INIT[st["region"]]; out = []
        else: out = [reg[st["region"]] if op == "read" else frozenset().union(*a)]
        if op in ("length", "range"): out = [frozenset()] if op == "length" else out  # a length depends on how many, not on which
        for n, v in zip(st.get("let", []), out): s[n] = v; seen[path + n] = seen.get(path + n, frozenset()) | v
INIT = {n: frozenset(["@" + r["init"]["operand"]]) if isinstance(r["init"], dict) else frozenset() for n, r in P["regions"].items()}
reg = dict(INIT); same, ever = {}, {}
for turn in range(4):  # state to a fixed point: four passes over every entry, joined
    new = dict(reg)
    for k, e in P["entries"].items():
        r = dict(reg); seen = {}; flow(e["body"], {e["input"]["name"]: frozenset()} if e["input"] else {}, "", r, seen)
        for n in new: new[n] = new[n] | r[n]
        for n, p in P["observe"].items(): ever[n] = ever.get(n, frozenset()) | seen.get(p, frozenset())
    if new == reg: break
    reg = new
else: sys.exit("no fixed point")
state = {n: sorted(x[1:] for x in v) for n, v in reg.items()}; print("operands that reach state:", {k: v for k, v in state.items() if v})
def run(d, o): subprocess.run([sys.executable, f"{T}/interp.py", d, INP, o, "12"], check=True); b = np.fromfile(f"{o}/data.bin", "<u8"); i = 0; h = {}
def digest(o):
    b = open(f"{o}/data.bin", "rb").read(); i = 0; h = {}
    for l in open(f"{o}/index.jsonl"): e = json.loads(l); n = e["c"] * 8; h.setdefault(e["n"], hashlib.sha256()).update(b[i:i + n]); i += n
    return {k: v.hexdigest() for k, v in h.items()}
shutil.rmtree(W, ignore_errors=True); os.makedirs(W); run(ART, f"{W}/o"); base = digest(f"{W}/o"); wrong = 0; rows = 0
for n, o in M["operands"].items():
    if o["dtype"] != "f64": continue
    d = f"{W}/a"; os.makedirs(d); os.makedirs(f"{d}/payloads"); m = copy.deepcopy(M); a = np.fromfile(f"{ART}/payloads/{o['payload']}", "<f8"); b = (a * (1 + 1e-3 * np.cos(np.arange(len(a)))) + 1e-4).tobytes(); h = hashlib.sha256(b).hexdigest()
    for f in {x["payload"] for x in m["operands"].values()} - {h}: os.symlink(os.path.abspath(f"{ART}/payloads/{f}"), f"{d}/payloads/{f}")
    open(f"{d}/payloads/{h}", "wb").write(b); m["operands"][n]["payload"] = h; json.dump(m, open(f"{d}/manifest.json", "w")); run(d, f"{W}/o"); got = digest(f"{W}/o"); shutil.rmtree(d)
    reach = {s for s, v in ever.items() if "@" + n in v}; moved = {s for s in base if got[s] != base[s]}; wrong += len(moved - reach); rows += len(base) - len(reach)
    print(f"  {n:20} reaches {sorted(reach)}" + (f"; MOVED OUTSIDE {sorted(moved - reach)}" if moved - reach else "") + (f"; reachable but unmoved {sorted(reach - moved)}" if reach - moved else ""))
print(f"{'PASS' if not wrong else 'FAIL'}: {rows} (operand, stage) pairs derived as out of reach, {wrong} of them moved")
