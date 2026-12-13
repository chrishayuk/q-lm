"""A2 on a real container: each corruption is refused, for its own reason. usage: corrupt_container.py BIN CONTAINER SCRATCH
Edits to the graph are re-digested in the index, so the digest cannot be what refuses them."""
import copy, hashlib, json, os, shutil, struct, subprocess, sys
BIN, SRC, T = sys.argv[1:4]; shutil.rmtree(T, ignore_errors=True); G0 = json.load(open(f"{SRC}/system_graph.json")); sha = lambda b: hashlib.sha256(b).hexdigest()
bad = n = 0; SEG = "segments/operands.bin"; raw = open(f"{SRC}/{SEG}", "rb").read(); h = struct.unpack("<Q", raw[:8])[0]; H = json.loads(raw[8:8 + h])
def case(name, want, graph=None, index=None, files=None):
    global bad, n; n += 1; shutil.rmtree(T, ignore_errors=True); os.makedirs(f"{T}/segments")
    for f in (SEG, "vocabulary.txt"): os.link(f"{SRC}/{f}", f"{T}/{f}")
    g = open(f"{SRC}/system_graph.json", "rb").read()
    if graph: G = copy.deepcopy(G0); graph(G["components"][0]["declaration"]); g = json.dumps(G).encode()
    open(f"{T}/system_graph.json", "wb").write(g); I = json.load(open(f"{SRC}/index.json")); I["system_graph_sha256"] = sha(g)
    if index: index(I)
    json.dump(I, open(f"{T}/index.json", "w")); files and files()
    r = subprocess.run([BIN, "verify", T], capture_output=True, text=True); e = r.stderr.strip(); ok = r.returncode != 0 and want in e and "panicked" not in e if want else r.returncode == 0
    bad += not ok; print("ok  " if ok else "BAD ", name, "->", (e or "admitted")[:200])
def flip(f, at):
    def go():
        b = bytearray(open(f"{T}/{f}", "rb").read()); os.unlink(f"{T}/{f}"); b[at] ^= 1; open(f"{T}/{f}", "wb").write(b)
    return go
case("unchanged", "")
for t in H["tensors"]: case(f"flipped bit in {t['name']}", "the index says", files=flip(SEG, 8 + h + t["offset"] + t["len"] // 2))
case("flipped bit in the segment header", "the index says", files=flip(SEG, 40)); case("edited vocabulary", "the index says", files=flip("vocabulary.txt", 5)); case("edited graph", "the index says", files=flip("system_graph.json", 900))
case("missing segment", "No such file", files=lambda: os.unlink(f"{T}/{SEG}")); case("no graph digest", "missing field", index=lambda I: I.pop("system_graph_sha256")); case("index version 4", "version Some(4)", index=lambda I: I.update(version=4)); case("unknown index field", "unknown field", index=lambda I: I.update(hint=1))
case("end id removed", "once each", index=lambda I: I["vocabulary"].update(special={}))
P = lambda d: d["program"]; D0 = G0["components"][0]["declaration"]; defs = D0["program"]["definitions"]; one = next(iter(sorted(set(D0["operands"]) - set(D0["carried"])))); step = lambda d: P(d)["entries"]["step"]["body"]
region = next(iter(D0["program"]["regions"])); name = next(k for k in defs if all(s["op"] != "call" for s in defs[k]["body"])); body = lambda d: P(d)["definitions"][name]["body"]
case("unknown field: program", "unknown field", lambda d: P(d).update(hint=1)); case("unknown field: region", "unknown field", lambda d: P(d)["regions"][region].update(hint=1)); case("unknown field: operation", "unknown field", lambda d: body(d)[0].update(hint=1))
case("unknown operation", "unknown variant", lambda d: body(d)[0].update(op="fblock")); case("unknown entry", "is not defined", lambda d: P(d)["entries"].update(extra=P(d)["entries"]["step"])); case("unknown reset rule", "reset", lambda d: P(d)["regions"][region].update(reset="story"))
case("undeclared operand used", "not declared", lambda d: d["operands"].pop(one)); case("unused definition", "never called", lambda d: P(d)["definitions"].update(ghost=defs[name])); case("observed stage that does not exist", "no value at", lambda d: P(d)["observe"].update(ghost="nowhere/ghost"))
case("operand nobody reads", "neither read", lambda d: d["operands"].update(ghost={"dtype": "f64", "shape": [1]})); real = next((k for k, o in sorted(D0["operands"].items()) if o["dtype"] == "f64" and k not in D0["carried"]), None)
# a model of integer tables only (the exact memory) has no f64 operand. There, a table that is only ever converted to f64 may be called f64 without breaking the program:
# the stored type refuses it. A table of keys, compared with integers, must be refused by the program itself
if real: case("f32 operand under an f64 computation", "cast", lambda d: d["operands"][real].update(dtype="f32"))
else: case("integer counts declared f64", "is stored as I64", lambda d: d["operands"]["count_1"].update(dtype="f64")); case("integer keys declared f64", "cast", lambda d: d["operands"]["ctx_2"].update(dtype="f64"))
case("definition that calls itself", "in a cycle", lambda d: body(d).insert(0, {"let": ["zz"], "op": "call", "def": name, "in": defs[name]["params"]})); case("enormous operand", "elements", lambda d: d["operands"][one].update(shape=[1 << 40, 1 << 40])); case("exact, with a tolerance", "exact", lambda d: d["numerics"].update({"class": "exact"}))
shutil.rmtree(T); print(f"A2 {'PASS' if not bad else 'FAIL'}: {n - 1} corruptions, {bad} wrong outcomes"); sys.exit(bool(bad))
